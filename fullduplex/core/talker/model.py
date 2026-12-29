"""Streaming duplex network and per-frame operations.

The model YAML supplies the backbone, perception encoder, codec and optional
speaker encoder. The checkpoint restores the trained weights, including its
control and audio branches. An explicit codec path selects a fine-tuned codec.
"""

import copy
import os
from enum import IntEnum

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from .checkpoint import load_config, restore_weights
from .graphs import move_padding_to_host

# Input energy uses 16 bins and a separate embedding for missing audio.
N_BINS, DB_FLOOR, DB_STEP = 16, -80.0, 5.0


class Control(IntEnum):
    PADDING = 0
    USER = 1
    BEGIN = 2
    ASSISTANT = 3
    INTERRUPT = 4
    END = 5
    ASSISTANT_BACKCHANNEL = 6
    USER_BACKCHANNEL = 7


SPK_DIM, SPK_SR = 192, 16000  # TitaNet-L


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    raise RuntimeError("The Talker requires an NVIDIA or Apple GPU. PyTorch found neither.")


class Talker:
    """Loaded acoustic model and per-frame inference operations."""

    def __init__(self, config_path, ckpt, codec=None, device=None):
        device = torch.device(default_device() if device is None else device)
        cfg = load_config(config_path)
        mc = cfg.model
        if codec:
            mc.pretrained_audio_codec = codec
        self.config_path = config_path
        self.checkpoint_path = ckpt
        self.codec_path = codec
        self.sr_in, self.sr_out = int(cfg.data.source_sample_rate), int(cfg.data.target_sample_rate)
        self.eot_id = int(cfg.data.dynamic.eot_id)
        from nemo.collections.speechlm2.models.duplex_s2s_model import DuplexS2SModel

        m = DuplexS2SModel(OmegaConf.to_container(mc, resolve=True))
        _build_heads(m)
        self.precision = restore_weights(m, ckpt, external_codec=codec is not None)
        self._speaker_encoder = None
        if self.precision == "bf16":
            m = m.to(device=device, dtype=torch.bfloat16)
        else:
            m = m.to(device=device)
        if device.type != "cuda":
            # NeMo's fp32_precision() casts bf16 weights only on CUDA.
            m.audio_codec.float()
            move_padding_to_host(m.audio_codec)
        m.eval()
        m.perception.preprocessor.featurizer.dither = 0.0
        m.perception.preprocessor.featurizer.pad_to = 0
        m.perception.encoder.setup_streaming_params()
        self.m, self.device = m, device
        self.tok = m.tokenizer
        self.n_ctrl = int(m.control_head.out_features)
        self.K, self.V = int(m._num_codebooks), int(m.speech_vocab_size)
        self.user_weight = float(m.cfg.get("duplex_user_channel_weight", 1.0))
        self.perception_att_context = [int(x) for x in mc.perception_att_context]
        self.perception_shift = int(mc.get("perception_shift_frames", 0) or 0)
        with torch.no_grad():
            from nemo.collections.speechlm2.parts.precision import fp32_precision

            with fp32_precision():
                z = torch.zeros(1, self.sr_out * 2, device=self.device)
                sc, _ = m.audio_codec.encode(
                    audio=z, audio_len=torch.tensor([z.shape[1]], device=self.device)
                )
            if self.device.type == "mps":
                sc = sc.cpu()  # MPS has no torch.mode.
            self.silence = torch.mode(sc[0, :, 5:-5], dim=1).values.reshape(
                1, -1
            )  # the codes of digital silence
            self.silence = self.silence.to(self.device)
            delay = torch.full((1, self.K), m.speech_delay_id, device=self.device, dtype=torch.long)
            self.delay_emb = sum(m.embed_audio_tokens[k](delay[..., k]) for k in range(self.K))

    def new_caches(self, max_len):
        """(trunk cache, two branch caches): StaticCache of max_len positions each."""
        from transformers import StaticCache

        m = self.m
        main = StaticCache(
            config=m.llm.config,
            max_batch_size=1,
            max_cache_len=max_len,
            device=self.device,
            dtype=torch.bfloat16,
        )
        bc = _branch_config(m)
        branches = tuple(
            StaticCache(
                config=bc,
                max_batch_size=1,
                max_cache_len=max_len,
                device=self.device,
                dtype=torch.bfloat16,
            )
            for _ in range(2)
        )
        return main, branches

    @staticmethod
    def rewind(caches, pos):
        """Back to position `pos` (the end of the prefix): transformers' StaticLayer writes at its own counter and masks
        from it; stale entries past it are masked, then overwritten."""
        main, branches = caches
        for cache in (main, *branches):
            for layer in cache.layers:
                layer.cumulative_length.fill_(pos)

    def run(self, x, caches, positions):
        """x (1, T, d) input embeddings at `positions` (1-D LongTensor) -> (h for the control head, h for the audio head)."""
        return _forward_branches(
            self.m, x, cache=caches[0], caches_b=caches[1], cache_position=positions
        )

    def control_probs(self, h):
        return torch.softmax(self.m.control_head(h)[0, -1].float(), -1)

    def audio_logits(self, h_aud):
        return self.m.audio_head(h_aud).view(self.K, self.V)

    def emb_text(self, ids):
        return self.m.embed_tokens(torch.as_tensor(ids, device=self.device).reshape(1, -1))

    def emb_audio(self, codes):
        """codes (1, K) -> (1, d)"""
        return sum(self.m.embed_audio_tokens[k](codes[:, k]) for k in range(self.K))

    def emb_control(self, c):
        return self.m.control_embed(torch.tensor([c], device=self.device))

    def emb_energy(self, db):
        b = int(min(max(int((db - DB_FLOOR) // DB_STEP), 0), N_BINS - 1))
        return self.m.energy_embed(torch.tensor([b], device=self.device))

    @torch.no_grad()
    def speaker(self, wav):
        """TitaNet vector of a voice reference (float32 at sr_out) as an input row, or None (no speaker encoder)."""
        m = self.m
        if getattr(m, "speaker_proj", None) is None:
            return None
        import torchaudio
        from nemo.collections.speechlm2.parts.precision import fp32_precision

        x = torch.as_tensor(np.asarray(wav, dtype=np.float32), device=self.device).unsqueeze(0)
        with fp32_precision():
            x = (
                torchaudio.functional.resample(x.float(), self.sr_out, SPK_SR)
                if self.sr_out != SPK_SR
                else x.float()
            )
            if self._speaker_encoder is None:
                from nemo.collections.asr.models import EncDecSpeakerLabelModel

                encoder = EncDecSpeakerLabelModel.restore_from(
                    m.cfg.speaker_encoder, map_location=torch.device("cpu")
                )
                self._speaker_encoder = encoder.to(device=self.device, dtype=torch.float32).eval()
            _, emb = self._speaker_encoder.forward(
                input_signal=x, input_signal_length=torch.tensor([x.shape[1]], device=self.device)
            )
        emb = F.normalize(emb.float(), dim=-1)
        return m.speaker_proj(emb.to(m.speaker_proj.weight.dtype))[0].to(self.delay_emb.dtype)

    @torch.no_grad()
    def voice_prefix(self, wav):
        """The training voice prompt: the reference's codes on the audio channel (delay id first), PAD control, the last
        2 frames silent. -> (1, V, d)"""
        from nemo.collections.speechlm2.parts.precision import fp32_precision

        m = self.m
        ref = torch.tensor(wav, dtype=torch.float32, device=self.device).unsqueeze(0)
        ref[:, -2 * int(m.audio_codec.samples_per_frame) :] = 0.0
        with fp32_precision():
            vc, _ = m.audio_codec.encode(
                audio=ref, audio_len=torch.tensor([ref.shape[1]], device=self.device)
            )
        vc = vc.transpose(1, 2)[0]  # (V, K)
        vin = torch.cat([torch.full_like(vc[:1], m.speech_delay_id), vc[:-1]], 0)
        ve = sum(m.embed_audio_tokens[k](vin[:, k]) for k in range(self.K)).to(self.delay_emb.dtype)
        return (
            ve + m.control_embed(torch.full((vc.shape[0],), Control.PADDING, device=self.device))
        ).unsqueeze(0)

    def describe(self):
        return {
            "precision": self.precision,
            "checkpoint": os.path.basename(self.checkpoint_path),
            "config": os.path.basename(self.config_path),
            "codec": os.path.basename(self.codec_path) if self.codec_path else "configured codec",
            "head_branches": len(self.m.ctrl_branch),
            "control_classes": self.n_ctrl,
            "eot_id": self.eot_id,
        }


def _build_heads(m):
    """Construct the control and acoustic branches before restoring their weights."""
    d = m.embed_tokens.embedding_dim
    n = int(m.cfg.control_classes)
    m.control_embed = torch.nn.Embedding(n, d)
    m.energy_embed = torch.nn.Embedding(N_BINS + 1, d, padding_idx=N_BINS)
    m.control_head = torch.nn.Linear(m.llm.config.hidden_size, n, bias=False)
    if m.cfg.get("speaker_encoder", None):
        m.speaker_proj = torch.nn.Linear(SPK_DIM, d, bias=False)
    k = int(m.cfg.head_branches)
    from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RMSNorm

    lc = m.llm.config
    m.ctrl_branch = torch.nn.ModuleList([Qwen2DecoderLayer(lc, layer_idx=j) for j in range(k)])
    m.audio_branch = torch.nn.ModuleList([Qwen2DecoderLayer(lc, layer_idx=j) for j in range(k)])
    m.ctrl_branch_norm = Qwen2RMSNorm(lc.hidden_size, eps=lc.rms_norm_eps)
    m.audio_branch_norm = Qwen2RMSNorm(lc.hidden_size, eps=lc.rms_norm_eps)


def _branch_config(m):
    c = copy.deepcopy(m.llm.config)
    k = len(m.ctrl_branch)
    c.num_hidden_layers = k
    if getattr(c, "layer_types", None) is not None:
        c.layer_types = list(c.layer_types)[-k:]
    return c


def _forward_branches(m, input_embeds, cache=None, caches_b=None, **kw):
    """Run the shared decoder trunk followed by the control and acoustic branches. Each branch has its own KV cache."""
    from transformers.masking_utils import create_causal_mask

    llm = m.llm
    past = cache.get_seq_length() if cache is not None else 0
    pos = (torch.arange(input_embeds.shape[1], device=input_embeds.device) + past).unsqueeze(0)
    pe = llm.rotary_emb(input_embeds, pos)

    def run(layers, h, c):
        mask = create_causal_mask(
            config=llm.config,
            inputs_embeds=h,
            attention_mask=None,
            past_key_values=c,
            position_ids=pos,
        )
        for layer in layers:
            h = layer(
                h,
                attention_mask=mask,
                position_embeddings=pe,
                position_ids=pos,
                past_key_values=c,
                use_cache=c is not None,
                **kw,
            )
        return h

    h = run(llm.layers[: len(llm.layers) - len(m.ctrl_branch)], input_embeds, cache)
    cc, ca = caches_b if caches_b is not None else (None, None)
    return m.ctrl_branch_norm(run(m.ctrl_branch, h, cc)), m.audio_branch_norm(
        run(m.audio_branch, h, ca)
    )

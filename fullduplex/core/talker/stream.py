"""Streaming acoustic features and waveform decoding. Each model frame spans 80 ms."""

import logging

import numpy as np
import torch

SR_IN, HOP, FRAME = 16000, 1280, 0.08  # the talker's frame: 80 ms of 16 kHz input
MEL_HOP = 160  # samples per mel frame, from the input preprocessor (window_stride 0.01)
MEL_LEFT = 3  # mel frames of left context that make a frame bit-exact (2 suffice; +1 slack)
MEL_RIGHT = 200  # half the 400-sample window: frame i is centred on sample i*160


def _pair(v, first):
    """NeMo streaming params are either a scalar or `[first_step, later_steps]`."""
    if isinstance(v, (list, tuple)):
        return v[0] if first else v[1]
    return v


class StreamingMel:
    """Compute each centered mel frame once its right context is available."""

    def __init__(self, preprocessor, device):
        self.pre = preprocessor
        self.pre.featurizer.dither = 0.0
        self.pre.featurizer.pad_to = 0
        self.device = device
        self.reset()

    def reset(self):
        # Preserve the waveform until the preprocessor casts the features for the encoder.
        self.buf = torch.empty(0, device=self.device, dtype=torch.float32)
        self.buf_start = 0  # global sample index of buf[0]
        self.n_emitted = 0  # global mel frames already handed out

    def push(self, pcm):
        """pcm: 1-D float tensor. Returns (1, C, n_new) mel frames, or None if none completed."""
        self.buf = torch.cat([self.buf, pcm.to(self.buf)])
        n_total = self.buf_start + self.buf.numel()
        ready = max(0, (n_total - MEL_RIGHT) // MEL_HOP + 1)  # frames whose window is complete
        if ready <= self.n_emitted:
            return None

        lo = self.n_emitted
        seg_start = max(0, (lo - MEL_LEFT) * MEL_HOP)
        assert seg_start >= self.buf_start, "mel buffer was trimmed too aggressively"
        seg_end = (ready - 1) * MEL_HOP + MEL_RIGHT
        assert seg_end <= n_total
        seg = self.buf[seg_start - self.buf_start : seg_end - self.buf_start]
        with torch.no_grad():
            m, _ = self.pre(
                input_signal=seg.unsqueeze(0),
                length=torch.tensor([seg.numel()], device=self.device),
            )
        # Centered framing can provide one more complete column than the reported length.
        skip = lo - seg_start // MEL_HOP
        out = m[:, :, skip : skip + (ready - lo)]
        assert out.shape[-1] == ready - lo, f"mel short: {out.shape[-1]} != {ready - lo}"

        self.n_emitted = ready
        keep = max(0, (ready - MEL_LEFT) * MEL_HOP)
        self.buf = self.buf[keep - self.buf_start :]
        self.buf_start = keep
        return out


class CachedConformer:
    """Accumulate input until the encoder has a complete chunk, retaining its left context."""

    def __init__(self, enc, att_context=None, force_chunk=None, graph=None):
        if att_context is not None:
            enc.set_default_att_context_size(list(att_context))
        enc.setup_streaming_params()
        self.enc = enc
        self.graph = graph
        self.cfg = enc.streaming_cfg
        self.ctx = list(enc.att_context_size)
        # Linear adapters require an explicit chunk size.
        self.force_chunk = force_chunk
        if force_chunk is None:
            assert _pair(self.cfg.chunk_size, True) > 0, (
                f"{type(enc).__name__} derived chunk_size {self.cfg.chunk_size}; pass force_chunk"
            )
        p = next(enc.parameters())
        self.device, self.dtype = p.device, p.dtype
        self.reset()

    def reset(self):
        self.cache = list(
            self.enc.get_initial_cache_state(batch_size=1, dtype=self.dtype, device=self.device)
        )
        self.buf = None  # (1, C, T) frames from index `buf_start`
        self.buf_start = 0
        self.pos = 0  # global index of the next unconsumed input frame
        self.step = 0

    def _encode(self, x, channel, time, channel_len):
        return self.enc.cache_aware_stream_step(
            processed_signal=x,
            processed_signal_length=torch.full(
                (1,), x.shape[-1], device=x.device, dtype=torch.long
            ),
            cache_last_channel=channel,
            cache_last_time=time,
            cache_last_channel_len=channel_len,
            keep_all_outputs=False,
            drop_extra_pre_encoded=0
            if self.step == 0 or self.force_chunk is not None
            else self.cfg.drop_extra_pre_encoded,
        )

    @torch.no_grad()
    def push(self, frames):
        """frames: (1, C, T) new input frames. Returns (1, C, n_out) output frames (possibly 0)."""
        if frames is not None:
            self.buf = frames if self.buf is None else torch.cat([self.buf, frames], dim=-1)
        self.enc.att_context_size, self.enc.streaming_cfg = self.ctx, self.cfg
        outs = []
        while True:
            first = self.step == 0
            plain = self.force_chunk is not None
            cs = self.force_chunk if plain else _pair(self.cfg.chunk_size, first)
            pre = 0 if (first or plain) else _pair(self.cfg.pre_encode_cache_size, False)
            end = self.buf_start + self.buf.shape[-1] if self.buf is not None else 0
            if self.buf is None or self.pos + cs > end:
                break
            lo = self.pos - pre
            assert lo >= self.buf_start, "pre-encode cache was trimmed"
            x = self.buf[:, :, lo - self.buf_start : self.pos + cs - self.buf_start]
            x = x.to(self.dtype)
            if first or self.graph is None:
                out, length, *self.cache = self._encode(x, *self.cache)
                outs.append(out[:, :, : int(length[0])])
            else:
                out, self.cache = self.graph.run(self._encode, x, self.cache)
                outs.append(out)
            self.pos += cs
            self.step += 1
            keep = self.pos - (0 if plain else _pair(self.cfg.pre_encode_cache_size, False))
            if keep > self.buf_start:
                self.buf = self.buf[:, :, keep - self.buf_start :]
                self.buf_start = keep
        return torch.cat(outs, dim=-1) if outs else None


class StreamingCodec:
    """Decode new frames with 24 frames of left context and return the new waveform tail."""

    def __init__(self, codec, codebook_size, silence, left=24, graphs=None):
        self.graphs = graphs
        self.codec, self.left = codec, left
        self.codebook_size = codebook_size
        self.silence = silence
        p = next(codec.parameters())
        self.device = p.device
        self.hop = codec.samples_per_frame
        self.reset()

    def reset(self):
        self.hist = None  # (1, T, K) codec tokens, last `left` frames plus this chunk

    def push(self, tokens):
        """tokens: (1, c, K) newly generated frames. Returns float32 waveform for those frames."""
        from nemo.collections.speechlm2.parts.precision import fp32_precision

        # The first frame in a sliding window is not necessarily silence.
        tokens = torch.where((tokens >= 0) & (tokens < self.codebook_size), tokens, self.silence)
        c = tokens.shape[1]
        self.hist = tokens if self.hist is None else torch.cat([self.hist, tokens], dim=1)
        n = self.hist.shape[1]
        codes = self.hist.transpose(1, 2)
        lengths = tokens.new_tensor([n], dtype=torch.long)
        self.hist = self.hist[:, -self.left :]
        with torch.no_grad(), fp32_precision():
            if self.graphs is not None and c == 2 and n == self.left + 2:
                w = self.graphs.decode(self.codec, codes, lengths)[0].float()
            else:
                audio, valid = self.codec.decode(tokens=codes, tokens_len=lengths)
                w = audio[0, : int(valid[0])].float()
        return w[-c * self.hop :].cpu().numpy()


class Perception:
    """Align streaming encoder features and microphone energy on the talker frame clock."""

    def __init__(self, talker, lookahead=1, graphs=None):
        m = talker.m
        att = (70, int(lookahead))
        if talker.perception_att_context != list(att):
            raise ValueError(
                f"served lookahead {list(att)} != the trained perception_att_context {talker.perception_att_context}"
            )
        p = next(m.perception.parameters())
        self.mel = StreamingMel(m.perception.preprocessor, p.device)
        self.enc = CachedConformer(
            m.perception.encoder, att_context=att, graph=graphs.encoder if graphs else None
        )
        self.ad = CachedConformer(
            m.perception.modality_adapter,
            force_chunk=m.perception.modality_adapter.att_context_size[1] + 1,
            graph=graphs.adapter if graphs else None,
        )
        self.shift = talker.perception_shift
        self.lag = max(0, att[1] - self.shift)
        self._ad_in = int(
            getattr(m.perception.modality_adapter, "_feat_in", 0) or m.perception.encoder._feat_out
        )
        self.proj, self.weight = m.perception.proj, talker.user_weight
        self.reset()

    def reset(self):
        self.mel.reset()
        self.enc.reset()
        self.ad.reset()
        self._q = []  # adapter frames not stepped yet
        if self.shift:  # the first S talker frames read zeros, as in training
            a = self.ad.push(
                torch.zeros(1, self._ad_in, self.shift, device=self.ad.device, dtype=self.ad.dtype)
            )
            if a is not None:
                self._q.append(a)
        self.db = np.full(4096, -180.0, np.float32)  # mic dBFS per 80 ms frame
        self.n_in = 0  # input frames received
        self._rem = np.zeros(0, np.float32)

    def db_at(self, f):
        return float(self.db[f]) if f < self.n_in else -80.0

    def quiet(self, f, frames, level):
        """No mic frame above `level` dBFS in the last `frames` frames up to f."""
        return self.db[max(0, f - frames) : f + 1].max() <= level

    @torch.no_grad()
    def push(self, pcm, n_frames):
        """-> (1, n, d) rows for the next n talker frames (n_frames stepped so far), or None."""
        buf = np.concatenate([self._rem, pcm])
        nf = len(buf) // HOP
        if nf:
            if self.n_in + nf > len(self.db):
                self.db = np.concatenate(
                    [self.db, np.full(max(len(self.db), nf), -180.0, np.float32)]
                )
            fr = buf[: nf * HOP].reshape(nf, HOP)
            self.db[self.n_in : self.n_in + nf] = 20 * np.log10(np.sqrt((fr**2).mean(1)) + 1e-9)
            self.n_in += nf
        self._rem = buf[nf * HOP :]
        e = self.enc.push(self.mel.push(torch.from_numpy(pcm)))
        if e is not None:
            a = self.ad.push(e)
            if a is not None:
                self._q.append(a)
        q = torch.cat(self._q, -1) if self._q else None
        n = 0 if q is None else min(q.shape[-1], self.n_in - self.lag - n_frames)
        if n <= 0:
            return None
        self._q = [q[:, :, n:]] if q.shape[-1] > n else []
        return self.proj(q[:, :, :n].transpose(1, 2)) * self.weight


class AudioOut:
    """Decode buffered frames in pairs. Optional fading suppresses codec output during silence."""

    def __init__(self, talker, zero_out_ms=None, every=2, graphs=None):
        m = talker.m
        self.codec = StreamingCodec(
            m.audio_codec, m.speech_bos_id, talker.silence, left=24, graphs=graphs
        )
        self.sr, self.zero_out_ms, self.every = talker.sr_out, zero_out_ms, every
        self.reset()

    def reset(self):
        self.codec.reset()
        self._pend, self._flags = None, []
        self._zo_prev, self._zo_warned = "", False

    def push(self, codes, flags):
        """codes (1, n, K), flags (n) -> (audio out, unmasked audio, the flags of the frames that audio covers)."""
        pend = codes if self._pend is None else torch.cat([self._pend, codes], dim=1)
        fl = self._flags + list(flags)
        if pend.shape[1] < self.every:
            self._pend, self._flags = pend, fl
            return np.zeros(0, np.float32), np.zeros(0, np.float32), []
        self._pend, self._flags = None, []
        raw = self.codec.push(pend)
        wav = self._zero(raw, fl) if self.zero_out_ms is not None and len(raw) else raw
        return wav, raw, fl

    def _zero(self, wav, fl):
        n = len(fl)
        hop = len(wav) // n if n else 0
        if not n or hop * n != len(wav):
            if not self._zo_warned:
                self._zo_warned = True
                logging.getLogger(__name__).warning(
                    "Unexpected codec length: %d samples for %d frames", len(wav), n
                )
            return wav
        w = np.array(wav, dtype=np.float32, copy=True)
        r = min(hop, round(self.zero_out_ms * self.sr / 1000))
        prev = self._zo_prev
        for j, x in enumerate(fl):
            if not x:
                seg = w[j * hop : (j + 1) * hop]
                if prev and r > 0:
                    seg[:r] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, r, dtype=np.float32)))
                    seg[r:] = 0.0
                else:
                    seg[:] = 0.0
            prev = x
        self._zo_prev = prev
        return w


class Agc:
    """Apply bounded gain based on the input speech level."""

    def __init__(self, target_db=-26.0, max_db=18.0):
        self.target, self.max_gain = 10 ** (target_db / 20), 10 ** (max_db / 20)
        self.floor, self.level, self.gain = None, None, 1.0

    def __call__(self, x):
        if not len(x) or self.target <= 0:
            return x
        rms = float(np.sqrt((x**2).mean()) + 1e-9)
        self.floor = (
            rms
            if self.floor is None
            else min(rms, max(self.floor, 1e-6) * 1.02)
            if rms > self.floor
            else self.floor * 0.9 + rms * 0.1
        )
        if rms > max(self.floor * 10, 10 ** (-55 / 20)):
            self.level = rms if self.level is None else 0.8 * self.level + 0.2 * rms
            want = min(self.max_gain, max(1.0, self.target / self.level))
            self.gain = 0.7 * self.gain + 0.3 * want
        elif rms <= self.floor * 2:
            self.gain += (1.0 - self.gain) * 0.1
        return np.clip(x * self.gain, -1.0, 1.0).astype(np.float32)

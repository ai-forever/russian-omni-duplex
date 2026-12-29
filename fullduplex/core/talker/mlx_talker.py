"""MLX transformer for Apple GPUs. PyTorch keeps the embeddings, heads and perception."""

import logging

import mlx.core as mx
import mlx.nn as nn
import torch

from .mlx_codec import MlxDecoder, supports
from .model import Talker


def to_mlx(tensor):
    """Copy a bf16 tensor. NumPy has no bf16, so the bits travel as uint16."""
    return mx.array(tensor.detach().cpu().view(torch.uint16).numpy()).view(mx.bfloat16)


def to_torch(array, device):
    # memoryview() evaluates the array.
    bits = torch.frombuffer(bytearray(memoryview(array.view(mx.uint16))), dtype=torch.uint16)
    return bits.view(torch.bfloat16).reshape(array.shape).to(device)


class Cache:
    """KV storage of one conversation. Entries past `offset` are stale."""

    def __init__(self, layers, heads, length, head_dim):
        shape = (1, heads, length, head_dim)
        self.keys = [mx.zeros(shape, mx.bfloat16) for _ in range(layers)]
        self.values = [mx.zeros(shape, mx.bfloat16) for _ in range(layers)]
        # MLX evaluates a pending array only in the thread that created it.
        mx.eval(self.keys, self.values)
        self.capacity = length
        self.offset = 0


class MlxTalker(Talker):
    def __init__(self, config_path, ckpt, codec=None):
        artifact = torch.load(ckpt, map_location="meta", weights_only=True, mmap=True)
        if "talker_format" in artifact:
            raise ValueError("INT8 Talker weights require an NVIDIA GPU. Use bf16.")
        super().__init__(config_path, ckpt, codec=codec, device="mps")
        m = self.m
        config = m.llm.config
        if (
            config.model_type != "qwen2"
            or config.hidden_act != "silu"
            or config.rope_parameters["rope_type"] != "default"
            or set(config.layer_types) != {"full_attention"}
        ):
            raise ValueError("Unsupported Talker backbone")
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.hidden_size // self.heads
        self.eps = config.rms_norm_eps
        self.rope_theta = config.rope_parameters["rope_theta"]
        self.branch_depth = len(m.ctrl_branch)
        self.trunk_depth = len(m.llm.layers) - self.branch_depth
        self.layers = []
        for layer in (*m.llm.layers[: self.trunk_depth], *m.ctrl_branch, *m.audio_branch):
            weights = {name: to_mlx(p) for name, p in layer.named_parameters()}
            mx.eval(weights)
            self.layers.append(weights)
        self.norms = [to_mlx(n.weight) for n in (m.ctrl_branch_norm, m.audio_branch_norm)]
        mx.eval(self.norms)
        for module in (m.llm.layers, m.ctrl_branch, m.audio_branch):
            module.to("meta")
        codec = m.audio_codec
        if supports(codec.audio_decoder):
            codec.audio_decoder = MlxDecoder(codec.audio_decoder)
        else:
            logging.getLogger(__name__).warning("Unknown codec decoder, using slower PyTorch code")
        torch.mps.empty_cache()

    def new_caches(self, max_len):
        return Cache(len(self.layers), self.kv_heads, max_len, self.head_dim)

    @staticmethod
    def rewind(caches, pos):
        caches.offset = pos

    def run(self, x, caches, positions):
        """Same contract as Talker.run(). The cache offset stands in for `positions`."""
        if caches.offset + x.shape[1] > caches.capacity:
            raise ValueError("Talker context is full")
        trunk = to_mlx(x)
        for i in range(self.trunk_depth):
            trunk = self._layer(i, trunk, caches)
        outputs = []
        for branch, norm in enumerate(self.norms):
            h = trunk
            start = self.trunk_depth + branch * self.branch_depth
            for i in range(start, start + self.branch_depth):
                h = self._layer(i, h, caches)
            outputs.append(mx.fast.rms_norm(h, norm, self.eps))
        caches.offset += x.shape[1]
        mx.eval(outputs, caches.keys, caches.values)
        return tuple(to_torch(h, self.device) for h in outputs)

    def _layer(self, i, h, cache):
        w = self.layers[i]
        length = h.shape[1]
        start, end = cache.offset, cache.offset + length

        def project(name, heads):
            y = x @ w[f"self_attn.{name}.weight"].T + w[f"self_attn.{name}.bias"]
            return y.reshape(1, length, heads, self.head_dim).transpose(0, 2, 1, 3)

        def rotate(y):
            return mx.fast.rope(
                y, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=start
            )

        x = mx.fast.rms_norm(h, w["input_layernorm.weight"], self.eps)
        cache.keys[i][:, :, start:end] = rotate(project("k_proj", self.kv_heads))
        cache.values[i][:, :, start:end] = project("v_proj", self.kv_heads)
        y = mx.fast.scaled_dot_product_attention(
            rotate(project("q_proj", self.heads)),
            cache.keys[i][:, :, :end],
            cache.values[i][:, :, :end],
            scale=self.head_dim**-0.5,
            mask="causal" if length > 1 else None,
        )
        h = h + y.transpose(0, 2, 1, 3).reshape(1, length, -1) @ w["self_attn.o_proj.weight"].T
        x = mx.fast.rms_norm(h, w["post_attention_layernorm.weight"], self.eps)
        gate = nn.silu(x @ w["mlp.gate_proj.weight"].T) * (x @ w["mlp.up_proj.weight"].T)
        return h + gate @ w["mlp.down_proj.weight"].T

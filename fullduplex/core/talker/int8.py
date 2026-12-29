"""Weight-only INT8 projections for the shared transformer layers."""

import torch
from torch import nn
from torch.nn import functional as F

FORMAT = "int8-trunk-v1"


class Int8Linear(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.register_buffer(
            "qweight", torch.empty_like(linear.weight, device="meta", dtype=torch.int8)
        )
        self.register_buffer(
            "scale", torch.empty(self.out_features, device="meta", dtype=torch.float32)
        )
        bias = (
            None
            if linear.bias is None
            else torch.empty_like(linear.bias, device="meta", dtype=torch.bfloat16)
        )
        self.register_buffer("bias", bias)

    def forward(self, x):
        if x.is_cuda and x.numel() == self.in_features:
            from ._int8_kernel import gemv

            return gemv(x, self.qweight, self.scale, self.bias)
        weight = self.qweight.to(x.dtype).mul_(self.scale[:, None])
        return F.linear(x, weight, self.bias.to(x.dtype) if self.bias is not None else None)


def prepare_trunk(model, state):
    layers = model.llm.layers
    count = len(layers) - len(model.ctrl_branch)
    if not 0 < count < len(layers) or len(model.audio_branch) != len(model.ctrl_branch):
        raise ValueError("Incompatible transformer branch depth")
    for i, layer in enumerate(layers[:count]):
        for name, linear in list(layer.named_modules()):
            if not isinstance(linear, nn.Linear):
                continue
            prefix = f"llm.layers.{i}.{name}"
            weight = state.get(prefix + ".qweight")
            scale = state.get(prefix + ".scale")
            if (
                weight is None
                or weight.dtype != torch.int8
                or weight.shape != linear.weight.shape
                or not weight.is_contiguous()
            ):
                raise ValueError(f"Invalid INT8 weight for {prefix}")
            if (
                scale is None
                or scale.dtype != torch.float32
                or scale.shape != (linear.out_features,)
                or not scale.is_contiguous()
                or not (torch.isfinite(scale) & (scale > 0)).all()
            ):
                raise ValueError(f"Invalid INT8 scale for {prefix}")
            parent, _, child = name.rpartition(".")
            setattr(layer.get_submodule(parent), child, Int8Linear(linear))

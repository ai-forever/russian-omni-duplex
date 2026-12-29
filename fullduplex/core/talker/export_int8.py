"""Prepare weight-only INT8 talker checkpoints on CPU."""

import argparse
import os
import tempfile
from pathlib import Path

import torch

from .int8 import FORMAT


def layer_count(state, prefix):
    indices = set()
    for name in state:
        if name.startswith(prefix):
            index = name[len(prefix) :].split(".", 1)[0]
            if index.isdigit():
                indices.add(int(index))
    if not indices or indices != set(range(len(indices))):
        raise ValueError(f"Invalid layer indices under {prefix}")
    return len(indices)


def pack(state):
    depth = layer_count(state, "llm.layers.")
    branches = layer_count(state, "ctrl_branch.")
    if branches != layer_count(state, "audio_branch.") or not 0 < branches < depth:
        raise ValueError("Incompatible transformer branch depth")
    targets = {
        f"llm.layers.{i}.{projection}.weight"
        for i in range(depth - branches)
        for projection in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        )
    }
    missing = targets.difference(state)
    if missing:
        raise ValueError(f"Missing trunk projections: {sorted(missing)}")
    output = {}
    for name, value in state.items():
        if name not in targets:
            output[name] = value.bfloat16() if value.is_floating_point() else value
            continue
        if not value.is_floating_point() or value.ndim != 2:
            raise ValueError(f"Invalid floating-point projection: {name}")
        weight = value.to(torch.bfloat16).to(torch.float32, copy=True)
        scale = weight.abs().amax(dim=1) / 127
        if not torch.isfinite(scale).all():
            raise ValueError(f"Nonfinite projection: {name}")
        scale.masked_fill_(scale == 0, 1)
        prefix = name.removesuffix("weight")
        output[prefix + "qweight"] = (
            weight.div_(scale[:, None]).round_().clamp_(-127, 127).to(torch.int8).contiguous()
        )
        output[prefix + "scale"] = scale
    return {"talker_format": FORMAT, "state_dict": output}


def export(source, destination):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    artifact = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    if "talker_format" in artifact:
        raise ValueError("Expected a floating-point source checkpoint")
    packed = pack(artifact["state_dict"])
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".pt") as temporary:
        torch.save(packed, temporary)
        temporary.flush()
        os.link(temporary.name, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.source, args.destination)
    print(f"Saved {args.destination}")

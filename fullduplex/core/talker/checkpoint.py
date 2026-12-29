"""Configuration and weight validation for the branched duplex talker."""

from pathlib import Path

import torch
from omegaconf import OmegaConf


def load_config(path):
    cfg = OmegaConf.load(path)
    required = (
        "model.perception_att_context",
        "model.head_branches",
        "model.control_classes",
        "data.dynamic.eot_id",
    )
    for key in required:
        if OmegaConf.select(cfg, key) is None:
            raise ValueError(f"{path}: missing required field {key}")
    if cfg.model.head_branches < 1 or cfg.model.control_classes != 8:
        raise ValueError("Expected head_branches >= 1 and control_classes = 8")
    if cfg.model.get("head_blocks") or cfg.model.get("style_flags"):
        raise ValueError("This architecture requires head_blocks and style_flags to be disabled")
    for key in (
        "pretrained_llm",
        "tokenizer_path",
        "pretrained_asr",
        "pretrained_audio_codec",
        "speaker_encoder",
    ):
        value = cfg.model.get(key)
        if isinstance(value, str) and value.startswith(("./", "../")):
            # Hub snapshots link individual files into a shared blob store.
            cfg.model[key] = str(Path(path).parent.resolve() / value)
    return cfg


def restore_weights(model, path, *, external_codec=False):
    """Restore every model tensor, retaining the supplied codec when requested."""
    from .int8 import FORMAT, prepare_trunk

    artifact = torch.load(path, map_location="cpu", weights_only=True)
    state = artifact["state_dict"]
    packed = "talker_format" in artifact
    if packed:
        if artifact["talker_format"] != FORMAT:
            raise ValueError(f"Unknown talker format: {artifact['talker_format']!r}")
        prepare_trunk(model, state)
        for name, target in model.state_dict().items():
            if external_codec and name.startswith("audio_codec."):
                continue
            value = state.get(name)
            if value is None:
                continue  # Missing keys are reported by load_state_dict.
            expected = target.dtype
            if target.is_floating_point() and not target.is_meta:
                expected = torch.bfloat16
            if value.dtype != expected:
                raise ValueError(f"Expected {expected} for {name}, got {value.dtype}")
        # Cast nonpersistent buffers and the external codec before binding packed tensors.
        model.bfloat16()
    mode = "int8" if packed else "bf16"
    if not external_codec:
        model.load_state_dict(state, strict=True, assign=packed)
        return mode
    weights = {
        name: tensor for name, tensor in state.items() if not name.startswith("audio_codec.")
    }
    missing, unexpected = model.load_state_dict(weights, strict=False, assign=packed)
    missing = [name for name in missing if not name.startswith("audio_codec.")]
    if missing or unexpected:
        raise ValueError(
            f"Incompatible weights in {path}: missing={missing}, unexpected={unexpected}"
        )
    return mode

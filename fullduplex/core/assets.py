"""Resolve the selected inference files before starting any model processes."""

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .session import Config

DEFAULT_REPO = "ai-forever/russian-omni-duplex"
DEFAULT_REVISION = "c2f4aa68a5c1901048d83ebb95e25d7e9198b381"
GIGAAM_REPO = "ai-sage/GigaAM-v4"
GIGAAM_REVISION = "9fe3ebf50c9e0cce5eed60d546938632238b6a96"
GIGAAM_FILES = (
    "config.json",
    "model.safetensors",
    "modeling_gigaam.py",
    "raw_tokenizer.model",
    "e2e_tokenizer.model",
)
TALKER_FILES = (
    "talker/config.yaml",
    "talker/backbone/config.json",
    "talker/backbone/tokenizer.json",
    "talker/backbone/tokenizer_config.json",
    "talker/backbone/chat_template.jinja",
    "talker/codec.nemo",
    "talker/titanet.nemo",
)
VISION_FILES = ("encoder.onnx", "tokenizer.json", "intent.npz", "ack.npz")
DEFAULT_VOICES = ("female1.wav", "male1.wav")
VOICE_DIR = Path(__file__).resolve().parents[1] / "voices"
TALKER_WEIGHTS = {"bf16": "talker/weights.ckpt", "int8": "talker/weights-int8.pt"}


def _require(directory, files):
    for name in files:
        if not (directory / name).is_file():
            raise FileNotFoundError(f"Missing model file: {directory / name}")


def _snapshot(repo, revision, files, offline):
    from httpx import HTTPError
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

    try:
        root = Path(
            snapshot_download(
                repo_id=repo,
                revision=revision,
                allow_patterns=list(files),
                local_files_only=offline,
            )
        )
    except (HfHubHTTPError, LocalEntryNotFoundError, HTTPError) as exc:
        hint = (
            "Run once online to populate the cache."
            if offline
            else "Check the repository ID, revision, access and network connection."
        )
        raise RuntimeError(f"Cannot load {repo}@{revision}. {hint}") from exc
    # A snapshot can exist even when some of the requested files are absent.
    _require(root, files)
    return root


def prepare_assets(config: "Config", *, offline=False, voices: Path | None = None) -> Path:
    """Validate explicit paths and resolve unset paths from the Hugging Face Hub."""
    offline = offline or os.getenv("HF_HUB_OFFLINE", "").upper() in {"1", "ON", "YES", "TRUE"}
    if config.precision not in TALKER_WEIGHTS:
        raise ValueError(f"Unsupported Talker precision: {config.precision}")
    if config.precision == "int8" and sys.platform == "darwin":
        raise ValueError("INT8 Talker weights require an NVIDIA GPU. Use bf16.")
    for label, path in (
        ("model config", config.model_config),
        ("checkpoint", config.checkpoint),
        ("codec", config.codec),
    ):
        if path is not None and not Path(path).is_file():
            raise FileNotFoundError(f"Missing {label}: {path}")
    if config.asr_dir is not None:
        _require(Path(config.asr_dir), GIGAAM_FILES)

    weights = TALKER_WEIGHTS[config.precision]
    need_vision = config.supports_video and config.vision_dir is None
    files = []
    if config.model_config is None:
        files.extend(f for f in TALKER_FILES if config.codec is None or f != "talker/codec.nemo")
    if config.checkpoint is None:
        files.append(weights)
    if need_vision:
        files.extend(f"vision/{name}" for name in VISION_FILES)
    elif config.supports_video:
        _require(Path(config.vision_dir), VISION_FILES)

    if files:
        repo = os.getenv("FULLDUPLEX_REPO_ID", "").strip() or DEFAULT_REPO
        revision = os.getenv("FULLDUPLEX_REVISION", "").strip() or (
            DEFAULT_REVISION if repo == DEFAULT_REPO else "main"
        )
        root = _snapshot(repo, revision, files, offline)
        if config.model_config is None:
            config.model_config = str(root / "talker/config.yaml")
        if config.checkpoint is None:
            config.checkpoint = str(root / weights)
        if need_vision:
            config.vision_dir = str(root / "vision")

    if config.asr_dir is None:
        config.asr_dir = str(_snapshot(GIGAAM_REPO, GIGAAM_REVISION, GIGAAM_FILES, offline))
    return voices or VOICE_DIR

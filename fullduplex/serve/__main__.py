"""Run the voice assistant and browser demo."""

import argparse
import logging
import os
from pathlib import Path

from aiohttp import web

SYSTEM_PROMPT = Path(__file__).parent / "configs" / "system_prompt.txt"


def _thread_defaults():
    # Set these before importing NumPy or PyTorch. The local Thinker inherits them.
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def parse_args(argv=None):
    from ..core import Config
    from ..core.assets import TALKER_WEIGHTS
    from ..core.thinker.transport import HostedSettings
    from .thinker import configure

    parser = argparse.ArgumentParser(prog="fullduplex", description=__doc__)
    parser.add_argument("--verbose", action="store_true", help="Show library and vLLM logs")
    parser.add_argument(
        "--offline", action="store_true", help="Use local models only and disable tool calls"
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Prepare speech assets and exit before starting the Thinker",
    )
    parser.add_argument("--model-config", default=Config.model_config)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument(
        "--precision",
        choices=tuple(TALKER_WEIGHTS),
        default=Config.precision,
        help="Select the Talker checkpoint to load (default: bf16)",
    )
    weights.add_argument(
        "--checkpoint", help="Custom Talker weights with automatic format detection"
    )
    parser.add_argument("--codec")
    parser.add_argument("--asr-dir", default=Config.asr_dir, help="Local GigaAM v4 RNN-T directory")
    parser.add_argument("--vision-dir", default=Config.vision_dir, help="Vision intent directory")
    parser.add_argument(
        "--voices",
        type=Path,
        default=None,
        help="Directory of WAV references available to demo users (default: bundled voices)",
    )
    parser.add_argument("--thinker-config", type=Path, metavar="PATH", help="Thinker TOML file")
    existing = parser.add_argument_group("Connect to an existing server without a TOML file")
    existing.add_argument("--thinker-backend", choices=["vllm", "openai"])
    existing.add_argument("--thinker-url")
    existing.add_argument("--thinker-model")
    parser.add_argument("--no-cuda-graphs", action="store_true", help="Run all model steps eagerly")
    parser.add_argument("--tools-url")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--no-tools", action="store_true")
    selection.add_argument(
        "--allow-tool", action="append", metavar="NAME", help="Expose only named tools (repeatable)"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8080, type=int)
    parser.add_argument("--origin", help="Exact browser origin when serving behind HTTPS")
    args = parser.parse_args(argv)
    if args.thinker_config and any(
        x is not None for x in (args.thinker_backend, args.thinker_url, args.thinker_model)
    ):
        parser.error("--thinker-config cannot be combined with other --thinker-* options")
    cfg = Config(
        system_prompt=SYSTEM_PROMPT.read_text(encoding="utf-8").strip(),
        model_config=args.model_config,
        checkpoint=args.checkpoint,
        precision=args.precision,
        codec=args.codec,
        asr_dir=args.asr_dir,
        vision_dir=args.vision_dir,
        thinker_url=args.thinker_url or Config.thinker_url,
        thinker_model=args.thinker_model or Config.thinker_model,
        thinker_backend=args.thinker_backend or Config.thinker_backend,
        cuda_graphs=not args.no_cuda_graphs,
    )
    try:
        local = None
        if args.thinker_config:
            local = configure(args.thinker_config, cfg, download_only=args.download_only)
        else:
            HostedSettings().validate(cfg.thinker_url)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if local and local.port == args.port:
        parser.error("Use separate ports for the browser demo and the local Thinker")
    if args.offline:
        if not local and not args.download_only:
            parser.error("--offline requires a local --thinker-config")
        if args.tools_url or args.allow_tool:
            parser.error("--offline disables tools")
        args.no_tools = True
    return args, cfg, local


def _voice_catalog(directory: Path, *, custom: bool):
    from ..core.assets import DEFAULT_VOICES

    files = (
        sorted(directory.glob("*.wav")) if custom else (directory / name for name in DEFAULT_VOICES)
    )
    return {path.stem: path for path in files if path.is_file()}


def main():
    _thread_defaults()
    args, cfg, local = parse_args()
    if args.voices is not None and not args.voices.is_dir():
        raise SystemExit(f"Voice directory not found: {args.voices}")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    if not args.verbose:
        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
        logging.getLogger("nv_one_logger").setLevel(logging.ERROR)
    logging.basicConfig(format="%(message)s")
    logging.getLogger("fullduplex.serve").setLevel(logging.INFO)

    from ..core import Runtime, prepare_assets

    try:
        voice_dir = prepare_assets(cfg, offline=args.offline, voices=args.voices)
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
    if args.download_only:
        print(f"Talker: {cfg.checkpoint}")
        print(f"GigaAM: {cfg.asr_dir}")
        if cfg.supports_video:
            print(f"Vision: {cfg.vision_dir}")
        return

    from .back.server import application
    from .local import local_server

    tools = None
    if not args.no_tools:
        from ..harness import Builtin, Remote

        tools = Remote(args.tools_url) if args.tools_url else Builtin()
    voices = _voice_catalog(voice_dir, custom=args.voices is not None)

    def load():
        if not args.verbose:
            from nemo.utils import logging as nemo_logging

            nemo_logging.set_verbosity(logging.WARNING)
        return Runtime(cfg)

    app = application(
        load,
        voices,
        tools,
        args.origin,
        allowed_tools=args.allow_tool,
        thinker=local_server(local, verbose=args.verbose) if local else None,
    )
    web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

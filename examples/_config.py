"""Build the runtime configuration shared by the inference examples."""

from pathlib import Path

from fullduplex.core import Config
from fullduplex.core.assets import TALKER_WEIGHTS
from fullduplex.serve.thinker import configure

CONFIGS = Path(__file__).resolve().parents[1] / "fullduplex" / "serve" / "configs"


def parse_args(parser, *, video=False):
    args = parser.parse_args()
    persona = (CONFIGS / "persona.txt").read_text(encoding="utf-8").strip()
    system = (CONFIGS / "system_prompt.txt").read_text(encoding="utf-8").strip()
    config = Config(vision_enabled=video, system_prompt=f"{persona}\n\n{system}")
    if args.checkpoint in TALKER_WEIGHTS:
        config.precision = args.checkpoint
    elif Path(args.checkpoint).is_file():
        config.checkpoint = args.checkpoint
    else:
        parser.error(f"Expected bf16, int8 or a checkpoint file, got {args.checkpoint!r}")
    if args.thinker_config:
        try:
            local = configure(args.thinker_config, config)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if local:
            parser.error("Start vLLM separately and omit --thinker-config for local inference.")
        if video and not config.supports_video:
            parser.error("This example requires a Thinker with vision support.")
        config.vision_enabled = video
    return args, config

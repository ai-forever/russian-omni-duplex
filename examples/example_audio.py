"""Replay a user interruption and record both speakers in a stereo WAV file."""

import argparse
from pathlib import Path

from _audio import SOURCE, microphone, result_path, stereo_wav
from _config import parse_args

from fullduplex.core import Runtime
from fullduplex.core.assets import VOICE_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", nargs="?", default=SOURCE / "audio.wav", help="User recording, including pauses"
    )
    parser.add_argument(
        "-o", "--output", help="Stereo WAV (default: examples/resulting_audio/audio.wav)"
    )
    parser.add_argument(
        "--checkpoint",
        metavar="bf16|int8|PATH",
        default="bf16",
        help="Talker weights from Hugging Face or a local file (default: %(default)s)",
    )
    parser.add_argument(
        "--thinker-config", type=Path, help="Hosted Thinker TOML (default: vLLM on localhost:8077)"
    )
    parser.add_argument(
        "--voice",
        type=Path,
        default=VOICE_DIR / "female1.wav",
        help="Voice reference WAV (default: %(default)s)",
    )
    args, config = parse_args(parser)

    destination = result_path("audio", args.output)
    with Runtime(config) as runtime:
        runtime.warmup()
        with (
            runtime.open(voice_ref=args.voice) as session,
            stereo_wav(destination, runtime.output_rate) as write,
        ):
            for pcm in microphone(args.input, session):
                audio = session.step(pcm)
                write(pcm, audio)
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()

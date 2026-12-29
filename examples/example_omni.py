"""Replay a conversation while sending one camera frame per second."""

import argparse
import logging
import time
from itertools import cycle
from pathlib import Path

from _audio import SOURCE, microphone, result_path, stereo_wav
from _config import parse_args

from fullduplex.core import Runtime
from fullduplex.core.assets import VOICE_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="User track or individual questions, followed by JPEG frames",
    )
    parser.add_argument(
        "-o", "--output", help="Stereo WAV (default: examples/resulting_audio/omni.wav)"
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
    args, config = parse_args(parser, video=True)
    config.system_prompt += "\n\nОтвечай одним коротким предложением до десяти слов."

    logging.basicConfig(format="%(message)s")
    logging.getLogger("fullduplex.core.thinker.vision").setLevel(logging.INFO)
    images = [p for p in args.inputs if p.suffix.lower() in {".jpg", ".jpeg"}]
    questions = [p for p in args.inputs if p not in images] or [SOURCE / "omni.wav"]
    frames = cycle(images or [SOURCE / "balloons.jpg"])
    destination = result_path("omni", args.output)
    with Runtime(config) as runtime:
        runtime.warmup()
        with (
            runtime.open(voice_ref=args.voice) as session,
            stereo_wav(destination, runtime.output_rate) as write,
        ):
            next_frame = time.monotonic()
            for question in questions:
                print(f"Playing {question}", flush=True)
                for pcm in microphone(question, session):
                    # Keep the camera live for both questions. The classifier selects the image.
                    if time.monotonic() >= next_frame:
                        session.video(next(frames).read_bytes())
                        next_frame += 1.0
                    audio = session.step(pcm)
                    write(pcm, audio)
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()

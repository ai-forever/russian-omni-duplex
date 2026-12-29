"""Answer spoken questions using two local functions with simulated sensor readings."""

import argparse
from pathlib import Path

from _audio import SOURCE, microphone, result_path, stereo_wav
from _config import parse_args

from fullduplex.core import Runtime
from fullduplex.core.assets import VOICE_DIR


def get_temperature(room):
    return {"celsius": {"кухня": 23, "спальня": 19}[room]}


def get_humidity(room):
    return {"percent": {"кухня": 52, "спальня": 45}[room]}


def describe(function, description):
    return {
        "type": "function",
        "function": {
            "name": function.__name__,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {"room": {"type": "string", "enum": ["кухня", "спальня"]}},
                "required": ["room"],
                "additionalProperties": False,
            },
        },
    }


class RoomSensors:
    definitions = (
        describe(
            get_temperature,
            "При вопросах о температуре в комнате запроси показания датчика в градусах Цельсия.",
        ),
        describe(
            get_humidity,
            "При вопросах о влажности в комнате запроси показания датчика в процентах.",
        ),
    )

    def __init__(self):
        self.readings = set()

    def execute(self, name, arguments):
        functions = {"get_temperature": get_temperature, "get_humidity": get_humidity}
        result = functions[name](**arguments)
        self.readings.add((name, arguments["room"]))
        print(f"{name} {arguments} -> {result}", flush=True)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "questions",
        nargs="*",
        type=Path,
        default=[SOURCE / "tools.wav"],
        help="User track or one WAV per question",
    )
    parser.add_argument(
        "-o", "--output", help="Stereo WAV (default: examples/resulting_audio/tools.wav)"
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
        default=VOICE_DIR / "male1.wav",
        help="Voice reference WAV (default: %(default)s)",
    )
    args, config = parse_args(parser)
    config.system_prompt += (
        "\n\nПри вопросе о температуре или влажности сначала вызови соответствующий датчик "
        "для указанной комнаты. До получения показаний ничего не говори. Ответь только по "
        "результату функции. Правила озвучивания относятся только к речи, функцию вызывай "
        "в формате JSON."
    )

    for question in args.questions:
        if not question.is_file():
            parser.error(f"Missing recording: {question}. Pass a WAV file or one WAV per question.")

    destination = result_path("tools", args.output)
    sensors = RoomSensors()
    with Runtime(config) as runtime:
        runtime.warmup()
        with (
            runtime.open(voice_ref=args.voice, tools=sensors) as session,
            stereo_wav(destination, runtime.output_rate) as write,
        ):
            for question in args.questions:
                for pcm in microphone(question, session):
                    audio = session.step(pcm)
                    write(pcm, audio)
    if args.questions == [SOURCE / "tools.wav"]:
        expected = {("get_temperature", "кухня"), ("get_humidity", "спальня")}
        if missing := expected - sensors.readings:
            raise RuntimeError(f"Missing sensor calls for the bundled recording: {sorted(missing)}")
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()

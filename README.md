# OMNIVIA

Language: [EN](./README.md), [RU](./README_RU.md)

<p align="center">
  <a id="demo-banner"><img src="./assets/omni-en.svg" width="680" alt="The assistant reads a poster on camera and adjusts a reminder when the speaker interrupts."></a>
</p>

<p align="center">
  <br>
  <a href="https://mlrnd.ru/?technology=omnivia"><img alt="Demo" src="https://img.shields.io/badge/Demo-087F5B"></a>
  <a href="https://github.com/ai-forever/russian-omni-duplex"><img alt="GitHub repository" src="https://img.shields.io/badge/GitHub-Code-24292f?logo=github&amp;logoColor=white"></a>
  <a href="https://arxiv.org/abs/2612.45296"><img alt="arXiv Technical Report" src="https://img.shields.io/badge/arXiv-Technical%20Report-B31B1B?logo=arxiv&amp;logoColor=white"></a>
  <a href="https://huggingface.co/ai-forever/russian-omni-duplex"><img alt="Hugging Face checkpoints" src="https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface"></a>
  <a href="https://habr.com/ru/companies/sberbank/articles/1126616/"><img alt="Habr article in Russian" src="https://img.shields.io/badge/Habr-Article-3A7086?logo=habr&amp;logoColor=white"></a>
</p>

OMNIVIA (Omni-Modal Neural Interactive Voice & Intelligence Assistant) — the first open Russian‑language omnimodal full‑duplex system. Your personal assistant that sees and listens while it speaks.

- The [Talker](fullduplex/core/talker) processes audio in 80 ms frames. It uses separate prediction heads for turn-taking and speech synthesis.
- The [Thinker](fullduplex/core/thinker) reads the GigaAM v4 transcript, calls tools when needed and streams its reply to the Talker. With a vision model, you can also ask about what’s on your screen or in view of the camera.

## Key Features

- **Natural dialogue** — simultaneous listening and speaking with natural interruptions
- **Tandem architecture** — Talker and Thinker with an interchangeable LLM backbone, without retraining the speech model
- **System prompts** — control over speaking style and conversational behavior
- **Voice cloning** — voice customization using audio references
- **Visual understanding** — real-time video understanding
- **Tool calling** — support for custom tools

[Run locally](#quick-start) · [Try the Python examples](#examples) · [Integrate with your app](#python-api)

## Quick start

You need Linux x86-64, an NVIDIA GPU with a CUDA 13-compatible driver and [uv](https://docs.astral.sh/uv/getting-started/installation/). The Talker runs on your GPU even with a hosted Thinker. Its checkpoint takes 8.35 GB on disk in BF16 or 5.68 GB in INT8. These sizes exclude the other models.

```bash
git clone https://github.com/ai-forever/russian-omni-duplex.git
cd russian-omni-duplex
```

Choose one Thinker and run its command below in Bash. All three support tool calls.

| Thinker | Camera and screen | What you need |
| --- | --- | --- |
| [Local Qwen](#local-qwen) | Yes | One 80 GB H100 for the supplied configuration, plus 65 GB of disk space for Qwen |
| [GigaChat](#gigachat) | No | A GigaChat API authorization key |
| [OpenRouter](#openrouter) | Yes | An OpenRouter API key |

Hosted providers receive the transcript, tool results and any images selected for visual questions. Microphone audio stays on the OMNIVIA server.

### Local Qwen

The [local configuration](fullduplex/serve/configs/local.toml) starts vLLM, which loads Qwen3-VL-30B-A3B-Instruct and quantizes it to FP8 at startup.

```bash
uv run --locked --extra local fullduplex --thinker-config fullduplex/serve/configs/local.toml
```

### GigaChat

The [GigaChat configuration](fullduplex/serve/configs/gigachat.toml) selects GigaChat 3.5 Lightning. Use your project's authorization key without the `Basic` prefix.

In `gigachat.toml`, `verify_tls = false` by default, so the client does not verify the server’s identity. To enable certificate verification, set `verify_tls = true`. If your Python client does not already trust the [Russian Trusted Root CA](https://developers.sber.ru/docs/ru/gigachat/certificates), set `ca_bundle` to the path of a PEM file containing that certificate.

```bash
read -rsp 'GigaChat authorization key > ' GIGACHAT_CREDENTIALS
echo
export GIGACHAT_CREDENTIALS
uv run --locked fullduplex --thinker-config fullduplex/serve/configs/gigachat.toml
```

### OpenRouter

The [OpenRouter configuration](fullduplex/serve/configs/openrouter.toml) uses Qwen3-VL-30B-A3B-Instruct.

```bash
read -rsp 'OpenRouter API key > ' OPENROUTER_API_KEY
echo
export OPENROUTER_API_KEY
uv run --locked fullduplex --thinker-config fullduplex/serve/configs/openrouter.toml
```

### Start a conversation

1. Wait for the server to print its address, then open [localhost:8080](http://localhost:8080/). For a remote GPU, run `ssh -N -L 8080:127.0.0.1:8080 user@server` on your computer first, replacing `user@server` with your SSH destination.
2. Select a reference voice (**Женский** or **Мужской**) or upload your own WAV file of up to 20 seconds.
3. Click **Начать разговор** and allow microphone access.

The demo serves one conversation at a time. Press Ctrl+C in the terminal to stop it.

## Model downloads

On first launch, OMNIVIA downloads the [Talker, codec and speaker encoder](https://huggingface.co/ai-forever/russian-omni-duplex) and [GigaAM v4](https://huggingface.co/ai-sage/GigaAM-v4) for speech recognition. Vision-enabled configurations also download the classifier that decides when to send an image. Subsequent runs reuse the Hugging Face cache.

The Talker defaults to BF16. To use INT8, pass `--precision int8` to the browser demo or use `Config(precision="int8")` in Python. This changes only the Talker.

To prefetch the models without starting the demo or downloading Qwen, run `uv run --locked fullduplex --download-only`. Add `--precision int8` for the INT8 version.

To use your own Talker weights in the demo, pass `--checkpoint PATH` instead of `--precision`. You can also supply local files with `--model-config`, `--codec`, `--asr-dir` and `--vision-dir`. Any assets you omit come from Hugging Face.

## Examples

These scripts call [`fullduplex.core`](fullduplex/core) directly. Each replays a [recording](examples/source_audio/) in real time and writes a stereo WAV to `examples/resulting_audio/`. The user is on the left and the assistant on the right, so you can hear when they overlap.

| Script | Default voice | What the example demonstrates |
| --- | --- | --- |
| [Audio](examples/example_audio.py) | [`female1.wav`](fullduplex/voices/female1.wav) | The speaker interrupts a sightseeing recommendation to say they only have one day in Saint Petersburg. |
| [Audio and video](examples/example_omni.py) | [`female1.wav`](fullduplex/voices/female1.wav) | The script sends a [photo](examples/source_audio/balloons.jpg) every second. The Thinker receives it for “What do you see?” and gets text alone for “Why do balloons rise?” |
| [Tool calling](examples/example_tools.py) | [`male1.wav`](fullduplex/voices/male1.wav) | Two local Python functions simulate room sensors. The assistant reports 23 °C in the kitchen and 45% humidity in the bedroom. |

Run the examples from the repository root with the browser demo stopped. The video example logs `Vision: text + image` or `Vision: text only` for each question.

All three examples accept `--checkpoint bf16` (default) or `--checkpoint int8` for the published Talker weights. To load a local file, use `--checkpoint /path/to/weights.ckpt`. The loader detects its format automatically.

### With a hosted Thinker

Export the key as shown under [OpenRouter](#openrouter) or [GigaChat](#gigachat). Skip the `fullduplex` launch command. For GigaChat, change the filename below to `gigachat.toml` and skip the video example.

```bash
config=fullduplex/serve/configs/openrouter.toml
uv run --locked python examples/example_audio.py --thinker-config "$config"
uv run --locked python examples/example_tools.py --thinker-config "$config"
uv run --locked python examples/example_omni.py --thinker-config "$config"
```

### With local Qwen

The examples connect to vLLM on `127.0.0.1:8077`. Leave it running in a separate terminal. Keep `--extra local` on the example commands so uv preserves vLLM in the shared environment.

<details>
<summary>Start the local vLLM server</summary>

```bash
uv run --locked --extra local vllm serve Qwen/Qwen3-VL-30B-A3B-Instruct \
  --served-model-name thinker --host 127.0.0.1 --port 8077 \
  --quantization fp8 --gpu-memory-utilization 0.6 --max-model-len 32768 \
  --max-num-seqs 1 --limit-mm-per-prompt '{"image":1,"video":0}' \
  --mm-processor-kwargs '{"max_pixels":786432}'
```

</details>

```bash
uv run --locked --extra local python examples/example_audio.py
uv run --locked --extra local python examples/example_omni.py
uv run --locked --extra local python examples/example_tools.py
```

### Your own recordings

Pass a WAV file as the first argument. For the video example, add one or more JPEGs after the recording. Use `--voice` to replace the preset reference voice and `-o` to choose a new output file. This example uses local Qwen.

```bash
uv run --locked --extra local python examples/example_omni.py user.wav frame.jpg --voice reference.wav -o answers.wav
```

## Python API

With a local Thinker running, load the speech models once and open a session per conversation. In this integration sketch, `microphone_chunks` is your audio input iterator and `play` writes to your output device.

```python
from fullduplex.core import Config, Runtime
from fullduplex.core.assets import VOICE_DIR

with Runtime(Config(vision_enabled=False)) as runtime:
    runtime.warmup()
    with runtime.open(voice_ref=VOICE_DIR / "female1.wav") as session:
        for pcm in microphone_chunks:  # 1,280 mono float32 samples at 16 kHz
            audio = session.step(pcm)
            if audio.size:
                play(audio, runtime.output_rate)
```

Keep sending 80 ms chunks, including silence, while the assistant speaks. A step can return zero or several frames. Read `session.events()` after each step for transcripts and tool calls. Closing the session discards pending audio.

For custom tools, pass an object like [`RoomSensors`](examples/example_tools.py) to `runtime.open(tools=...)`. Its `definitions` describe each function. The runtime validates the Thinker’s arguments before calling `execute(name, arguments)`.

## Configuration

- **Tools.** Some tools contact external services even with local Qwen. For Wikipedia search, set `WIKIMEDIA_CONTACT` to a public project URL or operator email before launch. Use `--no-tools` to disable tools.
- **Other providers.** For an OpenAI-compatible endpoint, copy [openrouter.toml](fullduplex/serve/configs/openrouter.toml) to `thinker.local.toml` in the same directory. Set `base_url`, `model` and `api_key_env`, then pass the new path to `--thinker-config`. Set `vision = false` for text-only models.
- **Offline use.** After one online run with local Qwen, use the following command to start the demo from the cache with tools disabled.

  ```bash
  uv run --offline --locked --extra local fullduplex --offline --thinker-config fullduplex/serve/configs/local.toml
  ```

## Contributors

[Mikhail Barg](https://github.com/mikhail-barg) ·
[Ilya Borovik](https://github.com/ilya16) ·
[Dmitry Vasiliev](https://github.com/vacuumisme) ·
[Victoria Volf](https://github.com/victoria-volf) ·
[Vyacheslav Ivinsky](https://github.com/stevie4YNWA) ·
[Ruslan Kalimullin](https://github.com/RuslanKalimullin) ·
[Alexander Kapitanov](https://github.com/hukenovs) ·
[Aleksei Kondrashin](https://github.com/Worldexe) ·
[Yulia Korovina](https://github.com/juliakorovsky) ·
[Danilo Malbashich](https://github.com/denmalbas007) ·
[Nikolay Makhalin](https://github.com/WNick-main) ·
[Maxim Metalnikov](https://github.com/metaln37) ·
[Aleksei Minin](https://github.com/mials3478) ·
[Maxim Smolyakov](https://github.com/MrDiplodocus) ·
[Artemiy Tarazanov](https://github.com/SalamePizza) ·
[Vitalii Farkhitdinov](https://github.com/Vitaliy1234)

# OMNIVIA

Language: [EN](./README.md), [RU](./README_RU.md)

<p align="center">
  <a id="demo-banner"><img src="./assets/omni-ru.svg" width="680" alt="Ассистент видит афишу в кадре. Пользователь перебивает его и просит изменить время напоминания."></a>
</p>

<p align="center">
  <br>
  <a href="https://mlrnd.ru/?technology=omnivia"><img alt="Demo" src="https://img.shields.io/badge/Demo-087F5B"></a>
  <a href="https://github.com/ai-forever/russian-omni-duplex"><img alt="Репозиторий на GitHub" src="https://img.shields.io/badge/GitHub-Code-24292f?logo=github&amp;logoColor=white"></a>
  <a href="https://arxiv.org/abs/2612.45296"><img alt="arXiv Technical Report" src="https://img.shields.io/badge/arXiv-Technical%20Report-B31B1B?logo=arxiv&amp;logoColor=white"></a>
  <a href="https://huggingface.co/ai-forever/russian-omni-duplex"><img alt="Веса моделей на Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface"></a>
  <a href="https://habr.com/ru/companies/sberbank/articles/1126616/"><img alt="Статья на Хабре" src="https://img.shields.io/badge/Habr-Article-3A7086?logo=habr&amp;logoColor=white"></a>
</p>

OMNIVIA (Omni-Modal Neural Interactive Voice & Intelligence Assistant) — первая открытая русскоязычная омнимодальная полнодуплексная система. Ваш персональный ассистент, который одновременно видит, слушает и отвечает.

- [Talker](fullduplex/core/talker) обрабатывает звук кадрами по 80 мс. Одна из двух выходных голов модели отвечает за динамику диалога, другая — за синтез речи.
- [Thinker](fullduplex/core/thinker) получает текст, распознанный GigaAM v4, при необходимости вызывает инструменты и передаёт ответ в Talker по мере генерации. Если Thinker поддерживает изображения, можно спрашивать о том, что видно на экране или в кадре камеры.

## Основные возможности

- **Естественный диалог** — одновременно слышит и говорит с естественными паузами
- **Тандемная архитектура** — Talker и Thinker (внешняя LLM, которую можно заменить без переобучения речевой модели)
- **Системные промпты** — управление стилем речи и поведением в диалоге
- **Клонирование голоса** — настройка голоса по аудиообразцу
- **Видеовход** — понимание видео в реальном времени
- **Вызов инструментов** — поддержка вызова пользовательских инструментов

[Быстрый старт](#быстрый-старт) · [Примеры на Python](#примеры-на-python) · [Интеграция в приложение](#python-api)

## Быстрый старт

Для запуска нужны Linux x86-64, видеокарта NVIDIA с драйвером, совместимым с CUDA 13, и [uv](https://docs.astral.sh/uv/getting-started/installation/). Talker работает на вашей видеокарте, даже если вы подключаете Thinker по API. Веса Talker занимают на диске 8,35 ГБ в BF16 или 5,68 ГБ в INT8. Для остальных моделей потребуется дополнительное место.

```bash
git clone https://github.com/ai-forever/russian-omni-duplex.git
cd russian-omni-duplex
```

Выберите Thinker и выполните в Bash команды из нужного раздела. Все три варианта поддерживают вызов инструментов.

| Thinker | Камера и экран | Что потребуется |
| --- | --- | --- |
| [Локальный Qwen](#локальный-qwen) | Да | Для запуска с настройками из репозитория — одна H100 с 80 ГБ видеопамяти и 65 ГБ на диске для Qwen |
| [GigaChat](#gigachat) | Нет | Ключ авторизации GigaChat API |
| [OpenRouter](#openrouter) | Да | API-ключ OpenRouter |

Если вы подключаете Thinker по API, провайдер получает текст реплик и результаты вызовов инструментов. Если для ответа нужно изображение, OMNIVIA также отправляет кадры, которые выбрал классификатор. Звук с микрофона остаётся на сервере OMNIVIA.

### Локальный Qwen

В [локальной конфигурации](fullduplex/serve/configs/local.toml) OMNIVIA запускает сервер vLLM, который загружает Qwen3-VL-30B-A3B-Instruct и квантизует модель в FP8.

```bash
uv run --locked --extra local fullduplex --thinker-config fullduplex/serve/configs/local.toml
```

### GigaChat

В [конфигурации GigaChat](fullduplex/serve/configs/gigachat.toml) выбрана модель GigaChat 3.5 Lightning. Введите ключ авторизации вашего проекта без префикса `Basic`.

По умолчанию в `gigachat.toml` отключена проверка сертификата сервера (`verify_tls = false`). Чтобы включить её, задайте `verify_tls = true`. Если Python-клиент не доверяет корневому сертификату [Russian Trusted Root CA](https://developers.sber.ru/docs/ru/gigachat/certificates), укажите в `ca_bundle` путь к PEM-файлу с этим сертификатом.

```bash
read -rsp 'GigaChat authorization key > ' GIGACHAT_CREDENTIALS
echo
export GIGACHAT_CREDENTIALS
uv run --locked fullduplex --thinker-config fullduplex/serve/configs/gigachat.toml
```

### OpenRouter

В [конфигурации OpenRouter](fullduplex/serve/configs/openrouter.toml) выбрана модель Qwen3-VL-30B-A3B-Instruct.

```bash
read -rsp 'OpenRouter API key > ' OPENROUTER_API_KEY
echo
export OPENROUTER_API_KEY
uv run --locked fullduplex --thinker-config fullduplex/serve/configs/openrouter.toml
```

### Как начать разговор

1. Дождитесь, пока в терминале появится адрес сервера. Если OMNIVIA работает на удалённом сервере, сначала выполните на своём компьютере `ssh -N -L 8080:127.0.0.1:8080 user@server`, заменив `user@server` на имя пользователя и адрес сервера. Откройте [localhost:8080](http://localhost:8080/) в браузере.
2. Выберите референсный голос (**Женский** или **Мужской**) или загрузите свой WAV-файл длительностью до 20 секунд.
3. Нажмите **Начать разговор** и разрешите доступ к микрофону.

В демоверсии одновременно можно вести только один разговор. Чтобы остановить сервер, нажмите Ctrl+C в терминале.

## Загрузка моделей

При первом запуске OMNIVIA скачивает [веса Talker, аудиокодека и энкодера голоса](https://huggingface.co/ai-forever/russian-omni-duplex) и модель распознавания речи [GigaAM v4](https://huggingface.co/ai-sage/GigaAM-v4). Если Thinker поддерживает изображения, OMNIVIA также загружает классификатор. Он определяет, когда отправлять изображение в Thinker. При следующих запусках модели загружаются из кэша Hugging Face.

По умолчанию Talker работает в BF16. Чтобы использовать INT8, добавьте `--precision int8` к команде запуска демоверсии или укажите `Config(precision="int8")` в Python. Эта настройка влияет только на Talker.

Скачать модели заранее можно командой `uv run --locked fullduplex --download-only`. Она не запускает демоверсию и не скачивает Qwen. Для версии INT8 добавьте `--precision int8`.

Если у вас есть свои веса Talker, укажите `--checkpoint PATH` вместо `--precision` при запуске демоверсии. Параметры `--model-config`, `--codec`, `--asr-dir` и `--vision-dir` задают пути к локальным файлам и каталогам. Остальные файлы OMNIVIA скачает с Hugging Face.

## Примеры на Python

Примеры работают напрямую с [`fullduplex.core`](fullduplex/core). Каждый скрипт передаёт модели [запись речи пользователя](examples/source_audio/) в реальном времени. Диалог сохраняется в каталоге `examples/resulting_audio/` в двухканальном WAV-файле. В левом канале — голос пользователя, в правом — голос ассистента. Так легче услышать, когда собеседники говорят одновременно.

| Скрипт | Голос по умолчанию | Сценарий |
| --- | --- | --- |
| [Аудио](examples/example_audio.py) | [`female1.wav`](fullduplex/voices/female1.wav) | Ассистент советует, что посмотреть в Санкт-Петербурге. Пользователь перебивает его и уточняет, что у него всего один день. |
| [Аудио и видео](examples/example_omni.py) | [`female1.wav`](fullduplex/voices/female1.wav) | Скрипт раз в секунду передаёт в сессию [фотографию](examples/source_audio/balloons.jpg). Вместе с вопросом «Что ты видишь?» Thinker получает изображение, а с вопросом «Почему воздушные шары поднимаются вверх?» — только текст. |
| [Вызов инструментов](examples/example_tools.py) | [`male1.wav`](fullduplex/voices/male1.wav) | Две локальные функции на Python имитируют датчики в квартире. Ассистент сообщает, что на кухне 23 °C, а влажность в спальне — 45 %. |

Перед запуском примеров остановите демоверсию и перейдите в корень репозитория. В примере с видео строка `Vision: text + image` означает, что Thinker получил вопрос вместе с изображением, а `Vision: text only` — только текст.

По умолчанию все три примера используют веса Talker в BF16 (`--checkpoint bf16`). Для INT8 укажите `--checkpoint int8`. Чтобы загрузить локальный файл, передайте `--checkpoint /path/to/weights.ckpt`. Формат файла определяется автоматически.

### С удалённым Thinker

Задайте переменную окружения с ключом, как показано в разделе [OpenRouter](#openrouter) или [GigaChat](#gigachat). Запускать `fullduplex` не нужно. Если вы выбрали GigaChat, замените в первой строке `openrouter.toml` на `gigachat.toml` и пропустите пример с видео.

```bash
config=fullduplex/serve/configs/openrouter.toml
uv run --locked python examples/example_audio.py --thinker-config "$config"
uv run --locked python examples/example_tools.py --thinker-config "$config"
uv run --locked python examples/example_omni.py --thinker-config "$config"
```

### С локальным Qwen

Запустите сервер vLLM в отдельном терминале. Примеры подключаются к нему по адресу `127.0.0.1:8077`. Запускайте скрипты с флагом `--extra local`, чтобы uv не удалил vLLM из общего окружения.

<details>
<summary>Команда запуска локального сервера vLLM</summary>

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

### Свои записи

Первым аргументом передайте путь к WAV-файлу. Для примера с видео следом укажите пути к одному или нескольким JPEG-файлам. Параметр `--voice` задаёт референсный голос, а `-o` — путь к выходному файлу. В команде ниже используется локальный Qwen.

```bash
uv run --locked --extra local python examples/example_omni.py user.wav frame.jpg --voice reference.wav -o answers.wav
```

## Python API

Запустите локальный Thinker и один раз загрузите речевые модели. Для каждого разговора открывайте отдельную сессию. В примере ниже `microphone_chunks` — итератор, который выдаёт фрагменты аудио с микрофона, а `play` — функция воспроизведения звука. Их реализация зависит от вашего приложения.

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

Передавайте звук фрагментами по 80 мс, даже во время пауз и реплик ассистента. Метод `session.step()` возвращает один или несколько кадров либо пустой массив, если звук ещё не готов. После каждого шага вызывайте `session.events()`, чтобы получить текст реплик и сведения о вызовах инструментов. При закрытии сессии OMNIVIA отбрасывает оставшийся в буфере звук.

Чтобы подключить свои инструменты, передайте в `runtime.open(tools=...)` объект по образцу [`RoomSensors`](examples/example_tools.py). В атрибуте `definitions` опишите доступные функции. Перед вызовом `execute(name, arguments)` OMNIVIA проверяет аргументы, полученные от Thinker.

## Настройки

- **Инструменты.** Некоторые инструменты обращаются к внешним сервисам даже при локальном запуске Qwen. Для поиска по Википедии перед запуском укажите в `WIKIMEDIA_CONTACT` публичный URL проекта или адрес электронной почты администратора. Чтобы отключить инструменты, добавьте `--no-tools`.
- **Другие провайдеры.** Для подключения к сервису с OpenAI-совместимым API скопируйте [openrouter.toml](fullduplex/serve/configs/openrouter.toml) в `thinker.local.toml` в том же каталоге. Укажите `base_url`, `model` и `api_key_env`, затем передайте путь к новому файлу через `--thinker-config`. Для текстовых моделей задайте `vision = false`.
- **Автономный режим.** Для первого запуска демоверсии с локальным Qwen нужен доступ в интернет. После этого демоверсию можно запускать из кэша с отключёнными инструментами.

  ```bash
  uv run --offline --locked --extra local fullduplex --offline --thinker-config fullduplex/serve/configs/local.toml
  ```

## Участники проекта

[Михаил Барг](https://github.com/mikhail-barg) ·
[Илья Боровик](https://github.com/ilya16) ·
[Дмитрий Васильев](https://github.com/vacuumisme) ·
[Виктория Вольф](https://github.com/victoria-volf) ·
[Вячеслав Ивинский](https://github.com/stevie4YNWA) ·
[Руслан Калимуллин](https://github.com/RuslanKalimullin) ·
[Александр Капитанов](https://github.com/hukenovs) ·
[Алексей Кондрашин](https://github.com/Worldexe) ·
[Юлия Коровина](https://github.com/juliakorovsky) ·
[Данило Малбашич](https://github.com/denmalbas007) ·
[Николай Махалин](https://github.com/WNick-main) ·
[Максим Метальников](https://github.com/metaln37) ·
[Алексей Минин](https://github.com/mials3478) ·
[Максим Смоляков](https://github.com/MrDiplodocus) ·
[Артемий Таразанов](https://github.com/SalamePizza) ·
[Виталий Фархитдинов](https://github.com/Vitaliy1234)

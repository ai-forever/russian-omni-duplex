"""Load shared weights once, then open a session for each conversation."""

from collections import deque
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from queue import Full
from threading import Lock

import numpy as np
import soundfile as sf
import soxr

from .assets import DEFAULT_VOICES, prepare_assets
from .talker import load_talker
from .talker.asr import Recognizer
from .talker.graphs import DecodeGraphs
from .talker.loop import Loop
from .talker.stream import HOP, Agc
from .talker.turn import LoopConfig
from .thinker.transport import HostedSettings
from .thinker.vision import VisionIntent
from .thinker.worker import ThinkerWorker


@dataclass
class Config:
    model_config: str | None = None
    checkpoint: str | None = None
    asr_dir: str | None = None
    thinker_url: str = "http://127.0.0.1:8077"
    codec: str | None = None
    thinker_model: str = "thinker"
    system_prompt: str = "Отвечай кратко по-русски."
    loop: LoopConfig = field(default_factory=LoopConfig)
    thinker_backend: str = "vllm"
    cuda_graphs: bool = True
    vision_dir: str | None = None
    vision_enabled: bool = True
    thinker_settings: HostedSettings | None = None
    precision: str = "bf16"

    @property
    def supports_video(self):
        return self.vision_enabled and self.thinker_backend != "gigachat"


class Runtime(AbstractContextManager):
    """One GPU model and one CPU ASR process. Open conversations sequentially."""

    def __init__(self, config: Config):
        self._voice_dir = prepare_assets(config)
        self.config = config
        self._lock = Lock()
        self._session = None
        self._vision = VisionIntent(config.vision_dir) if config.supports_video else None
        self.talker = load_talker(config.model_config, config.checkpoint, codec=config.codec)
        use_graphs = config.cuda_graphs and self.talker.device.type == "cuda"
        self._graphs = DecodeGraphs() if use_graphs else None
        self.output_rate = self.talker.sr_out
        self._asr = Recognizer(config.asr_dir)

    @property
    def cuda_graphs(self):
        """Report captured graphs, independent of the requested configuration."""
        graphs = self._graphs
        return {
            "encoder": graphs is not None and graphs.encoder.replay is not None,
            "adapter": graphs is not None and graphs.adapter.replay is not None,
            "llm": graphs is not None and graphs.frame is not None,
            "codec": graphs is not None and graphs.codec is not None,
        }

    def warmup(self):
        """Prime all streaming kernels in a disposable session before accepting audio."""
        silence = np.zeros(HOP, dtype=np.float32)
        with self._open(None) as session:
            for _ in range(32):
                session.step(silence)

    def open(self, voice_ref=None, *, system_prompt=None, tools=None, fillers=None):
        """Use a supplied reference or the first available preset for this conversation."""
        if voice_ref is None:
            for name in DEFAULT_VOICES:
                if (self._voice_dir / name).is_file():
                    voice_ref = self._voice_dir / name
                    break
            else:
                raise ValueError("No preset voices found. Pass a WAV file as voice_ref.")
        return self._open(voice_ref, system_prompt=system_prompt, tools=tools, fillers=fillers)

    def _open(self, voice_ref, *, system_prompt=None, tools=None, fillers=None):
        with self._lock:
            if self.talker is None:
                raise RuntimeError("Runtime is closed")
            if self._session is not None:
                raise RuntimeError("Close the active conversation first")
            voice = None
            if voice_ref is not None:
                voice, rate = sf.read(voice_ref, dtype="float32", always_2d=True)
                voice = voice.mean(axis=1)
                if not 0.16 * rate < len(voice) <= 20 * rate or not np.isfinite(voice).all():
                    raise ValueError(
                        "Expected a finite reference longer than 160 ms and up to 20 seconds"
                    )
                if rate != self.output_rate:
                    voice = soxr.resample(voice, rate, self.output_rate)
            try:
                self._asr.reset()
            except (RuntimeError, TimeoutError, Full):
                # Recover only between conversations. A fresh process has an empty stream.
                self._asr.close()
                self._asr = Recognizer(self.config.asr_dir)
            self._session = Session(self, voice, system_prompt, tools, fillers)
            return self._session

    def close(self):
        with self._lock:
            if self.talker is None:
                return
            if self._session is not None:
                self._session._close()
            self._asr.close()
            self._vision = None
            self._graphs = None
            self.talker = None

    def __exit__(self, *exc):
        self.close()


class Session(AbstractContextManager):
    """A single ordered PCM stream. Create via Runtime.open()."""

    def __init__(self, runtime, voice, system_prompt, tools, fillers):
        self._runtime = runtime
        self._lock = Lock()
        self._agc = Agc()
        cfg = runtime.config
        self._events = deque(maxlen=256)
        self._turn_id = 0
        self._spoken = []
        self._worker = ThinkerWorker(
            cfg,
            runtime.talker.tok.text_to_ids,
            system_prompt or cfg.system_prompt,
            tools,
            self._events.append,
            fillers=fillers,
            vision=runtime._vision,
        )
        try:
            self._loop = Loop(
                runtime.talker,
                self._worker,
                cfg.loop,
                runtime._asr,
                voice_ref=voice,
                graphs=runtime._graphs,
            )
        except BaseException:
            self._worker.close()
            raise

    def step(self, pcm: np.ndarray) -> np.ndarray:
        """Mono float32 at 16 kHz in, available mono float32 at runtime.output_rate out."""
        with self._lock:
            if self._loop is None:
                raise RuntimeError("Session is closed")
            if self._worker.error is not None:
                raise RuntimeError("Thinker request failed") from self._worker.error
            pcm = np.asarray(pcm)
            if pcm.ndim != 1 or pcm.dtype != np.float32:
                raise ValueError("Expected a 1-D float32 PCM array")
            if not np.isfinite(pcm).all():
                raise ValueError("Expected finite PCM samples")
            if not len(pcm):
                return np.empty(0, np.float32)
            output = self._loop.push(self._agc(pcm))
            events = self._loop.turn.events
            while events:
                frame, kind, value = events.popleft()
                if kind == "ASR":
                    self._events.append({"type": "word", "text": value})
                elif kind == "BOS":
                    self._spoken = []
                    self._turn_id = frame
                elif kind == "TOKEN":
                    self._spoken.append(value)
                    text = (
                        self._runtime.talker.tok.ids_to_text(self._spoken).lstrip().rstrip("\ufffd")
                    )
                    self._events.append({"type": "reply", "id": self._turn_id, "text": text})
            return output

    @property
    def responding(self) -> bool:
        """True while awaiting Thinker output or speaking a reply."""
        with self._lock:
            return self._loop is not None and self._loop.turn.in_turn

    def video(self, jpeg: bytes | None):
        """Replace the latest camera or screen frame. Pass None to clear it."""
        with self._lock:
            if self._worker is None:
                raise RuntimeError("Session is closed")
            if jpeg and not self._runtime.config.supports_video:
                raise ValueError("Video is disabled for this Thinker")
            self._worker.th.frames.update(jpeg)

    def events(self):
        """Drain transcript updates and tool activity without waiting."""
        while True:
            try:
                yield self._events.popleft()
            except IndexError:
                return

    def _close(self):
        with self._lock:
            if self._loop is not None:
                self._worker.close()
                self._worker = None
                self._loop = None
                self._runtime._session = None

    def close(self):
        with self._runtime._lock:
            self._close()

    def __exit__(self, *exc):
        self.close()

"""Streaming GigaAM v4 RNN-T on CPU, isolated from the acoustic model."""

import hashlib
import importlib.util
import json
import queue
import signal
import struct
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

# The streaming decoder exposes token positions on a 40 ms frame grid.
CONTEXT_MS = 160
FRAME_MS = 40
MODEL_SOURCE_SHA256 = "dc0b2b56e98c55dddcce2ec6400ea8df3958883a700c153a869577bcf4f52db8"


def _load_model(directory):
    from safetensors.torch import load_file

    source = directory / "modeling_gigaam.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() != MODEL_SOURCE_SHA256:
        raise ValueError(
            "Unexpected GigaAM implementation. Omit --asr-dir to download the supported "
            "GigaAM v4 RNN-T snapshot."
        )
    settings = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if settings["cfg"]["model_name"] != "rnnt":
        raise ValueError("Expected GigaAM v4 RNN-T weights")

    # Instantiate on CPU so the mel filterbank is built from real tensors.
    spec = importlib.util.spec_from_file_location("modeling_gigaam", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    config = module.GigaAMConfig(**settings)
    config.name_or_path = str(directory)
    model = module.GigaAMModel(config)
    model.load_state_dict(load_file(directory / "model.safetensors"), strict=True)
    # The raw and formatted decoders share the encoder. Only raw text feeds the dialogue.
    del model.model.heads["e2e"]
    return model.eval()


def _serve(directory):
    import torch

    torch.set_num_threads(2)
    model = _load_model(directory)
    stream = model.create_stream(future_context_ms=CONTEXT_MS, word_timestamps=False)
    stream.transcribe_partial(torch.zeros(16000))
    stream.reset_state()
    source = sys.stdin.buffer
    print("null", flush=True)
    while header := source.read(4):
        if len(header) != 4:
            break
        (size,) = struct.unpack("<I", header)
        if not size:
            stream.reset_state()
            print("null", flush=True)
            continue
        block = source.read(size)
        if len(block) != size or size % 4:
            break
        pcm = np.frombuffer(block, dtype=np.float32).copy()
        state = stream.decoder_states["raw"]
        before = state.frame_offset
        delta = stream.transcribe_partial(torch.from_numpy(pcm))["raw"].text
        if before == state.frame_offset:
            print("[]", flush=True)
            continue
        last = state.frames[-1] + 1 if state.frames else 0
        end_ms = state.frame_offset * FRAME_MS
        blank_ms = (state.frame_offset - last) * FRAME_MS
        print(json.dumps((delta, end_ms, blank_ms)), flush=True)


class Recognizer:
    """One model per runtime. A reset acknowledges all audio from the previous session."""

    def __init__(self, directory):
        from ..environment import child_environment

        self._process = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), str(Path(directory).resolve())],
            env=child_environment(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self._audio = queue.Queue(maxsize=64)
        self._results = queue.SimpleQueue()
        self._failure = None
        self._io = threading.Thread(target=self._exchange, daemon=True)
        self._io.start()
        try:
            self._wait_ready()
        except BaseException:
            self.close()
            raise

    def _exchange(self):
        # Keep pipe backpressure off the audio callback. One reply per packet preserves order.
        source, sink = self._process.stdout, self._process.stdin
        try:
            self._results.put(json.loads(source.readline()))
            while (payload := self._audio.get()) is not None:
                sink.write(struct.pack("<I", len(payload)))
                sink.write(payload)
                sink.flush()
                result = json.loads(source.readline())
                if result != []:
                    self._results.put(result)
        except (OSError, ValueError) as exc:
            self._failure = exc
            self._results.put(None)
        finally:
            sink.close()

    def _receive(self, timeout):
        result = self._results.get(timeout=timeout)
        if self._failure is not None:
            raise RuntimeError(
                "Speech recognition failed. Check the GigaAM process log."
            ) from self._failure
        return result

    def _wait_ready(self):
        try:
            while self._receive(120) is not None:
                pass
        except queue.Empty as exc:
            raise TimeoutError("GigaAM did not become ready") from exc

    def reset(self):
        if self._failure is not None:
            raise RuntimeError("GigaAM process stopped") from self._failure
        self._audio.put(b"", timeout=5)
        self._wait_ready()

    def push(self, pcm):
        """Queue mono float32 audio at 16 kHz and yield available transcript deltas."""
        if self._failure is not None:
            raise RuntimeError("GigaAM process stopped") from self._failure
        if len(pcm):
            try:
                self._audio.put_nowait(pcm.tobytes())
            except queue.Full as exc:
                raise RuntimeError("Speech recognition cannot keep up with incoming audio") from exc
        while True:
            try:
                yield self._receive(0)
            except queue.Empty:
                return

    def close(self):
        try:
            self._audio.put(None, timeout=1)
            self._process.wait(timeout=3)
        except (queue.Full, subprocess.TimeoutExpired):
            self._process.kill()
            self._process.wait()
        self._io.join()
        self._process.stdout.close()


if __name__ == "__main__":
    # The parent handles Ctrl+C and closes the input pipe after the last packet.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _serve(Path(sys.argv[1]))

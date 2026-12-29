"""Replay a recording at microphone speed while ASR and the Thinker work asynchronously."""

import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

EXAMPLES = Path(__file__).resolve().parent
SOURCE = EXAMPLES / "source_audio"
RESULTS = EXAMPLES / "resulting_audio"

RATE = 16_000
BLOCK = 1_280  # 80 ms


def result_path(name, override=None):
    """Keep earlier runs when the caller uses the default output directory."""
    if override is not None:
        return Path(override)
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.wav"
    number = 1
    while path.exists():
        number += 1
        path = RESULTS / f"{name}-{number}.wav"
    return path


@contextmanager
def stereo_wav(path, rate):
    """Write the user on the left and the assistant on the right, on one sample clock."""
    resampler = soxr.ResampleStream(RATE, rate, 1)
    empty = np.empty(0, dtype=np.float32)
    left = right = empty
    with sf.SoundFile(path, "x", rate, 2, format="WAV", subtype="PCM_16") as output:

        def write(pcm, audio):
            nonlocal left, right
            # A step can return zero or several frames. Pair samples in order across steps.
            left = np.concatenate((left, resampler.resample_chunk(pcm)))
            right = np.concatenate((right, audio))
            n = min(len(left), len(right))
            if n:
                output.write(np.column_stack((left[:n], right[:n])))
                left, right = left[n:], right[n:]

        try:
            yield write
        finally:
            left = np.concatenate((left, resampler.resample_chunk(empty, last=True)))
            tail = np.zeros((max(len(left), len(right)), 2), dtype=np.float32)
            tail[: len(left), 0] = left
            tail[: len(right), 1] = right
            output.write(tail)


def microphone(path, session):
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(samples):
        raise ValueError(f"Empty recording: {path}")
    pcm = samples.mean(axis=1)
    if rate != RATE:
        pcm = soxr.resample(pcm, rate, RATE)

    # Keep stepping after the recording ends. Closing a session discards pending audio.
    silence = np.zeros(BLOCK, dtype=np.float32)
    reply = ""
    quiet_blocks = 0
    start = time.monotonic()
    for offset in range(0, len(pcm) + 30 * RATE, BLOCK):
        time.sleep(max(0, start + offset / RATE - time.monotonic()))
        block = pcm[offset : offset + BLOCK]
        yield block if len(block) else silence

        for event in session.events():
            if event["type"] == "word":
                reply = ""
            elif event["type"] == "reply":
                reply = event["text"]  # Each update replaces the previous partial reply.

        if offset >= len(pcm) and reply and not session.responding:
            quiet_blocks += 1
            if quiet_blocks == 12:  # Leave room for buffered codec output and late ASR words.
                return
        else:
            quiet_blocks = 0
    raise TimeoutError(f"No complete reply within 30 seconds after {path}")

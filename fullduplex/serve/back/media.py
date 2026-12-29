"""Audio and image wire formats for a single duplex conversation."""

from io import BytesIO

import numpy as np
import soundfile as sf
from PIL import Image

SAMPLES = 1280
MAX_IMAGE = 512 * 1024
MAX_VOICE = 4 * 1024 * 1024


def audio(packet):
    if len(packet) != 2 * SAMPLES:
        raise ValueError("Expected 80 ms of audio")
    return np.frombuffer(packet, dtype="<i2").astype(np.float32) / 32768


def encode(samples):
    return np.clip(samples * 32768, -32768, 32767).astype("<i2").tobytes()


def image(packet):
    if len(packet) > MAX_IMAGE:
        raise ValueError("Image too large")
    try:
        with Image.open(BytesIO(packet), formats=["JPEG"]) as frame:
            if max(frame.size) > 1280:
                raise ValueError("Image too large")
            frame.load()
            rgb = frame.convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid JPEG") from exc
    # Discard metadata and trailing data before submitting a camera frame.
    out = BytesIO()
    rgb.save(out, "JPEG", quality=85)
    return out.getvalue()


def reference(packet):
    if len(packet) > MAX_VOICE:
        raise ValueError("Reference too large")
    source = BytesIO(packet)
    try:
        info = sf.info(source)
    except sf.LibsndfileError as exc:
        raise ValueError("Invalid WAV") from exc
    if (
        info.format != "WAV"
        or info.channels not in (1, 2)
        or not 8000 <= info.samplerate <= 48000
        or not 0.16 < info.duration <= 20
    ):
        raise ValueError("Expected a WAV longer than 160 ms and up to 20 seconds")
    source.seek(0)
    return source

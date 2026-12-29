"""Manage the private vLLM process for the lifetime of the browser demo."""

import asyncio
import base64
import io
import json
import logging
import os
import shutil
import signal
import socket
import sys
import tempfile
import time
from contextlib import asynccontextmanager, nullcontext, suppress

from aiohttp import ClientError, ClientSession, ClientTimeout

from ..core.environment import child_environment

logger = logging.getLogger(__name__)


def _vllm_executable():
    # Prefer the same environment even when the CLI is invoked without activation.
    command = shutil.which("vllm", path=os.path.dirname(sys.executable)) or shutil.which("vllm")
    if not command:
        raise RuntimeError(
            "Local Thinker requires vLLM. Run uv sync --locked --extra local "
            "or add --extra local to uv run."
        )
    return command


def _environment(gpu):
    env = child_environment()
    env["VLLM_NO_USAGE_STATS"] = "1"
    for name in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(name, None)
    if not shutil.which("nvcc"):
        env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        env.setdefault("VLLM_USE_DEEP_GEMM", "0")
    if gpu is not None:
        if "CUDA_VISIBLE_DEVICES" in env:
            devices = env["CUDA_VISIBLE_DEVICES"].split(",")
            if gpu >= len(devices) or not devices[gpu].strip():
                raise ValueError("Thinker GPU is outside CUDA_VISIBLE_DEVICES")
            env["CUDA_VISIBLE_DEVICES"] = devices[gpu].strip()
        else:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return env


async def _warm_vision(http, settings):
    """Compile the image path once with a synthetic frame on the managed server."""
    from PIL import Image

    image = io.BytesIO()
    Image.new("RGB", (320, 240)).save(image, format="JPEG")
    url = "data:image/jpeg;base64," + base64.b64encode(image.getvalue()).decode()
    content = [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "Describe the image."},
    ]
    body = {
        "model": settings.model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 1,
        "temperature": 0,
    }
    async with http.post(
        settings.url + "/v1/chat/completions",
        json=body,
        timeout=ClientTimeout(total=None),
        allow_redirects=False,
    ) as res:
        if res.status != 200 or not (await res.json()).get("choices"):
            raise RuntimeError(f"Local vision warmup failed (HTTP {res.status})")


async def _ready(process, settings):
    started = time.monotonic()
    report_at = started + 30
    async with ClientSession(timeout=ClientTimeout(total=2)) as http:
        while process.returncode is None:
            try:
                async with http.get(settings.url + "/v1/models", allow_redirects=False) as res:
                    if res.status == 200:
                        models = (await res.json())["data"]
                        if not any(item["id"] == settings.model for item in models):
                            raise RuntimeError("Unexpected local vLLM model")
                        break
            except (ClientError, TimeoutError):
                pass
            now = time.monotonic()
            if now >= report_at:
                logger.info("Waiting for the local Thinker (%.0f s)...", now - started)
                report_at = now + 30
            await asyncio.sleep(0.5)
        else:
            raise RuntimeError(f"vLLM exited during startup (status {process.returncode})")
        if settings.vision:
            logger.info("Warming up image processing...")
            await _warm_vision(http, settings)


async def _stop(process):
    # Let the API server stop its own engine before cleaning up the process group.
    with suppress(ProcessLookupError):
        process.terminate()
    try:
        await asyncio.wait_for(process.wait(), timeout=20)
    except TimeoutError:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        await process.wait()
    else:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
            for _ in range(10):
                await asyncio.sleep(0.1)
                os.killpg(process.pid, 0)
            os.killpg(process.pid, signal.SIGKILL)


@asynccontextmanager
async def local_server(settings, *, verbose=False):
    """Start vLLM on loopback and stop only the process group created here."""
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", settings.port))
        except OSError:
            raise RuntimeError(f"Local Thinker port {settings.port} is unavailable") from None
    args = [
        _vllm_executable(),
        "serve",
        settings.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(settings.port),
        "--max-model-len",
        str(settings.max_model_len),
        "--gpu-memory-utilization",
        str(settings.gpu_memory_utilization),
        "--max-num-seqs",
        "1",
        "--shutdown-timeout",
        "8",
        "--enable-prefix-caching",
    ]
    if settings.quantization:
        args.extend(["--quantization", settings.quantization])
    if settings.vision:
        args.extend(["--limit-mm-per-prompt", '{"image":1,"video":0}'])
        if settings.max_pixels:
            args.extend(["--mm-processor-kwargs", json.dumps({"max_pixels": settings.max_pixels})])
    logger.info("Starting local Thinker %s...", settings.model)
    if not verbose:
        args.extend(["--disable-log-stats", "--disable-uvicorn-access-log"])
    env = _environment(settings.gpu)
    with (
        nullcontext()
        if verbose
        else tempfile.NamedTemporaryFile(prefix="fullduplex-vllm-", suffix=".log")
    ) as log:
        if log:
            logger.info("vLLM log: %s", log.name)
        process = await asyncio.create_subprocess_exec(
            *args, env=env, start_new_session=True, stdout=log, stderr=log
        )
        try:
            try:
                async with asyncio.timeout(settings.startup_timeout):
                    await _ready(process, settings)
            except TimeoutError:
                raise RuntimeError("Timed out waiting for the local Thinker") from None
            yield
        finally:
            await _stop(process)

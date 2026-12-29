"""Single-session HTTP and WebSocket application."""

import asyncio
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import WSMsgType, web

from . import media
from .catalog import Catalog

FRONT = Path(__file__).resolve().parents[1] / "front"
PERSONA = FRONT.parent / "configs" / "persona.txt"
PROMPT_MAX_CHARS = 8192
logger = logging.getLogger(__name__)


def application(load, voices, tools=None, origin=None, *, allowed_tools=None, thinker=None):
    default_persona = PERSONA.read_text(encoding="utf-8").strip()
    catalog = Catalog(tools, allowed_tools) if tools is not None else None
    app = web.Application()
    slot = asyncio.Lock()
    executor = ThreadPoolExecutor(max_workers=1)

    async def run(fn, *args, **kwargs):
        return await asyncio.get_running_loop().run_in_executor(
            executor, partial(fn, *args, **kwargs)
        )

    async def lifetime(app):
        nonlocal runtime
        started = time.monotonic()
        with executor:
            async with thinker or nullcontext():
                logger.info("Loading Talker, audio codec and speech recognition...")
                runtime = await run(load)
                try:
                    logger.info("Warming up the audio stream...")
                    await run(runtime.warmup)
                    logger.info("Models ready in %.1f s", time.monotonic() - started)
                    yield
                finally:
                    await run(runtime.close)

    runtime = None
    app.cleanup_ctx.append(lifetime)

    async def index(request):
        return web.FileResponse(FRONT / "index.html", headers={"Cache-Control": "no-cache"})

    async def info(request):
        return web.json_response(
            {
                "voices": list(voices),
                "tools": catalog.names if catalog else [],
                "prompt": default_persona,
                "prompt_max_chars": PROMPT_MAX_CHARS,
                "busy": slot.locked(),
                "cuda_graphs": runtime.cuda_graphs,
                "external": runtime.config.thinker_backend != "vllm"
                or urlsplit(getattr(runtime.config, "thinker_url", "")).hostname
                not in ("localhost", "127.0.0.1", "::1"),
                "video": runtime.config.supports_video,
            }
        )

    async def sample(request):
        path = voices.get(request.match_info["voice"])
        if not path:
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def begin(ws):
        options = await ws.receive_json(timeout=10)
        if not isinstance(options, dict) or options.get("type") != "start":
            raise ValueError("Expected start")
        prompt = options.get("prompt")
        if prompt is not None and (not isinstance(prompt, str) or len(prompt) > PROMPT_MAX_CHARS):
            raise ValueError("Invalid persona prompt")
        persona = (prompt or "").strip() or default_persona
        if options.keys() - {"type", "voice", "upload", "prompt", "tools"}:
            raise ValueError("Unknown start option")
        for flag in ("tools", "upload"):
            if not isinstance(options.get(flag, False), bool):
                raise TypeError(f"Expected a boolean {flag} flag")
        name = options.get("voice", "")
        if not isinstance(name, str):
            raise TypeError("Expected a voice ID")
        enabled = catalog if options.get("tools") and catalog and catalog.names else None
        if options.get("upload"):
            voice = await run(media.reference, await ws.receive_bytes(timeout=10))
        else:
            voice = voices.get(name) if name else next(iter(voices.values()), None)
            if voice is None:
                raise ValueError("Select a preset voice or upload a reference")
        return await run(
            runtime.open,
            voice,
            system_prompt=f"{persona}\n\n{runtime.config.system_prompt}",
            tools=enabled,
            fillers=enabled.fillers if enabled else None,
        )

    async def converse(ws, session):
        await ws.send_json({"type": "ready", "sample_rate": runtime.output_rate})
        frames = asyncio.Queue(maxsize=8)
        sending = asyncio.Lock()

        def step(pcm):
            try:
                audio = session.step(pcm)
                return audio, list(session.events())
            except Exception as exc:
                raise RuntimeError("Audio processing failed") from exc

        async def receive():
            while True:
                msg = await ws.receive(timeout=10)
                if msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR):
                    return
                if msg.type == WSMsgType.TEXT:
                    if json.loads(msg.data) != {"type": "video.clear"}:
                        raise ValueError("Unexpected event")
                    await run(session.video, None)
                elif msg.type == WSMsgType.BINARY and msg.data[:1] == b"\x01":
                    if not runtime.config.supports_video:
                        raise ValueError("Video is disabled")
                    jpeg = await asyncio.to_thread(media.image, msg.data[1:])
                    await run(session.video, jpeg)
                    async with asyncio.timeout(3), sending:
                        await ws.send_json({"type": "video.ack"})
                elif msg.type == WSMsgType.BINARY and msg.data[:1] == b"\x00":
                    frames.put_nowait(media.audio(msg.data[1:]))
                else:
                    raise ValueError("Invalid packet")

        async def process():
            while True:
                pcm = await frames.get()
                out, events = await run(step, pcm)
                async with asyncio.timeout(3), sending:
                    if out.size:
                        await ws.send_bytes(media.encode(out))
                    await ws.send_json({"type": "step", "events": events})

        tasks = [asyncio.create_task(fn()) for fn in (receive, process)]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def connect(request):
        allowed = origin or f"{request.scheme}://{request.host}"
        if request.headers.get("Origin", allowed) != allowed:
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(max_msg_size=media.MAX_VOICE + 1, compress=False, timeout=2)
        await ws.prepare(request)
        if slot.locked():
            await ws.send_json({"type": "busy"})
            await ws.close(code=1013)
            return ws
        async with slot:
            session = None
            try:
                stage = "start"
                session = await begin(ws)
                stage = "stream"
                await converse(ws, session)
            except (ValueError, TypeError):
                await ws.close(code=1008, message=b"Invalid input")
            except (asyncio.QueueFull, TimeoutError):
                await ws.close(code=1013, message=b"Stream timeout or backlog")
            except Exception as exc:
                logger.error(
                    "Session failed during %s (%s)", stage, type(exc.__cause__ or exc).__name__
                )
                await ws.close(code=1011, message=b"Session failed")
            finally:
                if session is not None:
                    await run(session.close)
                await ws.close()
        return ws

    app.add_routes(
        [
            web.get("/", index),
            web.get("/info", info),
            web.get("/voice/{voice}", sample),
            web.get("/ws", connect),
        ]
    )
    for name in (
        "app.js",
        "audio.js",
        "playback.js",
        "styles.css",
        "cards.js",
        "recording.js",
    ):

        async def asset(request, filename=name):
            return web.FileResponse(FRONT / filename, headers={"Cache-Control": "no-cache"})

        app.router.add_get("/" + name, asset)
    return app

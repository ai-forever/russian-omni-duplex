"""HTTP streaming shared by local and hosted text models."""

import json
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import requests


@dataclass(frozen=True)
class HostedSettings:
    key: str | None = field(default=None, repr=False)
    proxy: str | None = field(default=None, repr=False)
    ca_bundle: str | None = None
    scope: str | None = None
    verify_tls: bool = True

    def validate(self, url):
        if self.verify_tls is False and self.ca_bundle:
            raise ValueError("Cannot combine ca_bundle with verify_tls = false")
        target = urlsplit(url)
        if not target.hostname or target.username is not None or target.query or target.fragment:
            raise ValueError("Invalid Thinker base URL")
        if target.scheme != "https" and not (
            target.scheme == "http" and target.hostname in ("localhost", "127.0.0.1", "::1")
        ):
            raise ValueError("Use HTTPS for a remote Thinker")
        if self.proxy:
            proxy = urlsplit(self.proxy)
            if proxy.scheme not in {"http", "https"} or not proxy.hostname:
                raise ValueError("Invalid Thinker proxy")


class Transport:
    def __init__(self, url, model, settings=None):
        self.base = url.rstrip("/")
        if not self.base.endswith("/v1"):
            self.base += "/v1"
        (settings or HostedSettings()).validate(url)
        self.model = model
        self.http = requests.Session()
        self.http.trust_env = False
        if settings and settings.proxy:
            self.http.proxies.update(http=settings.proxy, https=settings.proxy)
        if settings and settings.ca_bundle:
            self.http.verify = settings.ca_bundle

    def request(self, path, payload, stream=True):
        try:
            response = self.http.post(
                self.base + path,
                json={"model": self.model, **payload, "stream": stream},
                stream=stream,
                timeout=(5, 15),
                allow_redirects=False,
            )
        except requests.RequestException:
            raise RuntimeError("Thinker connection failed") from None
        if response.status_code != 200:
            response.close()
            raise RuntimeError(f"Thinker returned HTTP {response.status_code}")
        return response

    def events(self, path, payload, cancelled):
        # Authorization may have completed after the user interrupted the turn.
        if cancelled():
            return
        deadline = time.monotonic() + 60
        try:
            with self.request(path, payload) as response:
                if (
                    not response.headers.get("Content-Type", "")
                    .lower()
                    .startswith("text/event-stream")
                ):
                    raise ValueError("Expected an SSE response")
                for line in response.iter_lines(chunk_size=1):
                    if cancelled():
                        return
                    if time.monotonic() > deadline:
                        raise TimeoutError("Generation timed out")
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        return
                    event = json.loads(data)
                    if not isinstance(event, dict) or event.get("error") is not None:
                        raise RuntimeError("Thinker stream error")
                    if event.get("choices"):
                        choice = event["choices"][0]
                        if not isinstance(choice, dict) or not isinstance(
                            choice.get("delta") or {}, dict
                        ):
                            raise ValueError("Invalid completion choice")
                        yield choice
        except requests.RequestException:
            raise RuntimeError("Thinker stream failed") from None
        raise RuntimeError("Incomplete Thinker stream")

    def close(self):
        self.http.close()

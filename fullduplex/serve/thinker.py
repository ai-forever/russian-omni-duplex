"""Read a trusted Thinker configuration before allocating model memory."""

import logging
import os
import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from ..core.thinker.gigachat import API
from ..core.thinker.transport import HostedSettings


class _Settings(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, str_strip_whitespace=True, str_min_length=1
    )
    model: str


class Local(_Settings):
    provider: Literal["local"]
    quantization: Literal["fp8"] | None = None
    vision: bool = True
    max_pixels: int | None = Field(default=None, gt=0)
    gpu: int | None = Field(default=None, ge=0)
    port: int = Field(default=8077, ge=1, le=65535)
    max_model_len: int = Field(default=16384, gt=0)
    gpu_memory_utilization: float = Field(default=0.5, gt=0, lt=1)
    startup_timeout: int = Field(default=600, gt=0)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"


class _Hosted(_Settings):
    proxy_env: str | None = None
    ca_bundle: str | None = None


class OpenAI(_Hosted):
    provider: Literal["openai"]
    base_url: str
    api_key_env: str | None = None
    vision: bool = True


class GigaChat(_Hosted):
    provider: Literal["gigachat"]
    verify_tls: bool = False
    credentials_env: str = "GIGACHAT_CREDENTIALS"
    scope: Literal["GIGACHAT_API_PERS", "GIGACHAT_API_B2B", "GIGACHAT_API_CORP"] = (
        "GIGACHAT_API_PERS"
    )


_SETTINGS = TypeAdapter(Annotated[Local | OpenAI | GigaChat, Field(discriminator="provider")])


def _secret(name):
    if name is None:
        return None
    if not name.isidentifier():
        raise ValueError("Expected an environment variable name")
    value = os.getenv(name)
    if not value or not value.strip():
        raise ValueError(f"Set the environment variable {name}")
    return value.strip()


def configure(path: Path, config, *, download_only=False):
    """Apply the selected backend and return its launch settings if managed locally."""
    try:
        with path.open("rb") as src:
            settings = _SETTINGS.validate_python(tomllib.load(src))
    except tomllib.TOMLDecodeError:
        raise ValueError(f"Invalid TOML in {path}") from None
    except ValidationError as exc:
        fields = [".".join(map(str, e["loc"])) or "provider" for e in exc.errors()]
        raise ValueError(f"Invalid Thinker settings in {path}: {', '.join(fields)}") from None

    config.thinker_model = settings.model
    if isinstance(settings, Local):
        config.thinker_backend = "vllm"
        config.thinker_url = settings.url
        config.vision_enabled = settings.vision
        return settings

    config.thinker_backend = settings.provider
    config.vision_enabled = isinstance(settings, OpenAI) and settings.vision
    config.thinker_url = settings.base_url if isinstance(settings, OpenAI) else API
    if download_only:
        return None
    verify_tls = True
    if isinstance(settings, GigaChat):
        verify_tls = settings.verify_tls
        if settings.ca_bundle and "verify_tls" not in settings.model_fields_set:
            verify_tls = True
    ca = None
    if settings.ca_bundle:
        ca = (path.parent / settings.ca_bundle).resolve()
        if not ca.is_file():
            raise ValueError("Thinker CA bundle not found")
    if isinstance(settings, OpenAI):
        key = _secret(settings.api_key_env)
    else:
        key = _secret(settings.credentials_env)
    config.thinker_settings = HostedSettings(
        key=key,
        proxy=_secret(settings.proxy_env),
        ca_bundle=str(ca) if ca else None,
        scope=settings.scope if isinstance(settings, GigaChat) else None,
        verify_tls=verify_tls,
    )
    config.thinker_settings.validate(config.thinker_url)
    if not verify_tls:
        logging.getLogger(__name__).warning(
            "TLS certificate verification is disabled for GigaChat OAuth and API requests."
        )
    return None

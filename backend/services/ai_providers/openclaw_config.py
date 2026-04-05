"""Helpers for loading provider credentials from OpenClaw config."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

DEFAULT_OPENCLAW_CONFIG_PATH = Path.home() / ".openclaw" / "openclaw.json"
DEFAULT_OPENCLAW_PROVIDER_ID = "custom-ai-leihuo-netease-com"


def load_openclaw_provider_config(
    config_path: str | Path | None = None,
    provider_id: str | None = None,
) -> Tuple[str, str]:
    path = Path(config_path or DEFAULT_OPENCLAW_CONFIG_PATH).expanduser().resolve()
    provider = provider_id or DEFAULT_OPENCLAW_PROVIDER_ID

    try:
        config = json.loads(path.read_text())
    except FileNotFoundError as exc:
        raise ValueError(f"OpenClaw config not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse OpenClaw config: {exc}") from exc

    try:
        provider_cfg = config["models"]["providers"][provider]
        base_url = str(provider_cfg["baseUrl"]).rstrip("/")
        api_key = str(provider_cfg["apiKey"])
    except KeyError as exc:
        raise ValueError(
            f"Missing provider config for {provider!r} in {path}: {exc}"
        ) from exc

    if not base_url or not api_key:
        raise ValueError(
            f"Provider {provider!r} in {path} is missing baseUrl or apiKey"
        )

    return base_url, api_key


def normalize_openclaw_base_url(base_url: str) -> str:
    trimmed = base_url.rstrip("/")
    if trimmed.endswith("/v1"):
        return trimmed[:-3]
    return trimmed

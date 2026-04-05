"""Image generation provider that reads credentials from OpenClaw config.

For the current local gateway setup, image generation is routed through an
OpenAI-compatible chat/completions endpoint using multimodal content blocks.
The returned image is exposed as a URL in assistant content blocks and is then
fetched back into a PIL image.
"""

from __future__ import annotations

import io
import logging
import time
from typing import List, Optional

import requests
from PIL import Image
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from config import get_config
from services.image_generation_reporting import add_attempt, finalize_failure, reset_image_generation_report
from ..openclaw_config import (
    DEFAULT_OPENCLAW_CONFIG_PATH,
    DEFAULT_OPENCLAW_PROVIDER_ID,
    load_openclaw_provider_config,
)
from .base import ImageProvider

logger = logging.getLogger(__name__)

FALLBACK_MODELS = [
    "wan2.7-image-pro",
]


def _is_retryable_image_error(exc: Exception) -> bool:
    if isinstance(exc, requests.exceptions.HTTPError) and exc.response is not None:
        return exc.response.status_code in (429, 500, 502, 503, 504)
    if isinstance(exc, requests.exceptions.RequestException):
        return True
    return False


class OpenClawImageProvider(ImageProvider):
    """Image generation via OpenClaw-configured provider credentials."""

    def __init__(
        self,
        model: str = "wan2.7-image-pro",
        config_path: str | None = None,
        provider_id: str | None = None,
        auth_mode: str = "bearer",
    ):
        self.model = model
        self.config_path = config_path or str(DEFAULT_OPENCLAW_CONFIG_PATH)
        self.provider_id = provider_id or DEFAULT_OPENCLAW_PROVIDER_ID
        self.auth_mode = auth_mode

    def _load_credentials(self) -> tuple[str, str]:
        base_url, api_key = load_openclaw_provider_config(
            config_path=self.config_path,
            provider_id=self.provider_id,
        )
        return base_url.rstrip('/'), api_key

    def _headers(self, api_key: str) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.auth_mode == "x-goog-api-key":
            headers["x-goog-api-key"] = api_key
        else:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    @staticmethod
    def _resolution_hint_text(resolution: str) -> str:
        return {
            "1K": "Target output resolution: about 1K / 1024px.",
            "2K": "Target output resolution: about 2K / 2048px.",
            "4K": "Target output resolution: about 4K / 4096px.",
        }.get(resolution, "Target output resolution: about 2K / 2048px.")

    def _build_prompt_text(
        self,
        prompt: str,
        ref_images: Optional[List[Image.Image]],
        resolution: str,
    ) -> str:
        if ref_images:
            logger.warning("OpenClaw wan2.7-image-pro path does not yet support reference images; falling back to text-only prompt")
            return (
                "Generate an image inspired by the user's intent. "
                f"{self._resolution_hint_text(resolution)} "
                f"Preserve the user's creative intent as much as possible. {prompt}"
            )
        return f"Generate an image. {self._resolution_hint_text(resolution)} {prompt}"

    @staticmethod
    def _extract_image_url(result: dict) -> str:
        choices = result.get("choices") or []
        for choice in choices:
            message = choice.get("message") or {}
            content = message.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "image" and block.get("image"):
                        return str(block["image"])
            elif isinstance(content, str) and content.startswith("http"):
                return content
        raise ValueError("No image URL found in chat/completions response")

    @staticmethod
    def _download_image(url: str) -> Image.Image:
        resp = requests.get(url, timeout=get_config().GENAI_TIMEOUT)
        resp.raise_for_status()
        image = Image.open(io.BytesIO(resp.content))
        image.load()
        return image

    @retry(
        retry=retry_if_exception(_is_retryable_image_error),
        stop=stop_after_attempt(max(get_config().GENAI_MAX_RETRIES + 3, 6)),
        wait=wait_exponential(multiplier=3, min=8, max=90),
        reraise=True,
    )
    def _generate_image_with_model(
        self,
        model: str,
        prompt: str,
        ref_images: Optional[List[Image.Image]] = None,
        aspect_ratio: str = "16:9",
        resolution: str = "2K",
        enable_thinking: bool = False,
        thinking_budget: int = 0,
    ) -> Optional[Image.Image]:
        base_url, api_key = self._load_credentials()
        endpoint = f"{base_url}/chat/completions"
        prompt_text = self._build_prompt_text(prompt, ref_images, resolution)
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt_text,
                        }
                    ],
                }
            ],
            "stream": False,
        }

        logger.debug(
            "Calling OpenClaw image endpoint model=%s provider=%s aspect_ratio=%s resolution=%s refs=%s",
            model,
            self.provider_id,
            aspect_ratio,
            resolution,
            len(ref_images) if ref_images else 0,
        )

        response = requests.post(
            endpoint,
            headers=self._headers(api_key),
            json=payload,
            timeout=get_config().GENAI_TIMEOUT,
        )
        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After")
            wait_seconds = 0
            try:
                wait_seconds = int(retry_after) if retry_after else 0
            except Exception:
                wait_seconds = 0
            if wait_seconds > 0:
                logger.warning("Image generation hit 429; sleeping %ss before retry", wait_seconds)
                time.sleep(wait_seconds)
        response.raise_for_status()
        result = response.json()

        image_url = self._extract_image_url(result)
        logger.debug("Received image URL from local gateway: %s", image_url)
        return self._download_image(image_url)

    def _fallback_chain(self) -> List[str]:
        chain = [self.model]
        for candidate in FALLBACK_MODELS:
            if candidate not in chain:
                chain.append(candidate)
        return chain

    def generate_image(
        self,
        prompt: str,
        ref_images: Optional[List[Image.Image]] = None,
        aspect_ratio: str = "16:9",
        resolution: str = "2K",
        enable_thinking: bool = False,
        thinking_budget: int = 0,
    ) -> Optional[Image.Image]:
        reset_image_generation_report()
        last_error: Exception | None = None
        previous_model: str | None = None

        for model in self._fallback_chain():
            try:
                image = self._generate_image_with_model(
                    model=model,
                    prompt=prompt,
                    ref_images=ref_images,
                    aspect_ratio=aspect_ratio,
                    resolution=resolution,
                    enable_thinking=enable_thinking,
                    thinking_budget=thinking_budget,
                )
                add_attempt(
                    model=model,
                    success=True,
                    degraded_from=previous_model,
                )
                if previous_model:
                    logger.warning("Image generation degraded from %s to %s and succeeded", previous_model, model)
                return image
            except Exception as e:
                error_text = f"{type(e).__name__}: {str(e)}"
                add_attempt(
                    model=model,
                    success=False,
                    error=error_text,
                    degraded_from=previous_model,
                )
                last_error = e
                if previous_model:
                    logger.warning("Fallback image model %s failed after degradation from %s: %s", model, previous_model, error_text)
                else:
                    logger.warning("Primary image model %s failed: %s", model, error_text)
                previous_model = model

        final_error = f"All image generation models failed. Last error: {type(last_error).__name__}: {str(last_error)}" if last_error else "All image generation models failed"
        finalize_failure(final_error)
        raise Exception(final_error) from last_error

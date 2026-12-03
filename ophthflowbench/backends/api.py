"""OpenAI-compatible and native Zhipu chat completions with bounded retries."""

from __future__ import annotations

import os
import time
from pathlib import Path

from ..config import RunConfig, resolve_api_config
from .images import image_data_url, load_images


def extract_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            item if isinstance(item, str) else str(item.get("text") or item.get("content") or "")
            for item in content
            if isinstance(item, (str, dict))
        )
    return ""


class APIBackend:
    def __init__(self, config: RunConfig, max_images: int = 0, *, client=None):
        config = resolve_api_config(config)
        self.config = config
        forbidden = {"model", "messages", "api_key", "timeout"} & config.request_options.keys()
        if forbidden:
            raise ValueError(f"request_options cannot override {sorted(forbidden)}")
        if client is not None:
            self.client = client
            return
        api_key = os.getenv(config.api_key_env)
        if not api_key:
            raise ValueError(f"Missing API key environment variable: {config.api_key_env}")
        if config.backend == "zhipu":
            from zai import ZhipuAiClient

            client_class = ZhipuAiClient
        else:
            from openai import OpenAI

            client_class = OpenAI
        self.client = client_class(
            api_key=api_key, base_url=config.api_base, timeout=config.timeout, max_retries=0
        )

    def generate(self, question: str, image_paths: list[Path]) -> str:
        content = [{"type": "text", "text": question}]
        with load_images(image_paths) as images:
            content.extend(
                {"type": "image_url", "image_url": {"url": image_data_url(image)}}
                for image in images
            )
        config = self.config
        options = {
            "model": config.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
        }
        if config.backend == "zhipu":
            options["thinking"] = {"type": "disabled"}
        else:
            options["timeout"] = config.timeout
        options.update(config.request_options)
        options = {key: value for key, value in options.items() if value is not None}
        last_error = None
        for attempt in range(config.retries):
            try:
                response = self.client.chat.completions.create(**options)
                if not response.choices:
                    raise ValueError("API response has no choices")
                message = response.choices[0].message
                text = extract_text(getattr(message, "content", None))
                if not text.strip():
                    raise ValueError("API response is empty or refused")
                return text.strip()
            except Exception as exc:
                last_error = exc
                if attempt + 1 < config.retries:
                    time.sleep(config.retry_backoff**attempt)
        raise RuntimeError(
            f"API response failed after {config.retries} attempts: {last_error}"
        ) from last_error

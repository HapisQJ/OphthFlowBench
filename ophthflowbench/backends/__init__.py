"""Backend factory. Import only the dependencies needed by the selected model."""

from importlib import import_module
from pathlib import Path
from typing import Protocol

from ..config import RunConfig


class Backend(Protocol):
    def generate(self, question: str, image_paths: list[Path]) -> str: ...


_BACKENDS = {
    "vllm": ("vllm", "VLLMBackend"),
    "openai": ("api", "APIBackend"),
    "zhipu": ("api", "APIBackend"),
    "chiron": ("chiron", "ChironBackend"),
    "llava-med": ("llava_med", "LlavaMedBackend"),
    "huatuo": ("huatuo", "HuatuoBackend"),
}
BACKENDS = tuple(_BACKENDS)


def create_backend(config: RunConfig, max_images: int) -> Backend:
    module, class_name = _BACKENDS[config.backend]
    backend_class = getattr(import_module(f"{__name__}.{module}"), class_name)
    return backend_class(config, max_images)

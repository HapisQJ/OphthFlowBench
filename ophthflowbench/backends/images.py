"""Shared local-image IO, imported lazily by model backends."""

import base64
from contextlib import ExitStack, contextmanager
from io import BytesIO
from pathlib import Path


@contextmanager
def load_images(paths: list[Path], min_side: int = 0, *, size: tuple[int, int] | None = None):
    from PIL import Image

    with ExitStack() as stack:
        images = []
        for path in paths:
            with Image.open(path) as source:
                image = source.convert("RGB")
            stack.callback(image.close)
            target = size
            if target is None and min_side and min(image.size) < min_side:
                factor = min_side / min(image.size)
                target = (
                    max(min_side, round(image.width * factor)),
                    max(min_side, round(image.height * factor)),
                )
            if target is not None and target != image.size:
                image = image.resize(target)
                stack.callback(image.close)
            images.append(image)
        yield images


def image_data_url(image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

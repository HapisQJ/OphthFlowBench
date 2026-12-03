"""Chiron native chat with the original InternVL-style dynamic image tiling."""

from __future__ import annotations

from pathlib import Path

from ..config import (
    CHIRON_MODEL_DEFAULTS,
    RunConfig,
    device_and_dtype,
    transformers_generation_options,
)


def dynamic_preprocess(
    image,
    image_size: int = CHIRON_MODEL_DEFAULTS["input_size"],
    max_num: int = CHIRON_MODEL_DEFAULTS["max_patches"],
) -> list:
    width, height = image.size
    ratios = {
        (i, j)
        for n in range(1, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if 1 <= i * j <= max_num
    }
    best, distance = (1, 1), float("inf")
    for ratio in sorted(ratios, key=lambda pair: pair[0] * pair[1]):
        diff = abs(width / height - ratio[0] / ratio[1])
        if diff < distance or (
            diff == distance and width * height > 0.5 * image_size**2 * ratio[0] * ratio[1]
        ):
            best, distance = ratio, diff
    columns, rows = best
    resized = image.resize((image_size * columns, image_size * rows))
    try:
        patches = [
            resized.crop(
                (
                    (i % columns) * image_size,
                    (i // columns) * image_size,
                    (i % columns + 1) * image_size,
                    (i // columns + 1) * image_size,
                )
            )
            for i in range(columns * rows)
        ]
    finally:
        resized.close()
    if len(patches) > 1:
        patches.append(image.resize((image_size, image_size)))
    return patches


class ChironBackend:
    def __init__(self, config: RunConfig, max_images: int = 0):
        import torch
        import torchvision.transforms as transforms
        from torchvision.transforms.functional import InterpolationMode
        from transformers import AutoModel, AutoTokenizer

        self.config, self.torch = config, torch
        torch.manual_seed(config.seed)
        options = {**CHIRON_MODEL_DEFAULTS, **config.model_options}
        self.input_size = options.pop("input_size")
        self.max_patches = options.pop("max_patches")
        self.retry_patches = options.pop("oom_retry_patches")
        if min(self.input_size, self.max_patches, self.retry_patches) <= 0:
            raise ValueError("Chiron image size and patch limits must be positive")
        device, self.dtype = device_and_dtype(config)
        trust = config.trust_remote_code if config.trust_remote_code is not None else True
        kwargs = {
            "torch_dtype": self.dtype,
            "load_in_8bit": False,
            "low_cpu_mem_usage": True,
            "trust_remote_code": trust,
            "device_map": "auto" if config.device == "auto" else device,
            **options,
        }
        try:
            self.model = AutoModel.from_pretrained(config.model, **kwargs).eval()
        except TypeError as exc:
            if "use_flash_attn" not in str(exc):
                raise
            kwargs.pop("use_flash_attn", None)
            self.model = AutoModel.from_pretrained(config.model, **kwargs).eval()
        self.device = next(self.model.parameters()).device
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model, trust_remote_code=trust, use_fast=False, **config.processor_options
        )
        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    (self.input_size, self.input_size), interpolation=InterpolationMode.BICUBIC
                ),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ]
        )

    def _infer(self, question: str, image_paths: list[Path], max_patches: int) -> str:
        from PIL import Image

        tensors, counts = [], []
        for path in image_paths:
            with Image.open(path) as source:
                image = source.convert("RGB")
            try:
                patches = dynamic_preprocess(image, self.input_size, max_patches)
                try:
                    tensor = self.torch.stack([self.transform(patch) for patch in patches])
                finally:
                    for patch in patches:
                        patch.close()
            finally:
                image.close()
            counts.append(tensor.shape[0])
            tensors.append(tensor.to(device=self.device, dtype=self.dtype))
        pixels = self.torch.cat(tensors, dim=0) if tensors else None
        options = {"num_patches_list": counts} if counts else {}
        with self.torch.inference_mode():
            output = self.model.chat(
                self.tokenizer,
                pixels,
                question,
                transformers_generation_options(self.config),
                **options,
            )
        return str(output).strip()

    def generate(self, question: str, image_paths: list[Path]) -> str:
        if image_paths:
            placeholders = "\n".join(f"Image-{i}: <image>" for i in range(1, len(image_paths) + 1))
            question = f"You are given a medical visual question with one or more images.\n{placeholders}\n\n{question}"
        try:
            return self._infer(question, image_paths, self.max_patches)
        except Exception as exc:
            oom = (
                isinstance(exc, self.torch.OutOfMemoryError) or "out of memory" in str(exc).lower()
            )
            if not oom or not image_paths or self.retry_patches >= self.max_patches:
                raise
        # Release the first attempt's traceback and tensors before retrying.
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
            self.torch.cuda.ipc_collect()
        return self._infer(question, image_paths, self.retry_patches)

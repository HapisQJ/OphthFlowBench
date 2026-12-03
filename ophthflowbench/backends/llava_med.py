"""Inference for the Hugging Face conversion of LLaVA-Med."""

from __future__ import annotations

from pathlib import Path

from ..config import RunConfig, device_and_dtype, transformers_generation_options
from .images import load_images


class LlavaMedBackend:
    def __init__(self, config: RunConfig, max_images: int = 0):
        import torch
        from transformers import AutoProcessor, LlavaForConditionalGeneration

        self.config, self.torch = config, torch
        torch.manual_seed(config.seed)
        device, dtype = device_and_dtype(config)
        options = {
            "torch_dtype": dtype,
            "low_cpu_mem_usage": True,
            "device_map": "auto" if config.device == "auto" else device,
            **config.model_options,
        }
        if config.trust_remote_code is not None:
            options["trust_remote_code"] = config.trust_remote_code
        try:
            self.model = LlavaForConditionalGeneration.from_pretrained(
                config.model, **options
            ).eval()
        except ValueError as exc:
            if "accelerate" not in str(exc).lower():
                raise
            options.pop("device_map", None)
            self.model = (
                LlavaForConditionalGeneration.from_pretrained(config.model, **options)
                .to(device)
                .eval()
            )
        self.device = next(self.model.parameters()).device
        self.dtype = self.model.dtype
        self.processor = AutoProcessor.from_pretrained(config.model, **config.processor_options)

    def _move_inputs(self, inputs: dict) -> dict:
        return {
            key: value.to(device=self.device, dtype=self.dtype)
            if value.is_floating_point()
            else value.to(device=self.device)
            for key, value in inputs.items()
        }

    def generate(self, question: str, image_paths: list[Path]) -> str:
        config = self.config
        with load_images(image_paths) as images:
            prompt = "<image>\n" * len(images) + f"USER: {question}\nASSISTANT:"
            inputs = self.processor(
                text=prompt, return_tensors="pt", **({"images": images} if images else {})
            )
            inputs = self._move_inputs(inputs)
            input_length = inputs["input_ids"].shape[-1]
            with self.torch.inference_mode():
                output = self.model.generate(**inputs, **transformers_generation_options(config))
            return self.processor.decode(output[0][input_length:], skip_special_tokens=True).strip()

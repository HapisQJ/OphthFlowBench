"""HuatuoGPT-Vision-7B native inference using the bundled original model definitions."""

from __future__ import annotations

from pathlib import Path

from ..config import RunConfig, device_and_dtype, transformers_generation_options
from .images import load_images


def tokenizer_image_token(prompt: str, tokenizer, image_token_index: int = -200) -> list[int]:
    chunks = [
        tokenizer(chunk, add_special_tokens=False).input_ids for chunk in prompt.split("<image>")
    ]
    tokens = []
    for index, chunk in enumerate(chunks):
        if index:
            tokens.append(image_token_index)
        tokens.extend(chunk)
    return tokens


class HuatuoBackend:
    def __init__(self, config: RunConfig, max_images: int = 0):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        from .._vendor.huatuo.llava.model.language_model.llava_qwen2 import LlavaQwen2ForCausalLM

        self.config, self.torch = config, torch
        torch.manual_seed(config.seed)
        self.device, self.dtype = device_and_dtype(config)
        # The custom vision tower resolves ./vit/... relative to the checkpoint.
        model_path = (
            config.model if Path(config.model).is_dir() else snapshot_download(config.model)
        )
        self.model, info = LlavaQwen2ForCausalLM.from_pretrained(
            model_path,
            init_vision_encoder_from_ckpt=True,
            output_loading_info=True,
            torch_dtype=self.dtype,
            **config.model_options,
        )
        unexpected = [key for key in info.get("unexpected_keys", []) if "vision_tower" not in key]
        if unexpected:
            raise ValueError(f"Unexpected Huatuo checkpoint keys: {unexpected[:5]}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, **config.processor_options)
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        vision = self.model.get_vision_tower()
        if not vision.is_loaded:
            vision.load_model()
            vision.vision_tower = vision.vision_tower.from_pretrained(model_path)
        self.model = self.model.to(self.device).eval()
        vision.to(device=self.device, dtype=self.dtype)
        self.processor = vision.image_processor
        self.model.config.tokenizer_padding_side = "left"

    def _pixels(self, images):
        from PIL import Image

        pixels = []
        for image in images:
            edge = max(image.size)
            background = tuple(int(value * 255) for value in self.processor.image_mean)
            padded = Image.new("RGB", (edge, edge), background)
            try:
                padded.paste(image, ((edge - image.width) // 2, (edge - image.height) // 2))
                pixels.append(
                    self.processor.preprocess(padded, return_tensors="pt")["pixel_values"][0]
                )
            finally:
                padded.close()
        return self.torch.stack(pixels).to(device=self.device, dtype=self.dtype) if pixels else None

    def generate(self, question: str, image_paths: list[Path]) -> str:
        if len(image_paths) > 6:
            raise ValueError("HuatuoGPT-Vision supports at most six images in this adapter")
        for marker in ("<image>", "<s>", "</s>"):
            question = question.replace(marker, "")
        question = "<image>\n" * len(image_paths) + question
        prompt = f"<|user|>\n{question.strip()}\n<|assistant|>\n"
        tokens = tokenizer_image_token(prompt, self.tokenizer)
        input_ids = self.torch.tensor(tokens, dtype=self.torch.long, device=self.device).unsqueeze(
            0
        )
        generation = transformers_generation_options(
            self.config,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            repetition_penalty=1.0,
        )
        with load_images(image_paths) as images, self.torch.inference_mode():
            outputs = self.model.generate(
                input_ids, images=self._pixels(images), use_cache=True, **generation
            )
        # This custom model's generate() receives inputs_embeds and returns new tokens only.
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

"""Build multimodal requests and generate responses with vLLM."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from ..config import RunConfig, build_engine_options, vllm_sampling_options
from ..models import MED_R1_CHECKPOINTS
from .images import image_data_url, load_images
from .tokenizer import prepare_tokenizer_copy


@dataclass
class PromptData:
    prompt: str
    stop_token_ids: list[int] | None = None


def _stop_token_ids(tokenizer, *tokens: str) -> list[int] | None:
    unknown = getattr(tokenizer, "unk_token_id", None)
    ids = (tokenizer.convert_tokens_to_ids(token) for token in tokens)
    return list(dict.fromkeys(i for i in ids if isinstance(i, int) and i != unknown)) or None


def build_prompt(
    config: RunConfig, question: str, image_paths: list[Path], formatter=None
) -> PromptData:
    family = config.family
    if family == "phi3":
        placeholders = "\n".join(f"<|image_{i}|>" for i in range(1, len(image_paths) + 1))
        return PromptData(f"<|user|>\n{placeholders}\n{question}<|end|>\n<|assistant|>\n")
    if family == "phi4":
        placeholders = "".join(f"<|image_{i}|>" for i in range(1, len(image_paths) + 1))
        return PromptData(f"<|user|>{placeholders}{question}<|end|><|assistant|>")
    if family == "idefics3":
        placeholders = "\n".join(f"Image-{i}: <image>\n" for i in range(1, len(image_paths) + 1))
        return PromptData(
            f"<|begin_of_text|>User:{placeholders}\n{question}<end_of_utterance>\nAssistant:"
        )
    stops = None
    template_options = {}
    if family == "internvl":
        placeholders = "\n".join(f"Image-{i}: <image>\n" for i in range(1, len(image_paths) + 1))
        content = f"{placeholders}\n{question}" if placeholders else question
        messages = [{"role": "user", "content": content}]
        stops = _stop_token_ids(formatter, "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|end|>")
    elif family == "qwen-vl-chat":
        placeholders = "".join(
            f"Picture {i}: <img></img>\n" for i in range(1, len(image_paths) + 1)
        )
        messages = [{"role": "user", "content": f"{placeholders}\n{question}"}]
        template_options["chat_template"] = (
            "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n'}}"
            "{% endfor %}{% if add_generation_prompt %}{{'<|im_start|>assistant\n'}}{% endif %}"
        )
        stops = _stop_token_ids(formatter, "<|endoftext|>", "<|im_start|>", "<|im_end|>")
    else:
        placeholders = [{"type": "image", "image": str(path)} for path in image_paths]
        messages = [
            {"role": "user", "content": [*placeholders, {"type": "text", "text": question}]}
        ]
        if family in {"qwen", "med-r1"}:
            messages.insert(0, {"role": "system", "content": "You are a helpful assistant."})
        elif family == "ovis2.5":
            template_options["enable_thinking"] = False
    prompt = formatter.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **template_options
    )
    if family == "glm":
        prompt += "\n<|begin_of_box|>"
    return PromptData(prompt, stops)


def _qwen_model_path(config: RunConfig) -> str:
    """Prepare the selected Qwen checkpoint, including Med-R1's Hub subfolders."""
    model = config.model
    if model in MED_R1_CHECKPOINTS.values() and not Path(model).is_dir():
        from huggingface_hub import snapshot_download

        repo, folder = model.rsplit("/", 1)
        snapshot = snapshot_download(
            repo_id=repo,
            allow_patterns=f"{folder}/*",
            revision=config.engine_options.get("revision"),
            cache_dir=config.engine_options.get("download_dir"),
        )
        checkpoint = Path(snapshot) / folder
        if not (checkpoint / "config.json").is_file():
            raise FileNotFoundError(f"Med-R1 checkpoint missing from snapshot: {checkpoint}")
        model = str(checkpoint)
    return prepare_tokenizer_copy(model, config.fix_mistral_regex)


class VLLMBackend:
    def __init__(self, config: RunConfig, max_images: int):
        from vllm import LLM, SamplingParams

        self.config, self.SamplingParams = config, SamplingParams
        options = build_engine_options(config, max_images)
        self.vision_lora = None
        if config.family == "phi4" and max_images:
            from huggingface_hub import snapshot_download
            from vllm.lora.request import LoRARequest

            model_path = (
                config.model if Path(config.model).is_dir() else snapshot_download(config.model)
            )
            vision_path = Path(model_path) / "vision-lora"
            if not vision_path.is_dir():
                raise FileNotFoundError(f"Phi-4 vision LoRA is missing: {vision_path}")
            options["model"] = str(model_path)
            self.vision_lora = LoRARequest("vision", 1, str(vision_path))
        elif config.family in {"qwen", "med-r1"}:
            model_path = _qwen_model_path(config)
            options.update(model=model_path, tokenizer=model_path)
        self.llm = LLM(**options)
        self.formatter = None
        if config.family == "ovis2.5":
            self.formatter = self.llm.get_tokenizer()
        elif config.family not in {"phi3", "phi4", "idefics3", "mistral"}:
            from transformers import AutoProcessor, AutoTokenizer

            loader = (
                AutoTokenizer if config.family in {"internvl", "qwen-vl-chat"} else AutoProcessor
            )
            processor_options = {
                "trust_remote_code": options["trust_remote_code"],
                **config.processor_options,
            }
            if config.family in {"qwen", "med-r1"}:
                processor_options.setdefault("fix_mistral_regex", config.fix_mistral_regex)
            self.formatter = loader.from_pretrained(options["model"], **processor_options)

    def generate(self, question: str, image_paths: list[Path]) -> str:
        config = self.config
        if config.task != "vqa" and image_paths:
            raise ValueError("Text tasks cannot send images")
        with (
            load_images(
                image_paths,
                min_side=28 if config.family == "qwen" else 0,
                size=(384, 384) if config.family == "med-r1" else None,
            ) as images,
            ExitStack() as processed,
        ):
            if config.family == "mistral":
                content = [{"type": "text", "text": question}]
                content.extend(
                    {"type": "image_url", "image_url": {"url": image_data_url(im)}} for im in images
                )
                outputs = self.llm.chat(
                    messages=[{"role": "user", "content": content}],
                    sampling_params=self.SamplingParams(**vllm_sampling_options(config)),
                )
            else:
                prompt = build_prompt(config, question, image_paths, self.formatter)
                sampling = vllm_sampling_options(config, stop_token_ids=prompt.stop_token_ids)
                request = {"prompt": prompt.prompt}
                if images:
                    image_inputs = images
                    if config.family == "lingshu":
                        from qwen_vl_utils import process_vision_info

                        messages = [
                            {
                                "role": "user",
                                "content": [
                                    *({"type": "image", "image": image} for image in images),
                                    {"type": "text", "text": question},
                                ],
                            }
                        ]
                        image_inputs, _ = process_vision_info(messages)
                        for image in image_inputs:
                            if all(image is not original for original in images) and hasattr(
                                image, "close"
                            ):
                                processed.callback(image.close)
                    request["multi_modal_data"] = {"image": image_inputs}
                options = {"sampling_params": self.SamplingParams(**sampling)}
                if self.vision_lora is not None:
                    options["lora_request"] = self.vision_lora
                outputs = self.llm.generate(request, **options)
        return outputs[0].outputs[0].text.strip()

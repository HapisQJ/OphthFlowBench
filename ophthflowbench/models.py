"""Model presets for OphthFlowBench."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .backends import BACKENDS
from .config import VLLM_FAMILIES, RunConfig


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    model: str
    backend: str
    family: str
    group: str = "general"


MED_R1_CHECKPOINTS = {
    "med-r1-fundus": "yuxianglai117/Med-R1/VQA_Fundus",
    "med-r1-oct": "yuxianglai117/Med-R1/VQA_OCT",
}

MODELS = (
    *(
        ModelSpec(f"qwen3-vl-{size}b", f"Qwen/Qwen3-VL-{size}B-Instruct", "vllm", "qwen")
        for size in (4, 8, 32)
    ),
    ModelSpec("qwen2-vl-7b", "Qwen/Qwen2-VL-7B-Instruct", "vllm", "qwen"),
    ModelSpec("qwen2.5-vl-3b", "Qwen/Qwen2.5-VL-3B-Instruct", "vllm", "qwen"),
    ModelSpec("qwen3.5-9b", "Qwen/Qwen3.5-9B", "vllm", "qwen"),
    ModelSpec("qwen-vl-chat", "Qwen/Qwen-VL-Chat", "vllm", "qwen-vl-chat"),
    ModelSpec("ovis2.5-9b", "ATH-MaaS/Ovis2.5-9B", "vllm", "ovis2.5"),
    ModelSpec("internvl2-2b", "OpenGVLab/InternVL2-2B", "vllm", "internvl"),
    *(
        ModelSpec(f"internvl3.5-{size}b", f"OpenGVLab/InternVL3_5-{size}B", "vllm", "internvl")
        for size in (2, 4, 8)
    ),
    ModelSpec("llava-1.5-7b", "llava-hf/llava-1.5-7b-hf", "vllm", "llava"),
    ModelSpec("llava-1.6-mistral-7b", "llava-hf/llava-v1.6-mistral-7b-hf", "vllm", "llava"),
    ModelSpec("phi3.5-vision", "microsoft/Phi-3.5-vision-instruct", "vllm", "phi3"),
    ModelSpec("phi4-multimodal", "microsoft/Phi-4-multimodal-instruct", "vllm", "phi4"),
    ModelSpec("idefics3", "HuggingFaceM4/Idefics3-8B-Llama3", "vllm", "idefics3"),
    ModelSpec("mistral-small", "mistralai/Mistral-Small-3.1-24B-Instruct-2503", "vllm", "mistral"),
    ModelSpec("glm4.1v", "zai-org/GLM-4.1V-9B-Thinking", "vllm", "glm"),
    ModelSpec("r4b", "YannQi/R-4B", "vllm", "r4b"),
    ModelSpec("fundusexpert", "MeteorElf/FundusExpert", "vllm", "internvl", "medical"),
    ModelSpec("lingshu", "lingshu-medical-mllm/Lingshu-7B", "vllm", "lingshu", "medical"),
    ModelSpec("chiron", "manglu3935/Chiron-o1-8B", "chiron", "chiron", "medical"),
    ModelSpec(
        "llava-med", "chaoyinshe/llava-med-v1.5-mistral-7b-hf", "llava-med", "llava-med", "medical"
    ),
    ModelSpec(
        "huatuogpt", "FreedomIntelligence/HuatuoGPT-Vision-7B", "huatuo", "huatuo", "medical"
    ),
    *(
        ModelSpec(alias, path, "vllm", "med-r1", "medical")
        for alias, path in MED_R1_CHECKPOINTS.items()
    ),
    ModelSpec("medvlm-r1", "JZPeterPan/MedVLM-R1", "vllm", "qwen", "medical"),
    ModelSpec("glm4.6v", "glm-4.6v", "zhipu", "api", "api"),
)


def resolve_config(config: RunConfig) -> RunConfig:
    name = config.model.lower()
    spec = next((m for m in MODELS if name in (m.alias.lower(), m.model.lower())), None)
    backend = config.backend
    if backend == "auto":
        if spec:
            backend = spec.backend
        elif config.family in VLLM_FAMILIES:
            backend = "vllm"
    if backend not in BACKENDS:
        raise ValueError(
            f"Unknown model/backend: {config.model!r}. Specify --backend and, for vllm, --family."
        )
    family = config.family or (spec.family if spec and backend == spec.backend else None)
    if backend == "vllm" and family not in VLLM_FAMILIES:
        raise ValueError(f"vllm needs --family from {VLLM_FAMILIES}")
    return replace(
        config, model=spec.model if spec else config.model, backend=backend, family=family
    )

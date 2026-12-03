"""Task instructions shared across models; chat wrappers belong to backends."""

from .data import Sample

PROMPT_VERSION = "unified-v1"


def build_question(sample: Sample, task: str) -> str:
    question = sample.question
    if sample.options:
        options = "\n".join(f"{key}. {value}" for key, value in sample.options.items())
        question += f"\nOptions:\n{options}"
    if task == "open":
        return (
            f"{question}\n\nAnswer directly and briefly.\n"
            "Output format: <answer>your answer</answer>.\n"
            "Do not output reasoning, analysis, or <think> tags.\n"
            "Do not repeat the question."
        )
    return (
        f"{question}\n\nPlease answer with the option key only, wrapped as "
        "<answer>X</answer>.\n"
        "DO NOT output reasoning or <think>. Output only <answer>X</answer>."
    )

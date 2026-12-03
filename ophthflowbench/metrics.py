"""Answer parsing and the original mixed-language ROUGE-L F1 definition."""

from __future__ import annotations

import re
from collections.abc import Iterable

METRIC_VERSION = "mixed-token-rouge-l-v1"


def strip_reasoning(text: str) -> str:
    for tag in ("think", "analysis"):
        text = re.sub(rf"<{tag}>.*?</{tag}>", "", text, flags=re.DOTALL | re.IGNORECASE)
    # An unfinished reasoning block is not a final answer.
    text = re.split(r"<(?:think|analysis)>", text, maxsplit=1, flags=re.IGNORECASE)[0]
    return re.sub(r"</(?:think|analysis)>", "", text, flags=re.IGNORECASE).strip()


def _answer_span(text: str) -> str | None:
    for start, end in (("<answer>", "</answer>"), ("<|begin_of_box|>", "<|end_of_box|>")):
        match = re.search(
            re.escape(start) + r"\s*(.*?)\s*(?:" + re.escape(end) + r"|$)",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if match:
            return match.group(1).strip()
    return None


def extract_choice(text: str, option_keys: Iterable[str]) -> str | None:
    valid = {str(key).strip().upper() for key in option_keys}
    text = strip_reasoning(text)
    span = _answer_span(text)
    if span is not None:
        candidate = span.upper()
        return candidate if candidate in valid else None
    plain = text.strip("` \t\n.()[]{}:;，。")
    if plain.upper() in valid:
        return plain.upper()
    # Compatibility fallback for models that ignore the requested answer tags.
    pattern = (
        r"(?<!\w)("
        + "|".join(re.escape(k) for k in sorted(valid, key=len, reverse=True))
        + r")(?!\w)"
    )
    match = re.search(pattern, text) if valid else None
    return match.group(1).upper() if match else None


def clean_open_answer(text: str, original_question: str = "") -> str:
    text = strip_reasoning(text)
    span = _answer_span(text)
    if span is not None:
        text = span
    text = re.sub(r"<\|[^>]+\|>|</?answer>", " ", text, flags=re.IGNORECASE)
    question = original_question.strip()
    if question:
        if re.sub(r"\s+", "", text).lower() == re.sub(r"\s+", "", question).lower():
            return ""
        text = re.sub(
            r"^\s*" + re.escape(question) + r"\s*[:：,，。?？!！]?\s*",
            "",
            text,
            count=1,
            flags=re.IGNORECASE,
        )
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]|[^\s]", text.lower().strip())


def rouge_l_f1(prediction: str, reference: str) -> float:
    pred, ref = tokenize(prediction), tokenize(reference)
    if not pred or not ref:
        return 0.0
    short, long = sorted((pred, ref), key=len)
    previous = [0] * (len(short) + 1)
    for token in long:
        current = [0]
        for index, other in enumerate(short, 1):
            current.append(
                previous[index - 1] + 1
                if token == other
                else max(previous[index], current[index - 1])
            )
        previous = current
    # Algebraically identical to 2 * precision * recall / (precision + recall).
    return 2.0 * previous[-1] / (len(pred) + len(ref))

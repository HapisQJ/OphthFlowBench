"""Load and validate the benchmark before allocating a model or calling an API."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from .config import TASKS


@dataclass(frozen=True)
class Sample:
    index: int
    id: str | int | None
    key: str
    question: str
    answer: str
    options: dict[str, str]
    stage: str
    images: tuple[Path, ...]
    content_hash: str
    validation_error: str | None = None


def digest_json(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def resolve_image_path(path: str, image_root: Path) -> Path:
    normalized = path.replace("\\", "/")
    candidate = Path(normalized)
    if candidate.is_absolute():
        return candidate
    normalized = normalized.removeprefix("./").removeprefix("images/")
    return image_root / normalized


def iter_jsonl(lines: Iterable[str], path: Path) -> Iterator[tuple[int, object]]:
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at {path}:{number}:{exc.colno}: {exc.msg}") from exc
        yield number, row


def read_rows(path: Path) -> list[object]:
    with path.open(encoding="utf-8-sig") as stream:
        first = stream.read(1)
        while first.isspace():
            first = stream.read(1)
        if not first:
            raise ValueError(f"Dataset is empty: {path}")
        stream.seek(0)
        if first == "[":
            rows = json.load(stream)
        else:
            rows = [row for _, row in iter_jsonl(stream, path)]
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Expected a nonempty JSON array or JSONL dataset: {path}")
    return rows


def load_dataset(
    path: Path | str,
    task: str,
    image_root: Path | str | None = None,
    invalid_samples: str = "error",
) -> list[Sample]:
    if task not in TASKS:
        raise ValueError(f"Unknown task: {task}")
    if invalid_samples not in {"error", "record"}:
        raise ValueError("invalid_samples must be error or record")
    path = Path(path)
    root = Path(image_root) if image_root else path.parent / "images"
    samples: list[Sample] = []
    seen: set[str] = set()
    for index, row in enumerate(read_rows(path)):
        label = f"Sample {index}"
        if not isinstance(row, dict):
            raise ValueError(f"{label}: expected an object")
        sid = row.get("id")
        if sid is not None and (isinstance(sid, bool) or not isinstance(sid, (str, int))):
            raise ValueError(f"{label}: id must be a string, integer or null")
        key = (
            f"id:{json.dumps(sid, ensure_ascii=False)}"
            if sid not in (None, "")
            else f"index:{index}"
        )
        if key in seen:
            raise ValueError(f"Duplicate sample id: {sid!r}")
        seen.add(key)
        question = row.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{label}: question must be a nonempty string")
        answer = row.get("answer")
        if isinstance(answer, list) and len(answer) == 1 and task != "open":
            answer = answer[0]
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"{label}: answer must be a nonempty string")
        options = row.get("options") or {}
        if not isinstance(options, dict):
            raise ValueError(f"{label}: options must be a dictionary")
        normalized_options: dict[str, str] = {}
        for option, value in options.items():
            name = str(option).strip().upper()
            if not name or name in normalized_options or not isinstance(value, str):
                raise ValueError(f"{label}: invalid or duplicate option key/value")
            normalized_options[name] = value
        validation_error = None
        if task != "open":
            answer = answer.strip().upper()
            if not normalized_options or answer not in normalized_options:
                validation_error = f"{label}: answer must be a key in nonempty options"
                if invalid_samples == "error":
                    raise ValueError(validation_error)
        images: tuple[Path, ...] = ()
        if task == "vqa":
            raw_images = row.get("images")
            if not isinstance(raw_images, list) or not raw_images:
                raise ValueError(f"{label}: vqa requires a nonempty images list")
            if not all(isinstance(p, str) and p.strip() for p in raw_images):
                raise ValueError(f"{label}: image paths must be nonempty strings")
            images = tuple(resolve_image_path(p, root) for p in raw_images)
            for image in images:
                if not image.is_file():
                    raise FileNotFoundError(f"{label}: image not found: {image}")
        stage = row.get("task")
        if stage is not None and not isinstance(stage, str):
            raise ValueError(f"{label}: task stage must be a string")
        samples.append(
            Sample(
                index,
                sid,
                key,
                question.strip(),
                answer.strip(),
                normalized_options,
                stage or "__unknown__",
                images,
                digest_json(row),
                validation_error,
            )
        )
    return samples

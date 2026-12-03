"""Identify runs and validate prediction files before resuming or rescoring."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .config import RunConfig
from .data import Sample, digest_json, iter_jsonl
from .metrics import METRIC_VERSION
from .prompts import PROMPT_VERSION
from .results import atomic_text, make_record, write_json


def environment_versions() -> dict:
    versions = {"python": sys.version.split()[0]}
    for package in (
        "vllm",
        "torch",
        "transformers",
        "openai",
        "zai-sdk",
        "qwen-vl-utils",
        "Pillow",
    ):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def local_model_identity(model: str) -> list[dict] | None:
    root = Path(model)
    if not root.is_dir():
        return None
    entries = []
    weight_suffixes = {".safetensors", ".bin", ".pt", ".pth", ".gguf"}
    metadata_suffixes = {".json", ".jinja", ".model", ".txt", ".tiktoken", ".py"}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in weight_suffixes | metadata_suffixes:
            continue
        stat = path.stat()
        entry = {
            "path": str(path.relative_to(root)),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "resolved_path": str(path.resolve()),
        }
        if path.suffix not in weight_suffixes:
            entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        entries.append(entry)
    return entries


def run_identity(config: RunConfig, samples: list[Sample]) -> dict:
    package = Path(__file__).parent
    source_hash = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        source_hash.update(str(path.relative_to(package)).encode())
        source_hash.update(path.read_bytes())
    image_stats = []
    for path in sorted({p for sample in samples for p in sample.images}):
        stat = path.stat()
        image_stats.append([str(path), stat.st_size, stat.st_mtime_ns])
    return {
        "format_version": 1,
        "config": config.to_dict(),
        "dataset_sha256": hashlib.sha256(Path(config.data).read_bytes()).hexdigest(),
        "images_metadata_sha256": digest_json(image_stats),
        "local_model": local_model_identity(config.model),
        "code_sha256": source_hash.hexdigest(),
        "prompt_version": PROMPT_VERSION,
        "metric_version": METRIC_VERSION,
    }


def legacy_sample_key(row: dict, samples: list[Sample]) -> str:
    """Resolve legacy explicit identities; prediction order is not reliable."""
    candidates = []
    sid = row.get("id")
    if sid not in (None, ""):
        candidates.append(f"id:{json.dumps(sid, ensure_ascii=False)}")
    index = row.get("sample_index")
    old_key = row.get("_sample_key")
    if isinstance(old_key, str) and old_key.startswith("__index__:"):
        key_index = int(old_key.removeprefix("__index__:"))
        if index is not None and index != key_index:
            raise ValueError("Legacy sample identifiers disagree")
        index = key_index
    elif isinstance(old_key, str) and old_key.startswith("id:"):
        matches = [
            sample.key
            for sample in samples
            if sample.id is not None and str(sample.id) == old_key[3:]
        ]
        if len(matches) != 1:
            raise ValueError(f"Cannot identify legacy sample key: {old_key}")
        candidates.extend(matches)
    if index is not None:
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError("Legacy sample_index must be a zero-based integer")
        matches = [sample.key for sample in samples if sample.index == index]
        if not matches:
            raise ValueError(f"Cannot identify legacy sample_index: {index}")
        candidates.extend(matches)
    if not candidates:
        raise ValueError(
            "Cannot identify legacy prediction: provide id, _sample_key or zero-based sample_index"
        )
    if len(set(candidates)) != 1:
        raise ValueError("Legacy sample identifiers disagree")
    return candidates[0]


@contextmanager
def output_lock(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is writing to {directory}") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def read_predictions(
    path: Path, samples: list[Sample], task: str, *, legacy: bool = False
) -> dict[str, dict]:
    if not path.exists():
        return {}
    by_key = {sample.key: sample for sample in samples}
    records = {}
    with path.open(encoding="utf-8") as stream:
        for number, row in iter_jsonl(stream, path):
            if not isinstance(row, dict):
                raise ValueError(f"Prediction {number}: expected an object")
            key = row.get("sample_key")
            if key is None and legacy:
                key = legacy_sample_key(row, samples)
            if key not in by_key:
                raise ValueError(f"Prediction {number}: unknown sample key {key!r}")
            if key in records:
                raise ValueError(f"Duplicate prediction for {key}")
            sample = by_key[key]
            if "task" in row and (row["task"] or "__unknown__") != sample.stage:
                raise ValueError(f"Prediction {number}: stage does not match dataset")
            if not legacy or "sample_hash" in row:
                if (
                    row.get("sample_hash") != sample.content_hash
                    or row.get("evaluation_task") != task
                ):
                    raise ValueError(
                        f"Prediction {number}: sample content/task does not match dataset"
                    )
            if "gold" in row and str(row["gold"]).strip() != sample.answer:
                raise ValueError(f"Prediction {number}: gold does not match dataset")
            text = row.get("raw_output")
            if text is None and legacy:
                text = row.get("prediction") or ""
            if not isinstance(text, str):
                raise ValueError(f"Prediction {number}: raw_output must be a string")
            records[key] = make_record(
                sample, task, text, sample.validation_error or row.get("error")
            )
    return records


def _ensure_final_newline(path: Path) -> None:
    """Keep a valid final JSON object separate from the next appended record."""
    if not path.exists() or not path.stat().st_size:
        return
    with path.open("rb+") as stream:
        stream.seek(-1, os.SEEK_END)
        if stream.read(1) != b"\n":
            stream.seek(0, os.SEEK_END)
            stream.write(b"\n")
            stream.flush()
            os.fsync(stream.fileno())


def start_run(
    directory: Path,
    config: RunConfig,
    samples: list[Sample],
    *,
    resume: bool,
    overwrite: bool,
    retry_errors: bool,
) -> tuple[dict, dict[str, dict]]:
    """Initialize a locked run directory and return its metadata and completed records."""
    metadata_path = directory / "run.json"
    predictions = directory / "predictions.jsonl"
    outputs = (metadata_path, predictions, directory / "metrics.json", directory / "summary.csv")
    if not resume and not overwrite and any(path.exists() for path in outputs):
        raise FileExistsError(f"Results already exist in {directory}; use --resume or --overwrite")

    identity = run_identity(config, samples)
    fingerprint = digest_json(identity)
    environment = environment_versions()
    if resume:
        if not metadata_path.exists():
            raise ValueError("Cannot resume without run.json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("fingerprint") != fingerprint:
            raise ValueError(
                "Checkpoint does not match configuration, data, images or evaluation code; "
                "use a new output directory"
            )
        records = read_predictions(predictions, samples, config.task)
        if retry_errors:
            records = {
                key: row
                for key, row in records.items()
                if not row.get("error") or row.get("validation_error")
            }
            atomic_text(
                predictions,
                "".join(
                    json.dumps(records[s.key], ensure_ascii=False) + "\n"
                    for s in samples
                    if s.key in records
                ),
            )
        else:
            _ensure_final_newline(predictions)
    else:
        metadata = {
            **identity,
            "fingerprint": fingerprint,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "environment": environment,
        }
        records = {}
        atomic_text(predictions, "")

    metadata.update(status="running", resumed_environment=environment)
    write_json(metadata_path, metadata)
    return metadata, records

"""Run inference and score predictions against an OphthFlowBench dataset."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from .backends import Backend, create_backend
from .checkpoint import (
    environment_versions,
    legacy_sample_key,
    local_model_identity,
    output_lock,
    read_predictions,
    run_identity,
    start_run,
)
from .config import RunConfig, resolve_api_config
from .data import Sample, load_dataset
from .metrics import METRIC_VERSION
from .models import resolve_config
from .prompts import build_question
from .results import aggregate, make_record, summarize_runs, write_json, write_reports

__all__ = [
    "Backend",
    "environment_versions",
    "legacy_sample_key",
    "local_model_identity",
    "output_lock",
    "prepare",
    "read_predictions",
    "run",
    "run_identity",
    "score_predictions",
    "summarize_runs",
]


def prepare(config: RunConfig) -> tuple[RunConfig, list[Sample]]:
    config = resolve_api_config(resolve_config(config))
    data = Path(config.data).expanduser().resolve()
    image_root = (
        Path(config.image_root).expanduser().resolve()
        if config.image_root
        else data.parent / "images"
    )
    model_path = Path(config.model).expanduser()
    config = replace(
        config,
        data=str(data),
        image_root=str(image_root) if config.task == "vqa" else None,
        model=str(model_path.resolve()) if model_path.is_dir() else config.model,
    )
    samples = load_dataset(data, config.task, image_root, config.invalid_samples)
    stop = config.start_index + config.max_samples if config.max_samples is not None else None
    samples = samples[config.start_index : stop]
    if not samples:
        raise ValueError("No samples selected; check start_index and max_samples")
    return config, samples


def _predict(config: RunConfig, sample: Sample, backend: Backend | None) -> dict:
    if sample.validation_error:
        return make_record(sample, config.task, "", sample.validation_error)

    assert backend is not None  # All pending samples were checked before loading the backend.
    try:
        output = backend.generate(build_question(sample, config.task), list(sample.images))
        if not isinstance(output, str):
            raise TypeError("Backend.generate must return a string")
    except Exception as exc:
        if not config.continue_on_error:
            raise
        return make_record(sample, config.task, "", f"{type(exc).__name__}: {exc}")
    return make_record(sample, config.task, output)


def _run_pending(
    config: RunConfig,
    samples: list[Sample],
    records: dict[str, dict],
    predictions: Path,
    backend_factory: Callable[[RunConfig, int], Backend],
) -> None:
    pending = [sample for sample in samples if sample.key not in records]
    if not pending:
        return

    backend = None
    if any(not sample.validation_error for sample in pending):
        backend = backend_factory(config, max(len(sample.images) for sample in samples))

    with predictions.open("a", encoding="utf-8") as stream:
        for sample in pending:
            record = _predict(config, sample, backend)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            records[sample.key] = record
            status = f" ERROR: {record['error']}" if record["error"] else ""
            print(f"[{len(records)}/{len(samples)}] {sample.key}{status}", flush=True)


def run(
    config: RunConfig,
    output_dir: Path | str,
    *,
    resume: bool = False,
    overwrite: bool = False,
    retry_errors: bool = False,
    backend_factory: Callable[[RunConfig, int], Backend] | None = None,
) -> dict:
    if resume and overwrite:
        raise ValueError("resume and overwrite are mutually exclusive")
    if retry_errors and not resume:
        raise ValueError("retry_errors requires resume")
    config, samples = prepare(config)
    directory = Path(output_dir)
    with output_lock(directory):
        metadata, records = start_run(
            directory,
            config,
            samples,
            resume=resume,
            overwrite=overwrite,
            retry_errors=retry_errors,
        )
        try:
            _run_pending(
                config,
                samples,
                records,
                directory / "predictions.jsonl",
                create_backend if backend_factory is None else backend_factory,
            )
            metadata["status"] = "completed"
        finally:
            if metadata["status"] == "running":
                metadata["status"] = "interrupted"
            metadata["updated_at"] = datetime.now(timezone.utc).isoformat()
            metrics = aggregate(list(records.values()), config.task, config.model, len(samples))
            metrics.update(run_fingerprint=metadata["fingerprint"], metric_version=METRIC_VERSION)
            write_reports(directory, metrics)
            write_json(directory / "run.json", metadata)
    return metrics


def score_predictions(config: RunConfig, predictions: Path | str, output_dir: Path | str) -> dict:
    config, samples = prepare(config)
    path = Path(predictions)
    if not path.is_file():
        raise FileNotFoundError(path)
    records = read_predictions(path, samples, config.task, legacy=True)
    metrics = aggregate(list(records.values()), config.task, config.model, len(samples))
    metrics.update(metric_version=METRIC_VERSION, rescored_from=str(path.resolve()))
    directory = Path(output_dir)
    with output_lock(directory):
        if (directory / "metrics.json").exists() or (directory / "run.json").exists():
            raise FileExistsError("Choose an unused output directory for offline scoring")
        write_reports(directory, metrics)
    return metrics

"""Prediction records, aggregate reports and atomic output helpers."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path

from .config import STAGES
from .data import Sample
from .metrics import clean_open_answer, extract_choice, rouge_l_f1


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path: Path, data: object) -> None:
    atomic_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def make_record(sample: Sample, task: str, raw_output: str, error: str | None = None) -> dict:
    record = {
        "sample_key": sample.key,
        "sample_hash": sample.content_hash,
        "sample_index": sample.index,
        "id": sample.id,
        "task": sample.stage,
        "evaluation_task": task,
        "gold": sample.answer,
        "raw_output": raw_output,
        "error": error,
        "validation_error": sample.validation_error,
    }
    if task == "open":
        prediction = "" if error else clean_open_answer(raw_output, sample.question)
        record.update(
            prediction=prediction, rouge_l=0.0 if error else rouge_l_f1(prediction, sample.answer)
        )
    else:
        prediction = None if error else extract_choice(raw_output, sample.options)
        record.update(
            prediction=prediction, correct=bool(not error and prediction == sample.answer)
        )
    return record


def aggregate(records: list[dict], task: str, model: str, expected_total: int) -> dict:
    metric = "rouge_l" if task == "open" else "accuracy"

    def summarize(rows: list[dict]) -> dict:
        total = len(rows)
        score = sum(r["rouge_l"] if task == "open" else int(r["correct"]) for r in rows)
        summary = {
            "total": total,
            "errors": sum(bool(r.get("error")) for r in rows),
            "invalid_samples": sum(bool(r.get("validation_error")) for r in rows),
            metric: score / total if total else None,
        }
        if task != "open":
            summary.update(correct=int(score), unparsed=sum(r["prediction"] is None for r in rows))
        return summary

    stages = [*STAGES, *sorted({r["task"] for r in records} - set(STAGES))]
    return {
        "model": model,
        "evaluation_task": task,
        "metric": metric,
        "expected_total": expected_total,
        "complete": len(records) == expected_total,
        "overall": summarize(records),
        "per_task": {
            stage: summarize([r for r in records if r["task"] == stage]) for stage in stages
        },
    }


def write_reports(directory: Path, metrics: dict) -> None:
    write_json(directory / "metrics.json", metrics)
    # A compact table for spreadsheets, with absent stages explicitly left empty.
    rows = [{"task": "overall", **metrics["overall"]}]
    rows.extend({"task": task, **values} for task, values in metrics["per_task"].items())
    write_csv(directory / "summary.csv", rows)


def write_csv(path: Path, rows: list[dict]) -> None:
    from io import StringIO

    if not rows:
        raise ValueError("No rows to write")
    stream = StringIO(newline="")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, stream.getvalue())


def summarize_runs(paths: list[Path]) -> list[dict]:
    groups: dict[str, dict] = {}
    for path in paths:
        metrics = json.loads(path.read_text(encoding="utf-8"))
        model, task = metrics["model"], metrics["evaluation_task"]
        if task in groups.setdefault(model, {}):
            raise ValueError(f"Multiple runs for {model}/{task}; select one run per task")
        groups[model][task] = metrics
    rows = []
    for model, tasks in groups.items():
        row: dict = {"model": model}
        scores = []
        all_complete = True
        for task, stages in (("vqa", STAGES), ("closed", STAGES[1:]), ("open", STAGES[1:])):
            report = tasks.get(task, {})
            all_complete = all_complete and report.get("complete", False)
            for stage in stages:
                values = report.get("per_task", {}).get(stage, {})
                score = values.get("rouge_l" if task == "open" else "accuracy")
                row[f"{task}_{stage}"] = score
                if values.get("total", 0) and score is not None:
                    scores.append(score)
        row["available_stage_count"] = len(scores)
        row["available_stage_mean"] = sum(scores) / len(scores) if scores else None
        row["paper_macro_10"] = sum(scores) / 10 if len(scores) == 10 and all_complete else None
        rows.append(row)
    return rows

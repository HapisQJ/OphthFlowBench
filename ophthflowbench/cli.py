"""Command-line interface for running, scoring and summarizing evaluations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import TASKS, VLLM_FAMILIES, load_config
from .models import BACKENDS, MODELS
from .prompts import build_question
from .results import summarize_runs, write_csv
from .runner import prepare, run, score_predictions


def add_config_arguments(parser: argparse.ArgumentParser) -> None:
    inputs = parser.add_argument_group("Benchmark inputs")
    inputs.add_argument("--config", type=Path, help="Optional JSON file for this run")
    inputs.add_argument("--task", choices=TASKS)
    inputs.add_argument("--model", help="Model alias, Hugging Face ID, local directory or API model")
    inputs.add_argument("--data")
    inputs.add_argument("--image-root")
    inputs.add_argument("--start-index", type=int)
    inputs.add_argument("--max-samples", type=int)
    inputs.add_argument("--invalid-samples", choices=("error", "record"), help="How to handle invalid choices")

    inference = parser.add_argument_group("Inference")
    inference.add_argument("--backend", choices=("auto", *BACKENDS))
    inference.add_argument("--max-tokens", type=int)
    inference.add_argument("--temperature", type=float)
    inference.add_argument("--seed", type=int)
    inference.add_argument("--continue-on-error", action=argparse.BooleanOptionalAction)

    local = parser.add_argument_group("Local models")
    local.add_argument("--family", choices=VLLM_FAMILIES)
    local.add_argument("--device")
    local.add_argument("--dtype")
    local.add_argument("--gpu-memory-utilization", type=float)
    for name in ("tensor-parallel-size", "max-model-len", "max-num-seqs"):
        local.add_argument(f"--{name}", type=int)
    for name in ("trust-remote-code", "enforce-eager", "fix-mistral-regex"):
        local.add_argument(f"--{name}", action=argparse.BooleanOptionalAction)

    api = parser.add_argument_group("API services")
    api.add_argument("--api-base")
    api.add_argument("--api-key-env")
    api.add_argument("--timeout", type=float)
    api.add_argument("--retries", type=int)
    api.add_argument("--retry-backoff", type=float)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OphthFlowBench evaluation")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("run", help="Run a model or validate inputs with --dry-run")
    add_config_arguments(evaluate)
    evaluate.add_argument("--output-dir", type=Path, help="Directory for one model/task run")
    evaluate.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print a prompt without loading a model",
    )
    mode = evaluate.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--overwrite", action="store_true")
    evaluate.add_argument("--retry-errors", action="store_true")
    score = commands.add_parser("score", help="Score saved predictions without model loading")
    add_config_arguments(score)
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--output-dir", type=Path, required=True)
    commands.add_parser("list-models", help="Show registered models and their inference backends")
    summary = commands.add_parser("summarize", help="Build a paper-style table from metrics.json files")
    summary.add_argument("metrics", nargs="+", type=Path)
    summary.add_argument("--output", type=Path, required=True)
    return parser


def _run_command(args: argparse.Namespace) -> dict:
    config = load_config(args)
    if args.dry_run:
        config, samples = prepare(config)
        return {
            "config": config.to_dict(),
            "samples": len(samples),
            "invalid_samples": sum(bool(s.validation_error) for s in samples),
            "max_images": max(len(s.images) for s in samples),
            "first_prompt": build_question(samples[0], config.task),
        }
    if not args.output_dir:
        raise ValueError("--output-dir is required unless using --dry-run")
    metrics = run(
        config,
        args.output_dir,
        resume=args.resume,
        overwrite=args.overwrite,
        retry_errors=args.retry_errors,
    )
    return metrics["overall"]


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "list-models":
            for spec in MODELS:
                print(f"{spec.alias:24} {spec.backend:10} {spec.family:14} {spec.model}")
        elif args.command == "summarize":
            rows = summarize_runs(args.metrics)
            if args.output.exists():
                raise FileExistsError(f"Output already exists: {args.output}")
            write_csv(args.output, rows)
            print(f"Wrote {len(rows)} model(s) to {args.output}")
        elif args.command == "run":
            print(json.dumps(_run_command(args), ensure_ascii=False, indent=2))
        elif args.command == "score":
            metrics = score_predictions(load_config(args), args.predictions, args.output_dir)
            print(json.dumps(metrics["overall"], ensure_ascii=False, indent=2))
    except (ValueError, TypeError, OSError, RuntimeError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0

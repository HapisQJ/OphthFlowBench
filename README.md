# OphthFlowBench
> Official repository for the MICCAI 2026 paper OphthFlowBench: A Unified Ophthalmology Multimodal Benchmark with Workflow-Aligned
> Evaluation.

model: [Hugging Face](https://huggingface.co/amorzzzz/Oph-RL).

dataset: coming soon.

## Installation

On Linux with Python 3.10 or later, run these commands from the repository root to install the vLLM backend used in the GPU example below.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[vllm]'
```

For another backend, replace `.[vllm]` in the install command with `.[transformers]` for Chiron, LLaVA-Med, or HuatuoGPT, `.[api]` for an OpenAI-compatible service, or `.[zhipu]` for Zhipu. For data validation and offline scoring, use `python -m pip install -e .`.

## Quick Start

For a single run, set parameters on the command line or pass a JSON file with `--config`. To change shared defaults such as `max_tokens` and `temperature`, edit `RunConfig` in [ophthflowbench/config.py](ophthflowbench/config.py).

Run MedVLM-R1 on a text multiple-choice question. Leave `DATA_PATH` empty to use the bundled example, or set it to your evaluation file.

```bash
DATA_PATH=""
ophthflowbench run \
  --model medvlm-r1 \
  --task closed \
  --data "${DATA_PATH:-examples/closed.json}" \
  --output-dir results/quick-start
```

| Parameter | Meaning |
| --- | --- |
| `--task` | `closed` for text multiple-choice questions, `open` for open-ended text questions, or `vqa` for image-based multiple-choice questions. |
| `--data` | Path to the JSON or JSONL file containing the evaluation questions. |
| `--output-dir` | Directory where the run writes predictions (`predictions.jsonl`) and scores (`metrics.json`). Use a fresh directory for each run. |
| `--model` | Model to evaluate. Use a registered alias from `ophthflowbench list-models` or the model name provided by your API service. |
| `--image-root` | Directory containing VQA images. Defaults to `images/` beside the data file. |
| `--backend` | Defaults to `auto` for registered models. Use `openai` for an OpenAI-compatible API or `zhipu` for the Zhipu API. |
| `--api-base` | Base URL of your API service. Set this when using a custom endpoint. |
| `--api-key-env` | Name of the environment variable holding the API key. Defaults to `OPENAI_API_KEY` for OpenAI-compatible services and `ZHIPU_API_KEY` for Zhipu. |

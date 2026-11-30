#!/usr/bin/env bash
# Runs the in context baseline, then the three seed sleep comparison, for one model with live logs.
# Usage: bash scripts/colab_run.sh Qwen/Qwen3.5-4B
# torch comes from the cu134 index in pyproject.toml, so check that nvidia-smi reports CUDA 13.4 or newer first.
set -euo pipefail
MODEL="${1:?usage: bash scripts/colab_run.sh <hf_model_id>}"
export PYTHONUNBUFFERED=1
nvidia-smi
uv run python -u scripts/run_in_context_baseline.py --model "$MODEL"
uv run python -u scripts/run_adversarial_multiseed.py --model "$MODEL"

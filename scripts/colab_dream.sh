#!/usr/bin/env bash
# Runs dreaming sleep at seeds 0, 1 and 42 for one model with live logs: bash scripts/colab_dream.sh Qwen/Qwen3.5-4B
set -euo pipefail
PYTHONUNBUFFERED=1 uv run python -u scripts/run_dreaming_showdown.py --model "${1:?usage: bash scripts/colab_dream.sh <hf_model_id>}" --seeds 0 1 42

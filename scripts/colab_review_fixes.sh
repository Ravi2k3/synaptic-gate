#!/usr/bin/env bash
# Reruns the in context baseline with split generation and scoring VRAM, then the hard salience probe, for all three models.
# Rerunning Qwen3.5-0.8B overwrites results/in_context_baseline.json, which also gains the prefill timing it lacked.
set -euo pipefail
export PYTHONUNBUFFERED=1
for MODEL in Qwen/Qwen3.5-0.8B microsoft/Phi-4-mini-instruct Qwen/Qwen3.5-4B; do
  uv run python -u scripts/run_in_context_baseline.py --model "$MODEL"
  uv run python -u scripts/run_hard_salience_probe.py --model "$MODEL"
done

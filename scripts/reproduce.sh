#!/usr/bin/env bash
# Full pipeline. Each step is resumable (cached scores are skipped), so it can be re-run after a timeout.
# Rough cost on one T4 for the 2B model: clean pass ~10 min per prompt; the full corruption grid is
# hours - split it across Kaggle sessions with --views (see notebooks/03_robustness.ipynb).
set -euo pipefail
cd "$(dirname "$0")/.."
M=${MODEL:-qwen3vl-2b}

python -m pytest -q tests
python scripts/download_data.py --coco-ann
python scripts/build_splits.py
python scripts/download_data.py --train-images

# validation (tunes tau and VCD alpha)
python scripts/score.py --model "$M" --split val --prompts plain conservative two_stage
# E1 / E2 / E4 test scores (views from configs/experiments.yaml)
python scripts/score.py --model "$M" --split test --prompts plain conservative two_stage --views config
python scripts/score.py --model qwen3vl-4b --split test --prompts plain --views clean --no-vcd

# LoRA, three seeds (E2/E3), then score them
for S in 0 1 2; do
  python scripts/train_lora.py --model "$M" --target llm --seed "$S"
  TAG="$M-lora-llm-s$S"
  python scripts/score.py --model "$M" --adapter "checkpoints/lora/$TAG" --run-tag "$TAG" \
      --split test --prompts plain --views config --no-vcd
done

python scripts/analyze.py --exp e1 e2 e3 e4 --run-tags "$M" qwen3vl-4b
python scripts/error_analysis.py --method baseline --view clean

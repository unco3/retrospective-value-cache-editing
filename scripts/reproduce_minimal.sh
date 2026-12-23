#!/usr/bin/env bash
set -euo pipefail

# Minimal fast reproduction (~90s on RTX 5090):
# Natural-prose 64-world benchmark with fixed 2 KV heads (L16 H0 + L17 H3)
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
python3 -m phase2.run_phase5a_natural_prose \
  --out ./out_minimal_prose64 \
  --n-worlds 64 \
  --block-worlds 32 \
  --seed 202620

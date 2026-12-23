#!/usr/bin/env bash
set -euo pipefail

# Full confirmatory reproduction suite (exact paper seeds)
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

# 1. Single-head sufficiency, knockout, intra-head double dissociation (200 worlds, seed=202615)
python3 -m phase2.run_phase4e_head_dissection \
  --out ./out/phase4e_head_dissection --n-worlds 200 --block-worlds 40 --seed 202615

# 2. Supplement on identical 200 worlds (M_on, Plain_Replay, 4 KiB last2, 14-head drag)
python3 -m phase2.run_phase4e_supplement \
  --phase4e-dir ./out/phase4e_head_dissection \
  --out ./out/phase4e_head_dissection --n-worlds 200 --block-worlds 40 --seed 202615

# 3. Natural Prose 200-world independent confirmation (4 genres x 50 worlds, seed=202640)
python3 -m phase2.run_phase5a_natural_prose \
  --out ./out/phase5a_confirm200 --n-worlds 200 --block-worlds 40 --seed 202640

# 4. Iterative 3-step revision & wrong-entity contamination (64 worlds, seed=202625)
python3 -m phase2.run_phase5b_iterative \
  --out ./out/phase5b_iterative --n-worlds 64 --block-worlds 32 --seed 202625 --beta 2.0

# 5. Closed-loop mixed revision & neutral same-length distance control (seed=202630 / 202620)
python3 -m phase2.run_phase5c_closedloop \
  --out ./out/phase5c_closedloop --n-worlds 64 --block-worlds 32 --seed 202630

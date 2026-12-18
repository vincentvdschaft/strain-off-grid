#!/bin/bash
set -euo pipefail

evaluate_strain out/sweep/ring_00/* --direction 0 --no-show --out out/ring
evaluate_strain out/sweep/ring_00/* --direction 1 --no-show --out out/ring
plot_ring_strain_curves --source-dir out/ring

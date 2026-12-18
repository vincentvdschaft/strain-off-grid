#!/bin/bash
set -euo pipefail

evaluate_strain out/sweep/ischemic_00/* --direction 0 --no-show --out out/ischemic
evaluate_strain out/sweep/ischemic_00/* --direction 1 --no-show --out out/ischemic
plot_ischemic_maps --source-dir out/ischemic

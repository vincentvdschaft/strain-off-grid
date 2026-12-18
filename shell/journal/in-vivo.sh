#!/bin/bash
# Solve and evaluate the in-vivo bursts of Open-H-RF.
# Usage: in-vivo.sh gastrocnemius|cardiac [window_step]
set -euo pipefail
DATASET=$1
WINDOW_STEP=${2:-1}
OUT_DIR=out/journal/open_h_rf
set -a; . ./.env; set +a
download_open_h_rf "$DATASET"

if [ "$DATASET" = gastrocnemius ]; then
    WINDOWS=$(seq 0 "$WINDOW_STEP" 19) TRANSMITS=0-4-2
else
    WINDOWS=1 TRANSMITS="37 40 43"
fi

for source in source/open_h_rf/"$DATASET"/*.hdf5; do
    solutions="$OUT_DIR/$DATASET/$(basename "$source" .hdf5)"
    mkdir -p "$solutions"
    for window in $WINDOWS; do
        solution="$solutions/window-$(printf %03d "$window").hdf5"
        [ -f "$solution" ] || solve "$source" --config "config/open_h_rf_$DATASET.toml" \
            --transmits "$TRANSMITS" --first-frame "$window" --solution-path "$solution"
    done
done
evaluate_open_h_rf "$DATASET" --solutions "$OUT_DIR"

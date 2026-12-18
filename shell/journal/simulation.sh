#!/bin/bash
# Simulate both phantoms with field_jax, solve every frame and evaluate.
# Conference results in out/ring, out/ischemic and out/sweep are left alone.
set -euo pipefail
SOURCE_DIR=source/journal
OUT_DIR=out/journal
mkdir -p "$SOURCE_DIR"
[ -f out/miccai_cardiac_phantom.hdf5 ] || make_cardiac_phantom

run_phantom() {
    local name=$1 phantom=$2
    local source="$SOURCE_DIR/$name.hdf5" solutions="$OUT_DIR/sweep/$name"
    mkdir -p "$solutions"
    [ -f "$source" ] || simulate_phantom --phantom "$phantom" --n-tx 3 --n-frames 20 --out "$source"
    for frame in {0..19}; do
        local solution="$solutions/frame-$(printf %03d "$frame").hdf5"
        [ -f "$solution" ] || solve "$source" --config config/cardiac.toml --transmits 0-2 \
            --first-frame "$frame" --solution-path "$solution"
    done
    for direction in 0 1; do
        evaluate_strain "$solutions"/*.hdf5 --direction "$direction" --no-show --out "$OUT_DIR/$name"
    done
}

run_phantom ring ring
plot_ring_strain_curves --source-dir "$OUT_DIR/ring" --das-path "$OUT_DIR/sweep/ring/frame-000.hdf5"
run_phantom ischemic polygon
plot_ischemic_maps --source-dir "$OUT_DIR/ischemic" --das-path "$OUT_DIR/sweep/ischemic/frame-000.hdf5"
python -m strain_off_grid.cli.make_table "$OUT_DIR"/{ring,ischemic}/table_results.json --out "$OUT_DIR/table_results.tex"

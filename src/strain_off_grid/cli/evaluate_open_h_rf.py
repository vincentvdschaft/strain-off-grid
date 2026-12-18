"""Validate the solver on the in-vivo recordings of Open-H-RF."""

import argparse
import json
from pathlib import Path

from rich.progress import track

from strain_off_grid import console
from strain_off_grid.open_h_rf.agreement import agreement
from strain_off_grid.open_h_rf.evaluate import (
    evaluate_heart_burst,
    evaluate_muscle_burst,
)

EVALUATIONS = {
    "gastrocnemius": evaluate_muscle_burst,
    "cardiac": evaluate_heart_burst,
}
COMPARISONS = {
    "gastrocnemius": {
        "solver axial vs thickness": ("solver_axial", "thickness_reference"),
        "block matching axial vs thickness": ("baseline_axial", "thickness_reference"),
        "phase axial vs thickness": ("phase_axial", "thickness_reference"),
        "solver axial vs phase": ("solver_axial", "phase_axial"),
        "block matching axial vs phase": ("baseline_axial", "phase_axial"),
        "solver vs fascicle": ("solver_fascicle", "fascicle_reference"),
        "block matching vs fascicle": ("baseline_fascicle", "fascicle_reference"),
    },
    "cardiac": {
        "solver strain rate": ("solver_axial", "solver_axial_reference"),
        "block matching strain rate": ("baseline_axial", "baseline_axial_reference"),
        "solver velocity": ("solver_velocity", "solver_velocity_reference"),
        "block matching velocity": ("baseline_velocity", "baseline_velocity_reference"),
    },
}


def main() -> None:
    args = _parse_arguments()
    solution_dir = Path(args.solutions) / args.dataset
    rows = [
        _evaluate(args.dataset, path, Path(args.source))
        for path in track(sorted(solution_dir.glob("*/window-*.hdf5")))
    ]
    results = {"rows": rows, "agreement": _summarize(args.dataset, rows)}
    out_path = solution_dir / "validation.json"
    out_path.write_text(json.dumps(results, indent=2))
    console.log(results["agreement"])
    console.log(f"Saved {out_path}")


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=sorted(EVALUATIONS))
    parser.add_argument("--solutions", default="out/journal/open_h_rf")
    parser.add_argument("--source", default="source/open_h_rf")
    return parser.parse_args()


def _evaluate(dataset: str, solution_path: Path, source_dir: Path) -> dict:
    recording = solution_path.parent.name
    source_path = source_dir / dataset / f"{recording}.hdf5"
    row = EVALUATIONS[dataset](solution_path, source_path)
    return {"recording": recording, **{key: float(row[key]) for key in row}}


def _summarize(dataset: str, rows: list[dict]) -> dict[str, dict[str, float]]:
    return {
        name: agreement([row[a] for row in rows], [row[b] for row in rows])
        for name, (a, b) in COMPARISONS[dataset].items()
    }


if __name__ == "__main__":
    main()

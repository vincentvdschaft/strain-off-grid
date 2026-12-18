"""Download the parts of the Open-H-RF recordings that the validation needs."""

import argparse
import os
from pathlib import Path

from strain_off_grid import console
from strain_off_grid.open_h_rf import (
    CARDIAC_SUBJECTS,
    GASTROCNEMIUS_SUBJECTS,
    download_cardiac_window,
    download_gastrocnemius_windows,
)

GASTROCNEMIUS_TRIALS = ("hr1", "w1")
CARDIAC_FRAMES = (25, 50, 75)


def main() -> None:
    args = _parse_arguments()
    if "HF_TOKEN" not in os.environ:
        raise SystemExit("Set HF_TOKEN first: set -a; . ./.env; set +a")
    out_dir = Path(args.out) / args.dataset
    if args.dataset == "gastrocnemius":
        _download_gastrocnemius(args.subjects, out_dir, args.n_windows)
        return
    _download_cardiac(args.subjects, out_dir)


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["gastrocnemius", "cardiac"])
    parser.add_argument("--subjects", nargs="+", help="Default: all subjects")
    parser.add_argument("--n-windows", type=int, default=20)
    parser.add_argument("--out", default="source/open_h_rf")
    return parser.parse_args()


def _download_gastrocnemius(
    subjects: list[str] | None, out_dir: Path, n_windows: int
) -> None:
    for subject in subjects or GASTROCNEMIUS_SUBJECTS:
        for trial in GASTROCNEMIUS_TRIALS:
            recording = f"{subject}_{trial}"
            path = out_dir / f"{recording}.hdf5"
            if _is_missing(path):
                download_gastrocnemius_windows(recording, path, n_windows)


def _download_cardiac(subjects: list[str] | None, out_dir: Path) -> None:
    for subject in subjects or CARDIAC_SUBJECTS:
        for frame in CARDIAC_FRAMES:
            path = out_dir / f"{subject}_frame-{frame:03d}.hdf5"
            if _is_missing(path):
                download_cardiac_window(subject, path, frame)


def _is_missing(path: Path) -> bool:
    console.log(f"{'Skipping existing' if path.exists() else 'Downloading'} {path}")
    return not path.exists()


if __name__ == "__main__":
    main()

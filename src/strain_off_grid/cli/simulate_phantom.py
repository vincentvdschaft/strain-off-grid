"""Simulate channel data of a moving phantom with field_jax (Field II in JAX)."""

import argparse
from pathlib import Path

import numpy as np
import zea

from strain_off_grid import RectanglePhantom, ShortAxisPhantom, StaticPhantom, console
from strain_off_grid.phantoms.dataclass_saving import load_dataclass
from strain_off_grid.simulation import (
    AcquisitionSettings,
    sample_scatterers,
    simulate_phantom_acquisition,
    transmit_times,
)
from strain_off_grid.simulation.simulate import time_to_next_transmit

CARDIAC_PHANTOM_PATH = "out/miccai_cardiac_phantom.hdf5"
EDGE_WIDTHS = {"ring": 0.5e-3, "polygon": 2e-3}


def _ring_phantom() -> ShortAxisPhantom:
    return ShortAxisPhantom(
        b=np.array([0.0, 0.0, 40e-3]),
        inner_diameter_min=30e-3,
        inner_diameter_max=40e-3,
        outer_diameter_min=40.5e-3,
        outer_diameter_max=50e-3,
        thickness_variation=0.0,
        torsion_amplitude=np.deg2rad(12.0),
    )


def _rectangle_phantom() -> RectanglePhantom:
    return RectanglePhantom(
        b=np.array([0.0, 0.0, 50e-3]),
        width=5e-3,
        height=20e-3,
        max_vertical_strain=2.0,
        max_horizontal_strain=2.0,
    )


PHANTOMS = {
    "ring": _ring_phantom,
    "polygon": lambda: load_dataclass(CARDIAC_PHANTOM_PATH),
    "static": lambda: StaticPhantom(b=np.array([0.0, 0.0, 50e-3])),
    "rectangle": _rectangle_phantom,
}


def main() -> None:
    args = _parse_arguments()
    zea.init_device()
    np.random.seed(args.seed)
    phantom = PHANTOMS[args.phantom]()
    positions, amplitudes = sample_scatterers(
        phantom, args.scatterers, EDGE_WIDTHS.get(args.phantom)
    )
    frame_rate = args.frame_rate or args.n_frames / phantom.period
    times = transmit_times(args.n_frames, args.n_tx, frame_rate, args.prf)
    acquisition = simulate_phantom_acquisition(
        phantom, positions, amplitudes, times, _acquisition_settings(args)
    )
    _save(Path(args.out), acquisition, time_to_next_transmit(times, frame_rate))
    phantom.to_hdf5(args.out, group="/custom/phantom")
    console.log(f"Saved simulated acquisition to {args.out}")


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="source/simulated_phantom.hdf5")
    parser.add_argument("--phantom", default="ring", choices=sorted(PHANTOMS))
    parser.add_argument("--scatterers", type=int, default=10000)
    parser.add_argument("--n-frames", type=int, default=1)
    parser.add_argument("--n-tx", type=int, default=3, help="Transmits per frame")
    parser.add_argument(
        "--prf", type=float, default=2000.0, help="Transmits per second in a frame"
    )
    parser.add_argument(
        "--frame-rate", type=float, help="Default: the frames span one phantom period"
    )
    parser.add_argument(
        "--focal-type",
        default="diverging",
        choices=["diverging", "focused", "planewave"],
    )
    parser.add_argument("--angle-delta-deg", type=float, default=0.0)
    parser.add_argument(
        "--attenuation", type=float, default=0.54, help="In dB/cm/MHz"
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _acquisition_settings(args: argparse.Namespace) -> AcquisitionSettings:
    return AcquisitionSettings(
        focal_type=args.focal_type,
        n_tx=args.n_tx,
        angle_step=np.deg2rad(args.angle_delta_deg),
        attenuation=args.attenuation,
    )


def _save(path: Path, acquisition, intervals: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    scan = acquisition.parameters.to_scan_dict()
    zea.File.create(
        path,
        data={"raw_data": acquisition.raw_data.astype(np.float32)},
        scan={**scan, "time_to_next_transmit": intervals},
        probe={**acquisition.parameters.to_probe_dict(), "name": "S5-1"},
        metadata={"subject": {"type": "phantom"}},
        us_machine="field_jax",
        overwrite=True,
        warn_missing_optional_fields=False,
    )


if __name__ == "__main__":
    main()

"""Compare solutions of the in-vivo bursts with the references."""

import re
from pathlib import Path

import numpy as np
import zea
from imagelib import Image

from strain_off_grid.open_h_rf.burst import load_burst_velocities, median_strain_rate
from strain_off_grid.open_h_rf.gastrocnemius import MuscleReference
from strain_off_grid.open_h_rf.phase_velocity import (
    load_axial_velocity_image,
    sample_axial_velocities,
)
from strain_off_grid.phantoms.block_matching import get_baseline_tracking_velocities
from strain_off_grid.solver.initialize import beamform_all_frames, preprocess_rf_data
from strain_off_grid.velocities import Velocities2D

AXIAL = np.array([0.0, 1.0])
MUSCLE_REGION = [-19e-3, 19e-3, 4e-3, 32e-3]
HEART_REGION = [-40e-3, 40e-3, 20e-3, 110e-3]
GRID_SPACING = 1e-3


def evaluate_muscle_burst(solution_path: Path, source_path: Path) -> dict[str, float]:
    """Strain rates of the calf muscle from every method, and the tracked reference."""
    window = window_index(solution_path)
    reference = MuscleReference.load(source_path)
    burst = load_burst_velocities(solution_path)
    phase_image = load_axial_velocity_image(source_path, window, MUSCLE_REGION)
    phase = sample_axial_velocities(phase_image, burst.solver.positions)
    grid = _grid_points(MUSCLE_REGION)
    grid = grid[reference.is_inside_muscle(grid, window)]
    fascicle = reference.fascicle_direction[window]
    return {
        "window": window,
        "time": reference.time[window],
        "thickness_reference": reference.thickness_strain_rate[window],
        "fascicle_reference": reference.fascicle_strain_rate[window],
        "solver_axial": median_strain_rate(burst.solver, AXIAL, grid),
        "baseline_axial": median_strain_rate(burst.baseline, AXIAL, grid),
        "phase_axial": median_strain_rate(phase, AXIAL, grid),
        "solver_fascicle": median_strain_rate(burst.solver, fascicle, grid),
        "baseline_fascicle": median_strain_rate(burst.baseline, fascicle, grid),
        **_axial_velocity_errors(burst, phase_image),
    }


def _axial_velocity_errors(burst, phase_image: Image) -> dict[str, float]:
    """Root mean square difference in axial velocity with the phase estimate."""
    errors = {}
    for name in ("solver", "baseline"):
        velocities = getattr(burst, name)
        phase = sample_axial_velocities(phase_image, velocities.positions)
        difference = velocities.velocities[:, 1] - phase.velocities[:, 1]
        errors[f"{name}_velocity_error"] = float(np.sqrt(np.mean(difference**2)))
    return errors


def evaluate_heart_burst(solution_path: Path, source_path: Path) -> dict[str, float]:
    """Axial velocities and strain rates against tracking between full frames."""
    burst = load_burst_velocities(solution_path)
    frames, frame_interval = _compounded_frames(source_path)
    row = {}
    for name in ("solver", "baseline"):
        velocities = getattr(burst, name)
        reference = _track_full_frames(frames, velocities.positions, frame_interval)
        row |= _compare_heart_velocities(name, velocities, reference)
    return row


def _compare_heart_velocities(
    name: str, estimate: Velocities2D, reference: Velocities2D
) -> dict[str, float]:
    grid = estimate.positions
    return {
        f"{name}_axial": median_strain_rate(estimate, AXIAL, grid),
        f"{name}_axial_reference": median_strain_rate(reference, AXIAL, grid),
        f"{name}_velocity": float(np.median(estimate.velocities[:, 1])),
        f"{name}_velocity_reference": float(np.median(reference.velocities[:, 1])),
        f"{name}_velocity_correlation": float(
            np.corrcoef(estimate.velocities[:, 1], reference.velocities[:, 1])[0, 1]
        ),
    }


def _compounded_frames(source_path: Path) -> tuple[list[Image], float]:
    """Compounds all transmits of every frame, and gives the time between frames."""
    with zea.File(source_path) as file:
        raw_data = file.data.raw_data[:]
        interval = float(np.sum(file.scan.time_to_next_transmit[0]))
    return [_compound(source_path, frame) for frame in raw_data], interval


def _compound(source_path: Path, raw_frame: np.ndarray) -> Image:
    with zea.File(source_path) as file:
        parameters = file.load_parameters()
    data, parameters = preprocess_rf_data(raw_frame[None], parameters, harmonic=True)
    images = beamform_all_frames(
        data[0],
        parameters,
        HEART_REGION,
        f_number=1.0,
        enable_pfield=False,
        beamformer="delay_and_sum",
    )
    compounded = Image(images.array.sum(axis=0), limits=images.limits[1:])
    return compounded.abs().normalize().log_compress().clip(-60, 0)


def _track_full_frames(
    frames: list[Image], positions: np.ndarray, interval: float
) -> Velocities2D:
    """Central difference of the motion to the next and to the previous frame."""
    previous, middle, following = frames
    options = {"block_size": (21, 21), "search_range": 21}
    forward = get_baseline_tracking_velocities(
        middle, following, positions, interval, **options
    )
    backward = get_baseline_tracking_velocities(
        middle, previous, positions, interval, **options
    )
    mean = (forward.velocities - backward.velocities) / 2
    return forward.with_velocities(mean)


def window_index(solution_path: Path) -> int:
    match = re.search(r"window-(\d+)", solution_path.stem)
    if match is None:
        raise ValueError(f"No window number in the file name {solution_path}")
    return int(match.group(1))


def _grid_points(region: list[float]) -> np.ndarray:
    x_min, x_max, z_min, z_max = region
    x, z = np.meshgrid(
        np.arange(x_min, x_max, GRID_SPACING), np.arange(z_min, z_max, GRID_SPACING)
    )
    return np.stack([x.ravel(), z.ravel()], axis=-1)

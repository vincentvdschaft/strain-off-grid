"""Velocities that the solver and block matching find in one in-vivo burst."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from imagelib import Image

from strain_off_grid.phantoms.block_matching import get_baseline_tracking_velocities
from strain_off_grid.strain.strain_rate_map import compute_strain_rate_map
from strain_off_grid.velocities import Velocities2D

MAX_SPEED = 0.1
SMOOTHING_DISTANCE = 5e-3


@dataclass
class BurstVelocities:
    """Velocities at the same points, from the solver and from block matching."""

    solver: Velocities2D
    baseline: Velocities2D


def load_burst_velocities(solution_path: str | Path) -> BurstVelocities:
    """Reads the solver velocities and tracks the same points with block matching."""
    image = Image.load(solution_path).abs().normalize().log_compress().clip(-60, 0)
    timestamps = image.metadata["timestamps"].ravel()
    duration = float(timestamps[-1] - timestamps[0])
    positions = image.metadata["scat_pos"]
    displacements = positions[:, -1] - positions[:, 0]
    solver = Velocities2D(positions[:, 0], displacements / duration)
    baseline = get_baseline_tracking_velocities(
        image[0], image[-1], solver.positions, duration, block_size=(21, 21)
    )
    return BurstVelocities(_remove_fast(solver), baseline)


def _remove_fast(velocities: Velocities2D) -> Velocities2D:
    """Removes failed fits. Block matching has too coarse steps for such a limit."""
    return velocities[np.linalg.norm(velocities.velocities, axis=-1) < MAX_SPEED]


def median_strain_rate(
    velocities: Velocities2D, direction: np.ndarray, grid: np.ndarray
) -> float:
    """Median strain rate along a direction over (n, 2) grid points.

    A few neighborhoods of nearly collinear points give extreme strain rates.
    """
    strain_rates = compute_strain_rate_map(
        velocities, direction, grid, SMOOTHING_DISTANCE, SMOOTHING_DISTANCE
    )
    return float(np.median(strain_rates))

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
from imagelib import Image, Limits, LimitsND, stack
from scipy.spatial import KDTree

from strain_off_grid import console
from strain_off_grid.dimconvert import promote_2d_to_3d
from strain_off_grid.phantoms import DynamicPhantom, load_dataclass
from strain_off_grid.phantoms.block_matching import (
    get_baseline_tracking_velocities,
)
from strain_off_grid.strain.strain_rate_map import compute_strain_rate_map
from strain_off_grid.velocities import Velocities2D, Velocities3D

PRINCIPAL_AXIS = 0
ORTHOGONAL_AXIS = 1


MAX_VELOCITY = 0.05


@dataclass
class StrainRateMaps:
    """Strain rate maps of one solution, or stacked over time.

    Attributes:
        solver: From the fitted scatterers.
        baseline: From block matching at the same points.
        ground_truth: From true velocities, smoothed like the two estimates.
        exact: The true strain rate at every pixel, without any smoothing.
    """

    solver: Image
    baseline: Image
    ground_truth: Image
    exact: Image


@dataclass
class MapSettings:
    """Grid and smoothing of the strain rate maps."""

    limits_yx: LimitsND
    pixel_size: float = 5e-4
    max_distance: float = 5e-3
    kernel_size: float = 5e-3

    def __post_init__(self):
        self.limits_yx = LimitsND(self.limits_yx).fitted_to_pixel_sizes(
            self.pixel_size
        )

    @property
    def grid_xz(self) -> np.ndarray:
        return self.limits_yx.make_grid(pixel_sizes=self.pixel_size)[..., ::-1]


def compute_strain_maps_multi(
    paths: list[str | Path],
    settings: MapSettings,
    direction: np.ndarray | int = PRINCIPAL_AXIS,
) -> StrainRateMaps:
    """Computes the strain rate maps of every solution and stacks them over time."""
    maps = [solution_to_strain_rate_maps(path, settings, direction) for path in paths]
    timestamps = [m.solver.metadata["timestamp"] for m in maps]
    limits = Limits(timestamps[0], timestamps[-1])
    return StrainRateMaps(
        **{
            f.name: stack([getattr(m, f.name) for m in maps], limits=limits)
            for f in fields(StrainRateMaps)
        }
    )


def solution_to_strain_rate_maps(
    path: str | Path,
    settings: MapSettings,
    direction: np.ndarray | int = PRINCIPAL_AXIS,
) -> StrainRateMaps:
    """Computes the strain rate maps of one solution file of a simulated phantom."""
    image, phantom = load_image_and_phantom(path)
    solver = _get_solver_velocities(image=image)
    time, duration = solver.timestamp, _duration(image)
    baseline = _get_baseline_velocities(image, solver.positions, duration)
    truth = _get_ground_truth_velocities(phantom, time, duration)
    grid = settings.grid_xz
    directions = _get_directions(phantom, grid, direction, time)
    outside = ~phantom.points_in_phantom(grid, t=time)

    def to_image(strain_rate_map: np.ndarray) -> Image:
        masked = np.where(outside, np.nan, strain_rate_map)
        return Image(masked, limits=settings.limits_yx, metadata={"timestamp": time})

    def velocities_to_image(velocities: Velocities2D) -> Image:
        return to_image(
            compute_strain_rate_map(
                velocities=velocities,
                directions=directions,
                target_grid=grid,
                max_distance=settings.max_distance,
                kernel_size=settings.kernel_size,
            )
        )

    return StrainRateMaps(
        solver=velocities_to_image(solver),
        baseline=velocities_to_image(baseline),
        ground_truth=velocities_to_image(truth),
        exact=to_image(_exact_strain_rate(phantom, grid, directions, time, duration)),
    )


def _duration(image: Image) -> float:
    """Time between the first and the last transmit of a solution."""
    timestamps = image.metadata["timestamps"].ravel()
    return float(timestamps[-1] - timestamps[0])


def _get_baseline_velocities(
    image: Image, positions: np.ndarray, duration: float
) -> Velocities2D:
    """Tracks the solver points with block matching."""
    return get_baseline_tracking_velocities(
        image0=image[0],
        image1=image[-1],
        positions0=positions,
        dt=duration,
        block_size=(21, 21),
    )


def _exact_strain_rate(
    phantom: DynamicPhantom,
    grid_xz: np.ndarray,
    directions: np.ndarray,
    time: float,
    duration: float,
) -> np.ndarray:
    strain_rate = phantom.compute_strain_rate(
        promote_2d_to_3d(grid_xz.reshape(-1, 2)),
        promote_2d_to_3d(directions),
        t=time,
        dt=duration,
    )
    return strain_rate.reshape(grid_xz.shape[:-1])


def _get_directions(
    phantom: DynamicPhantom, grid_xz: np.ndarray, direction: np.ndarray | int, t: float
) -> np.ndarray:
    """Directions to project the strain rate onto, shape (n_points, 2)."""
    if isinstance(direction, np.ndarray):
        return np.broadcast_to(direction, (grid_xz[..., 0].size, 2))
    principal = phantom.principal_axis(grid_xz, t).reshape(-1, 2)
    if direction == ORTHOGONAL_AXIS:
        return np.stack([-principal[:, 1], principal[:, 0]], axis=-1)
    return principal


def _get_ground_truth_velocities(
    phantom: DynamicPhantom, time: float, duration: float
) -> Velocities2D:
    """True mean velocities over the solved window at points inside the phantom."""
    positions = phantom.sample_points_at_time(500, time)
    return phantom.get_velocities(positions, t=time, dt=duration).to_2d()


def _read_timestamps(paths):
    timestamps = []
    for path in paths:
        image = Image.load(path)
        print(f"Read timestamps from {path}: {image.metadata['timestamps'].ravel()}")
        timestamps.append(image.metadata["timestamps"].ravel()[0])
    return np.array(timestamps)


def load_image_and_phantom(path: str | Path) -> tuple[Image, DynamicPhantom]:
    image = Image.load(path).abs().normalize().log_compress().clip(-60, 0).to_pixels()
    phantom: DynamicPhantom = load_dataclass(str(path), group="/custom/phantom")
    return image, phantom


def stack_maps(maps: list[Image]) -> Image:
    arrays = [m.array for m in maps]
    stacked_array = np.stack(arrays, axis=0)
    return Image(
        stacked_array,
        limits=LimitsND([Limits(0, len(maps) - 1), *maps[0].limits]),
    )


def strain_rate_make_grid_compute_map(
    velocities: Velocities2D,
    directions: np.ndarray,
    map_shape: tuple[int, int],
    map_limits: LimitsND,
    phantom: DynamicPhantom,
    max_distance: float = 5e-3,
    kernel_size: float = 2e-3,
    t: float = 0.0,
) -> Image:
    """Computes the strain rate map from the given velocities.

    Args:
        velocities: The velocities to compute the strain rate map from.
        directions: The directions to compute the strain rate map in.
        map_shape: The shape of the map to compute.
        map_limits: The limits of the map to compute (ylims, xlims).
        phantom: The phantom to compute the strain rate map in.
        max_distance: The maximum distance to consider for each point in the target grid.
        t: The time at which to compute the strain rate map.

    Returns:
        The strain rate map as a 1D array of shape (n_points,).
    """

    target_grid = map_limits.make_grid(map_shape).reshape(-1, map_limits.ndim)[
        ..., ::-1
    ]

    strain_rate_map = compute_strain_rate_map(
        velocities=velocities,
        directions=np.array([0.0, 1.0]),
        target_grid=target_grid,
        max_distance=max_distance,
        kernel_size=kernel_size,
    )
    strain_rate_map[
        ~phantom.points_in_phantom(target_grid.reshape(-1, target_grid.shape[-1]), t=t)
    ] = np.nan

    return Image(
        strain_rate_map.reshape(map_shape), limits=map_limits, metadata={"t": t}
    )


def _get_solver_velocities(image: Image) -> Velocities2D:
    """
    Computes the velocities from the solver's output. The velocity is computed from frame 0 to frame -1.
    The timestamp is set to the timestamp of frame 0.


    """
    positions_all_frames = image.metadata["scat_pos"]
    timestamps = image.metadata["timestamps"].ravel()
    dt = timestamps[-1] - timestamps[0]
    positions_frame0 = positions_all_frames[:, 0]
    velocities_2d_solver = Velocities3D(
        positions=positions_frame0,
        velocities=np.diff(positions_all_frames[:, [0, -1]], axis=1)[:, 0] / dt,
        timestamp=timestamps[0],
    ).to_2d()

    intensities = image.metadata["scat_amp"][:, 0]
    intensities = intensities / np.max(intensities)
    velocities_2d_solver = _filter_solver_velocities(
        velocities_2d_solver,
        intensities=intensities,
        min_intensity=0.1,
        max_velocity_magnitude=MAX_VELOCITY,
    )
    console.log("Filtered solver velocities: %d points" % len(velocities_2d_solver))

    return velocities_2d_solver


def _filter_solver_velocities(
    velocities: Velocities2D,
    intensities: np.ndarray,
    min_intensity: float = 0.1,
    max_velocity_magnitude: float = 0.1,
) -> Velocities2D:
    if intensities is not None:
        mask_intensity = intensities > min_intensity
    else:
        mask_intensity = np.ones(velocities.positions.shape[0], dtype=bool)

    velocity_magnitudes = np.linalg.norm(velocities.velocities, axis=1)
    mask_velocity = velocity_magnitudes < max_velocity_magnitude

    mask = mask_intensity & mask_velocity
    return velocities[mask]


def _filter_solver_velocities_harmonic(
    velocities: Velocities2D,
    intensities: np.ndarray,
    neighborhood_radius: float = 6e-3,
    min_relative_intensity: float = 0.1,
    max_velocity_magnitude: float = 0.1,
) -> Velocities2D:
    """Filters solver velocities using a spatially-local intensity threshold.

    Harmonic imaging intensity can vary strongly over the field of view, so a
    single global intensity threshold (as in `_filter_solver_velocities`) either
    discards valid points in dim regions or keeps noise in bright ones. Instead,
    a point is kept only if its intensity is at least `min_relative_intensity`
    times the maximum intensity found within `neighborhood_radius` of it.
    """
    if intensities is not None:
        local_max_intensity = _find_max_in_neighborhood(
            velocities.positions, intensities, radius=neighborhood_radius
        )
        mask_intensity = intensities > min_relative_intensity * local_max_intensity
    else:
        mask_intensity = np.ones(velocities.positions.shape[0], dtype=bool)

    velocity_magnitudes = np.linalg.norm(velocities.velocities, axis=1)
    mask_velocity = velocity_magnitudes < max_velocity_magnitude

    mask = mask_intensity & mask_velocity
    return velocities[mask]


def _find_max_in_neighborhood(
    positions: np.ndarray, intensities: np.ndarray, radius: float
) -> np.ndarray:
    """For each point, finds the max intensity among points within `radius` of it."""
    tree = KDTree(positions)
    neighbor_indices = tree.query_ball_point(positions, r=radius)
    return np.array([intensities[indices].max() for indices in neighbor_indices])

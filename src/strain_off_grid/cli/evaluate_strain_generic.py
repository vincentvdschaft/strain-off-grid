"""Compute strain rate maps from any solver solution file.

Needs no phantom, raw source file, folder layout or hand-drawn mask: the time
between transmits comes from the `timestamps` stored in each solution, and the
map is masked by distance to the tracked scatterers.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from imagelib import Image, Limits, LimitsND, stack
from scipy.spatial import KDTree

from strain_off_grid import console
from strain_off_grid.phantoms.block_matching import get_baseline_tracking_velocities
from strain_off_grid.strain.evaluate import _filter_solver_velocities_harmonic
from strain_off_grid.strain.strain_rate_map import compute_strain_rate_map
from strain_off_grid.velocities import Velocities2D

try:
    from storepari import (
        AxesSettings,
        DimsSettings,
        GridSettings,
        NapariImage,
        NapariPoints,
        ViewerSettings,
        ViewerState,
    )

    _STOREPARI_IMPORT_ERROR = None
except Exception as exception:  # napari needs Qt/OpenGL, missing when headless
    _STOREPARI_IMPORT_ERROR = exception

MIN_POINTS_FOR_STRAIN = 3
DAS_DYNAMIC_RANGE_DB = 60
LAYERS_PER_GROUP = 3


@dataclass
class MapSettings:
    limits_zx: LimitsND
    pixel_size: float
    direction: np.ndarray
    max_distance: float
    kernel_size: float
    mask_distance: float

    @property
    def grid_xz(self) -> np.ndarray:
        return self.limits_zx.make_grid(pixel_sizes=self.pixel_size)[..., ::-1]


@dataclass
class SolutionMaps:
    solver: Image
    baseline: Image
    das: Image
    solver_positions: np.ndarray
    baseline_positions: np.ndarray


def main() -> None:
    args = _parse_arguments()
    paths = [Path(path) for path in args.paths]
    settings = _make_map_settings(args, paths[0])
    results = [_evaluate_solution(path, settings, args) for path in paths]
    output_path = Path(args.out)
    _save_maps(results, output_path)
    _show_in_napari(results, output_path.with_name("viewer_state.hdf5"), args.no_show)


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute strain rate maps from solver solution files."
    )
    _add_input_output_arguments(parser)
    _add_map_arguments(parser)
    _add_filter_arguments(parser)
    return parser.parse_args()


def _add_input_output_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("paths", nargs="+", help="Solution files, one map each.")
    parser.add_argument("--out", default="out/strain_maps_generic.hdf5")
    parser.add_argument("--no-show", action="store_true", help="Do not open napari.")
    parser.add_argument(
        "--from-index",
        type=int,
        default=0,
        help="Time index (frame-major over frames x transmits) to track from.",
    )
    parser.add_argument(
        "--to-index", type=int, default=-1, help="Time index to track to."
    )


def _add_map_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--direction",
        type=float,
        nargs=2,
        default=(0.0, 1.0),
        metavar=("DX", "DZ"),
        help="Direction to project the strain rate onto. Default: axial.",
    )
    parser.add_argument(
        "--region",
        type=float,
        nargs=4,
        default=None,
        metavar=("X_MIN", "X_MAX", "Z_MIN", "Z_MAX"),
        help="Map region in meters. Default: the first solution's image region.",
    )
    parser.add_argument("--map-pixel-size", type=float, default=2e-4)
    parser.add_argument(
        "--max-distance",
        type=float,
        default=5e-3,
        help="Neighbourhood radius used to fit the local strain rate.",
    )
    parser.add_argument(
        "--kernel-size",
        type=float,
        default=2e-3,
        help="Gaussian kernel bandwidth used to interpolate onto the map grid.",
    )
    parser.add_argument(
        "--mask-distance",
        type=float,
        default=5e-3,
        help="Hide map pixels further than this from any tracked point.",
    )


def _add_filter_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--min-intensity",
        type=float,
        default=0.1,
        help="Minimum scatterer amplitude relative to the local maximum.",
    )
    parser.add_argument(
        "--neighborhood-radius",
        type=float,
        default=2e-3,
        help="Radius for the local maximum used by --min-intensity.",
    )
    parser.add_argument(
        "--max-velocity",
        type=float,
        default=float("inf"),
        help="Drop solver points faster than this (m/s).",
    )
    parser.add_argument(
        "--baseline-max-velocity",
        type=float,
        default=float("inf"),
        help="Drop block-matching points faster than this (m/s).",
    )
    parser.add_argument("--block-size", type=int, nargs=2, default=(21, 21))


def _make_map_settings(args: argparse.Namespace, first_path: Path) -> MapSettings:
    limits_zx = _map_limits_zx(args.region, first_path)
    return MapSettings(
        limits_zx=limits_zx.fitted_to_pixel_sizes(args.map_pixel_size),
        pixel_size=args.map_pixel_size,
        direction=_unit_vector(np.array(args.direction)),
        max_distance=args.max_distance,
        kernel_size=args.kernel_size,
        mask_distance=args.mask_distance,
    )


def _map_limits_zx(region: list[float] | None, first_path: Path) -> LimitsND:
    if region is None:
        return LimitsND(Image.load(first_path).limits[1:])
    x_min, x_max, z_min, z_max = region
    return LimitsND((z_min, z_max, x_min, x_max))


def _unit_vector(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError("--direction must not be the zero vector.")
    return vector / norm


def _evaluate_solution(
    path: Path, settings: MapSettings, args: argparse.Namespace
) -> SolutionMaps:
    console.log(f"Processing {path}")
    image = _load_das_image(path)
    dt = _time_between(image, args.from_index, args.to_index)
    solver = _solver_velocities(image, dt, args)
    baseline = _baseline_velocities(image, solver, dt, args)
    return SolutionMaps(
        solver=_masked_strain_map(solver, settings, label="solver"),
        baseline=_masked_strain_map(baseline, settings, label="baseline"),
        das=image[args.from_index],
        solver_positions=solver.positions,
        baseline_positions=baseline.positions,
    )


def _load_das_image(path: Path) -> Image:
    image = Image.load(path).abs().normalize().log_compress()
    return image.clip(-DAS_DYNAMIC_RANGE_DB, 0)


def _time_between(image: Image, from_index: int, to_index: int) -> float:
    """Returns the time in seconds between two time indices of a solution."""
    timestamps = _solved_timestamps(image)
    dt = float(timestamps[to_index] - timestamps[from_index])
    if dt <= 0:
        raise ValueError(f"--to-index must come after --from-index (dt={dt}).")
    console.log(f"Tracking time index {from_index} -> {to_index}, dt={dt:.3e} s")
    return dt


def _solved_timestamps(image: Image) -> np.ndarray:
    """Returns the timestamps of the time points the solver actually fitted.

    The stored (n_frames, n_tx) timestamps flatten frame-major to the full time
    axis. The solver grows outward from the middle time point, so a solution
    can hold only the middle part of that axis (same offset as
    `save_solutions._get_base_image`).
    """
    all_timestamps = np.ravel(image.metadata["timestamps"])
    n_solved = image.metadata["scat_pos"].shape[1]
    offset = (len(all_timestamps) - n_solved) // 2
    if offset < 0:
        raise ValueError(
            f"{n_solved} time points but {len(all_timestamps)} timestamps."
        )
    if offset > 0:
        console.log(
            f"[yellow]Solver fitted the middle {n_solved}/{len(all_timestamps)} time points."
        )
    return all_timestamps[offset : offset + n_solved]


def _solver_velocities(
    image: Image, dt: float, args: argparse.Namespace
) -> Velocities2D:
    positions = image.metadata["scat_pos"]
    start = positions[:, args.from_index]
    end = positions[:, args.to_index]
    velocities = Velocities2D(positions=start, velocities=(end - start) / dt)
    kept = _filter_solver_velocities_harmonic(
        velocities,
        intensities=_relative_intensities(image, args.from_index),
        neighborhood_radius=args.neighborhood_radius,
        min_relative_intensity=args.min_intensity,
        max_velocity_magnitude=args.max_velocity,
    )
    console.log(f"Solver: kept {len(kept)}/{len(velocities)} points")
    return kept


def _relative_intensities(image: Image, time_index: int) -> np.ndarray:
    amplitudes = np.abs(image.metadata["scat_amp"][:, time_index])
    return amplitudes / np.max(amplitudes)


def _baseline_velocities(
    image: Image, solver: Velocities2D, dt: float, args: argparse.Namespace
) -> Velocities2D:
    """Tracks the solver's start positions with DAS block matching."""
    if len(solver) == 0:
        return solver
    baseline = get_baseline_tracking_velocities(
        image0=image[args.from_index],
        image1=image[args.to_index],
        positions0=solver.positions,
        dt=dt,
        block_size=tuple(args.block_size),
    )
    kept = _slower_than(baseline, args.baseline_max_velocity)
    console.log(f"Baseline: kept {len(kept)}/{len(baseline)} points")
    return kept


def _slower_than(velocities: Velocities2D, max_speed: float) -> Velocities2D:
    speeds = np.linalg.norm(velocities.velocities, axis=-1)
    return velocities[speeds <= max_speed]


def _masked_strain_map(
    velocities: Velocities2D, settings: MapSettings, label: str
) -> Image:
    strain_map = _strain_rate_map_or_nan(velocities, settings, label)
    far = _far_from_points(
        settings.grid_xz, velocities.positions, settings.mask_distance
    )
    strain_map[far] = np.nan
    return Image(strain_map, limits=settings.limits_zx)


def _strain_rate_map_or_nan(
    velocities: Velocities2D, settings: MapSettings, label: str
) -> np.ndarray:
    """Returns the strain rate map, or all NaN when there are too few points."""
    grid = settings.grid_xz
    if len(velocities) < MIN_POINTS_FOR_STRAIN:
        return _nan_map_with_warning(grid, f"{label}: only {len(velocities)} points")
    try:
        return compute_strain_rate_map(
            velocities=velocities,
            directions=settings.direction,
            target_grid=grid,
            max_distance=settings.max_distance,
            kernel_size=settings.kernel_size,
        )
    except ValueError:
        message = f"{label}: no {MIN_POINTS_FOR_STRAIN} points within --max-distance"
        return _nan_map_with_warning(grid, message)


def _nan_map_with_warning(grid: np.ndarray, reason: str) -> np.ndarray:
    console.log(f"[yellow]Empty strain map ({reason}). Try looser filters.")
    return np.full(grid.shape[:-1], np.nan)


def _far_from_points(
    grid: np.ndarray, positions: np.ndarray, max_distance: float
) -> np.ndarray:
    grid_shape = grid.shape[:-1]
    if len(positions) == 0:
        return np.ones(grid_shape, dtype=bool)
    distances, _ = KDTree(positions).query(grid.reshape(-1, grid.shape[-1]))
    return distances.reshape(grid_shape) > max_distance


def _stack_images(images: list[Image]) -> Image:
    return stack(images, limits=Limits(0, len(images) - 1))


def _save_maps(results: list[SolutionMaps], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _stack_images([r.solver for r in results]).save(output_path, group="/solver")
    _stack_images([r.baseline for r in results]).save(
        output_path, group="/baseline", append=True
    )
    _stack_images([r.das for r in results]).save(output_path, group="/das", append=True)
    console.log(f"Saved strain maps to {output_path}")


def _show_in_napari(
    results: list[SolutionMaps], state_path: Path, no_show: bool
) -> None:
    if _STOREPARI_IMPORT_ERROR is not None:
        console.log(f"[yellow]Skipping napari: {_STOREPARI_IMPORT_ERROR}")
        return
    layers = _solver_layers(results) + _baseline_layers(results)
    viewer_state = ViewerState(layers=layers, settings=_viewer_settings())
    viewer_state.to_hdf5(state_path)
    if not no_show:
        viewer_state.run()


def _solver_layers(results: list[SolutionMaps]) -> list:
    strain = _stack_images([r.solver for r in results])
    positions = [r.solver_positions for r in results]
    return _group_layers(results, "Solver", strain, positions, "white")


def _baseline_layers(results: list[SolutionMaps]) -> list:
    strain = _stack_images([r.baseline for r in results])
    positions = [r.baseline_positions for r in results]
    return _group_layers(results, "Baseline", strain, positions, "orange")


def _group_layers(
    results: list[SolutionMaps],
    name: str,
    strain: Image,
    positions: list[np.ndarray],
    color: str,
) -> list:
    das = _stack_images([r.das for r in results])
    return [
        _das_layer(das, name),
        _strain_layer(strain, name),
        _points_layer(positions, name, color, point_size=das.scale[-1] * 4),
    ]


def _das_layer(das: Image, name: str) -> "NapariImage":
    return NapariImage(
        data=das.array,
        name=f"DAS ({name})",
        scale=das.scale,
        translate=das.translate,
        contrast_limits=(-DAS_DYNAMIC_RANGE_DB, 0.0),
        colormap="gray",
    )


def _strain_layer(strain: Image, name: str) -> "NapariImage":
    return NapariImage(
        data=strain.array,
        name=f"Strain Rate ({name})",
        scale=strain.scale,
        translate=strain.translate,
        contrast_limits=_symmetric_contrast_limits(strain.array),
        colormap="coolwarm",
        colorbar=True,
        opacity=0.6,
    )


def _symmetric_contrast_limits(array: np.ndarray) -> tuple[float, float]:
    finite = np.abs(array[np.isfinite(array)])
    vmax = float(np.percentile(finite, 99)) if finite.size else 1.0
    vmax = vmax or 1.0
    return (-vmax, vmax)


def _points_layer(
    positions: list[np.ndarray], name: str, color: str, point_size: float
) -> "NapariPoints":
    return NapariPoints(
        data=_positions_to_napari_points(positions),
        name=f"Tracked Points ({name})",
        face_color=color,
        border_color=color,
        size=point_size,
    )


def _positions_to_napari_points(positions_per_map: list[np.ndarray]) -> np.ndarray:
    """Turns per-map (x, z) positions into napari (map, z, x) coordinates."""
    rows = [
        np.column_stack([np.full(len(xz), index), xz[:, 1], xz[:, 0]])
        for index, xz in enumerate(positions_per_map)
    ]
    return np.concatenate(rows, axis=0).reshape(-1, 3)


def _viewer_settings() -> "ViewerSettings":
    return ViewerSettings(
        dims=DimsSettings(ndisplay=2, order=(0, 1), axis_labels=["map", "z", "x"]),
        axes=AxesSettings(visible=True),
        grid=GridSettings(enabled=True, shape=(1, 2), stride=LAYERS_PER_GROUP),
    )


if __name__ == "__main__":
    main()

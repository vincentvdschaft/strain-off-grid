import argparse
import re
import warnings
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
from imagelib import Image, Limits, LimitsND, stack
from plotlib import STYLE_DARK, use_style
from scipy.spatial import KDTree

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
except Exception as exc:  # napari/vispy pull in Qt/OpenGL, which may be unavailable
    # in headless environments (e.g. Docker without a display/GL stack).
    _STOREPARI_IMPORT_ERROR = exc

from strain_off_grid import console
from strain_off_grid.heart_wall_outlines import heart_wall_boxes
from strain_off_grid.phantoms.block_matching import get_baseline_tracking_velocities
from strain_off_grid.phantoms.chained_boxes import _points_in_any_box
from strain_off_grid.strain.evaluate import _filter_solver_velocities_harmonic
from strain_off_grid.strain.strain_rate_map import compute_strain_rate_map
from strain_off_grid.velocities import Velocities2D, Velocities3D

TX_PATTERN = re.compile(r"tx(\d+)-(\d+)")
FRAME_PATTERN = re.compile(r"frame-(\d+)")
# One pixel in 0.8 ms is 0.25 m/s, so a lower limit removes most tracked points.
BASELINE_MAX_VELOCITY = 0.4


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "path",
        nargs="?",
        type=str,
        default="out/sweep/in_vivo_00",
        help="Sweep directory containing frame-*/tx*.hdf5 solver solutions.",
    )
    parser.add_argument(
        "--source-file",
        type=str,
        default="source/20251222_s3_a4ch_line_dw_0000.hdf5",
        help="Raw acquisition file used to look up the real transmit timing "
        "(scan/time_to_next_transmit). Falls back to dt=1 (arbitrary units) "
        "if not found.",
    )
    parser.add_argument(
        "--direction",
        type=float,
        nargs=2,
        default=(0.0, 1.0),
        metavar=("DX", "DZ"),
        help="Direction to project the strain rate onto. There is no phantom "
        "to derive a principal axis from for in-vivo data, so a fixed "
        "direction vector is used instead.",
    )
    parser.add_argument(
        "--average-transmits",
        action="store_true",
        help="Average the strain rate maps over the transmits within a frame. "
        "If not set, every transmit burst is kept as its own map.",
    )
    parser.add_argument(
        "--map-pixel-size",
        type=float,
        default=2e-4,
    )
    parser.add_argument(
        "--max-distance",
        type=float,
        default=5e-3,
        help="Neighbourhood radius used to fit the local strain rate.",
    )
    parser.add_argument(
        "--kernel-size",
        type=float,
        default=5e-3,
        help="Gaussian kernel bandwidth used to interpolate strain rates onto the map grid.",
    )
    parser.add_argument(
        "--mask-distance",
        type=float,
        default=10e-3,
        help="Mask out map pixels further than this distance from any solver point.",
    )
    parser.add_argument(
        "--min-intensity",
        type=float,
        default=0.5,
        help="Minimum intensity, relative to the max intensity within "
        "--neighborhood-radius, required to keep a solver point.",
    )
    parser.add_argument(
        "--neighborhood-radius",
        type=float,
        default=2e-3,
        help="Radius used to find the local max intensity that --min-intensity "
        "is relative to. Harmonic imaging intensity varies strongly over the "
        "field of view, so a local rather than global reference is used.",
    )
    parser.add_argument("--max-velocity", type=float, default=0.3)
    parser.add_argument("--block-size", type=int, nargs=2, default=(21, 21))
    parser.add_argument(
        "--no-show", action="store_true", help="Do not show the results in napari"
    )
    parser.add_argument(
        "--out",
        type=str,
        default="out/",
    )
    parser.add_argument(
        "--max-n-frames",
        type=int,
        default=None,
        help="Maximum number of frames to process",
    )
    parser.add_argument(
        "--specific-frame",
        type=int,
        default=None,
        help="Process only the specified frame",
    )
    parser.add_argument(
        "--specific-transmit",
        type=int,
        default=None,
        help="Process only the specified transmit",
    )
    args = parser.parse_args()

    use_style(STYLE_DARK)

    sweep_dir = Path(args.path)
    frame_dirs = sorted(
        (p for p in sweep_dir.iterdir() if p.is_dir() and FRAME_PATTERN.match(p.name)),
        key=lambda p: int(FRAME_PATTERN.match(p.name).group(1)),
    )

    if args.specific_frame is not None:
        frame_dirs = [
            frame_dir
            for frame_dir in frame_dirs
            if int(FRAME_PATTERN.match(frame_dir.name).group(1)) == args.specific_frame
        ]
    elif args.max_n_frames is not None:
        frame_dirs = frame_dirs[: args.max_n_frames]
    if not frame_dirs:
        raise FileNotFoundError(f"No frame-* directories found in {sweep_dir}")

    time_to_next_transmit = _load_time_to_next_transmit(args.source_file)

    first_image = Image.load(next(frame_dirs[0].glob("tx*.hdf5")))
    map_limits_yx = first_image.limits[1:]
    map_limits_yx = LimitsND((5e-3, 90e-3, -40e-3, 40e-3))

    direction = np.array(args.direction)

    maps_solver = []
    maps_baseline = []
    maps_das = []
    positions_solver = []
    positions_baseline = []
    frame_indices = []
    transmit_starts = []

    for frame_dir in frame_dirs:
        frame_index = int(FRAME_PATTERN.match(frame_dir.name).group(1))
        tx_paths = sorted(frame_dir.glob("tx*.hdf5"))
        if args.specific_transmit is not None:
            tx_paths = [tx_paths[args.specific_transmit]]

        frame_maps_solver = []
        frame_maps_baseline = []
        frame_maps_das = []
        frame_positions_solver = []
        frame_positions_baseline = []
        for tx_path in tx_paths:
            transmits = _parse_transmits(tx_path.stem)
            dt = _burst_dt(time_to_next_transmit, frame_index, transmits)

            console.log(
                f"Processing frame {frame_index}, transmits {transmits[0]}-{transmits[-1]} (dt={dt:.3e}s)"
            )
            (
                map_solver,
                map_baseline,
                map_das,
                tx_positions_solver,
                tx_positions_baseline,
            ) = _compute_invivo_strain_maps(
                tx_path,
                frame=frame_index,
                dt=dt,
                map_limits_yx=map_limits_yx,
                map_pixel_size=args.map_pixel_size,
                direction=direction,
                max_distance=args.max_distance,
                kernel_size=args.kernel_size,
                mask_distance=args.mask_distance,
                min_intensity=args.min_intensity,
                max_velocity_magnitude=args.max_velocity,
                neighborhood_radius=args.neighborhood_radius,
                block_size=tuple(args.block_size),
            )
            frame_maps_solver.append(map_solver)
            frame_maps_baseline.append(map_baseline)
            frame_maps_das.append(map_das)
            frame_positions_solver.append(tx_positions_solver)
            frame_positions_baseline.append(tx_positions_baseline)

        if args.average_transmits:
            maps_solver.append(_nanmean_maps(frame_maps_solver))
            maps_baseline.append(_nanmean_maps(frame_maps_baseline))
            maps_das.append(frame_maps_das[len(frame_maps_das) // 2])
            positions_solver.append(np.concatenate(frame_positions_solver))
            positions_baseline.append(np.concatenate(frame_positions_baseline))
            frame_indices.append(frame_index)
            transmit_starts.append(_parse_transmits(tx_paths[0].stem)[0])
        else:
            maps_solver.extend(frame_maps_solver)
            maps_baseline.extend(frame_maps_baseline)
            maps_das.extend(frame_maps_das)
            positions_solver.extend(frame_positions_solver)
            positions_baseline.extend(frame_positions_baseline)
            frame_indices.extend([frame_index] * len(tx_paths))
            transmit_starts.extend(_parse_transmits(p.stem)[0] for p in tx_paths)

    map_solver = stack(maps_solver, limits=Limits(0, len(maps_solver) - 1))
    map_baseline = stack(maps_baseline, limits=Limits(0, len(maps_baseline) - 1))
    map_das = stack(maps_das, limits=Limits(0, len(maps_das) - 1))
    map_solver = map_solver.add_metadata("frame_indices", np.array(frame_indices))
    map_solver = map_solver.add_metadata("transmit_starts", np.array(transmit_starts))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / "strain_maps_invivo.hdf5"
    map_solver.save(output_path, group="/solver")
    map_baseline.save(output_path, group="/baseline", append=True)
    map_das.save(output_path, group="/das", append=True)
    console.log(f"Saved strain maps to {output_path}")

    if _STOREPARI_IMPORT_ERROR is not None:
        console.log(
            f"[yellow]Skipping napari viewer state (storepari/napari unavailable: "
            f"{_STOREPARI_IMPORT_ERROR})"
        )
        return

    # ======================================================================================
    # Show maps in a napari grid
    # ======================================================================================

    def nan_safe_contrast_limits(*maps, fraction_vmax=1.0) -> tuple[float, float]:
        vmax = 0.0
        for map in maps:
            vmax = max(vmax, np.nanmax(np.abs(map.array)))

        vmax *= fraction_vmax
        return (-vmax, vmax)

    contrast_limits = (-3, 3)

    groups = [
        ("Solver", map_solver, positions_solver, "white"),
        ("Baseline", map_baseline, positions_baseline, "orange"),
    ]

    layers = []
    n_layers_per_group = None

    for group_name, strain_image, group_positions, point_color in groups:
        layers.append(
            NapariImage(
                data=map_das.array,
                name=f"DAS ({group_name})",
                scale=map_das.scale,
                translate=map_das.translate,
                contrast_limits=(-60.0, 0.0),
                colormap="gray",
            )
        )
        layers.append(
            NapariImage(
                data=strain_image.array,
                name=f"Strain Rate ({group_name})",
                scale=strain_image.scale,
                translate=strain_image.translate,
                contrast_limits=contrast_limits,
                colormap="coolwarm",
                colorbar=True,
                opacity=0.6,
            )
        )
        layers.append(
            NapariPoints(
                data=_positions_to_napari_points(group_positions),
                name=f"Velocity Positions ({group_name})",
                face_color=point_color,
                border_color=point_color,
                size=map_das.scale[-1] * 4,
            )
        )
        if n_layers_per_group is None:
            n_layers_per_group = len(layers)

    viewer_state = ViewerState(
        layers=layers,
        settings=ViewerSettings(
            dims=DimsSettings(
                ndisplay=2, order=(0, 1), axis_labels=["frame", "z", "x"]
            ),
            axes=AxesSettings(visible=True),
            grid=GridSettings(enabled=True, shape=(1, 2), stride=n_layers_per_group),
        ),
    ).to_hdf5(out_dir / "viewer_state.hdf5")
    if not args.no_show:
        viewer_state.run()


def _positions_to_napari_points(positions_per_map: list[np.ndarray]) -> np.ndarray:
    """Stacks per-map (x, z) positions into napari (stack, z, x) point coordinates."""
    point_rows = [
        _prepend_stack_index(positions, stack_index)
        for stack_index, positions in enumerate(positions_per_map)
    ]
    return np.concatenate(point_rows, axis=0)


def _prepend_stack_index(positions_xz: np.ndarray, stack_index: int) -> np.ndarray:
    """Turns (N, 2) (x, z) positions into (N, 3) (stack, z, x) napari coordinates."""
    stack_column = np.full(len(positions_xz), stack_index)
    return np.column_stack([stack_column, positions_xz[:, 1], positions_xz[:, 0]])


def _compute_invivo_strain_maps(
    path: str | Path,
    frame: int,
    dt: float,
    map_limits_yx: LimitsND,
    map_pixel_size: float,
    direction: np.ndarray,
    max_distance: float,
    kernel_size: float,
    mask_distance: float,
    min_intensity: float,
    max_velocity_magnitude: float,
    neighborhood_radius: float,
    block_size: tuple[int, int],
) -> tuple[Image, Image, Image, np.ndarray, np.ndarray]:
    image = Image.load(path).abs().normalize().log_compress().clip(-60, 0)
    map_limits_yx = LimitsND(map_limits_yx).fitted_to_pixel_sizes(map_pixel_size)
    target_grid = map_limits_yx.make_grid(pixel_sizes=map_pixel_size)[..., ::-1]

    velocities_2d_solver = _get_solver_velocities_invivo(
        image,
        dt=dt,
        min_intensity=min_intensity,
        max_velocity_magnitude=max_velocity_magnitude,
        neighborhood_radius=neighborhood_radius,
    )
    velocities_2d_solver = _filter_velocities_inside_mask(velocities_2d_solver, frame)
    velocities_2d_baseline = get_baseline_tracking_velocities(
        image0=image[0],
        image1=image[-1],
        positions0=velocities_2d_solver.positions,
        dt=dt,
        block_size=block_size,
    )
    velocities_2d_baseline = _filter_baseline_velocities(
        velocities_2d_baseline, max_velocity_magnitude=BASELINE_MAX_VELOCITY
    )
    strain_rate_map_solver = compute_strain_rate_map(
        velocities=velocities_2d_solver,
        directions=direction,
        target_grid=target_grid,
        max_distance=max_distance,
        kernel_size=kernel_size,
    )
    strain_rate_map_baseline = compute_strain_rate_map(
        velocities=velocities_2d_baseline,
        directions=direction,
        target_grid=target_grid,
        max_distance=max_distance,
        kernel_size=kernel_size,
    )

    mask = _define_mask(target_grid, frame)
    strain_rate_map_solver[mask] = np.nan
    strain_rate_map_baseline[mask] = np.nan

    return (
        Image(strain_rate_map_solver, limits=map_limits_yx, metadata={"dt": dt}),
        Image(strain_rate_map_baseline, limits=map_limits_yx, metadata={"dt": dt}),
        _middle_das_image(image),
        velocities_2d_solver.positions,
        velocities_2d_baseline.positions,
    )


def _filter_velocities_inside_mask(
    velocities: Velocities2D, frame: int
) -> Velocities2D:
    """Keeps only velocities whose positions fall inside the chained boxes."""
    box_endpoints = heart_wall_boxes(frame)
    inside = _points_in_any_box(velocities.positions, box_endpoints)
    return velocities[inside]


def _filter_baseline_velocities(
    velocities: Velocities2D, max_velocity_magnitude: float
) -> Velocities2D:
    """Filter out baseline velocities that are too large in magnitude.

    Baseline velocities are computed from block matching, which can produce
    spurious large velocities in regions of low SNR. This filter removes those
    points to avoid them dominating the strain rate map interpolation.

    Args:
        velocities: Velocities to filter.
        max_velocity_magnitude: Maximum allowed velocity magnitude. Points with
            larger magnitudes will be removed.

    Returns:
        Filtered velocities.
    """
    magnitudes = np.linalg.norm(velocities.velocities, axis=-1)
    mask = magnitudes <= max_velocity_magnitude
    return velocities[mask]


def _middle_das_image(image: Image) -> Image:
    """Returns the middle transmit of the DAS image stack."""
    return image[image.array.shape[0] // 2]


def mask_far_from_points(
    target_grid: np.ndarray, positions: np.ndarray, max_distance: float
) -> np.ndarray:
    """Boolean mask that is True for grid points further than `max_distance` from every point.

    Used to hide the interpolated strain rate far away from any tracked scatterer,
    since there is no phantom geometry to mask against for in-vivo data.
    """
    grid_shape = target_grid.shape[:-1]
    flat_grid = target_grid.reshape(-1, target_grid.shape[-1])
    tree = KDTree(positions)
    distances, _ = tree.query(flat_grid)
    return distances.reshape(grid_shape) > max_distance


def _get_solver_velocities_invivo(
    image: Image,
    dt: float,
    min_intensity: float,
    max_velocity_magnitude: float,
    neighborhood_radius: float,
) -> Velocities2D:
    """Computes velocities from the first to the last transmit of a solved burst."""
    positions_all_transmits = image.metadata["scat_pos"]
    positions_first_transmit = positions_all_transmits[:, 0]
    velocities_2d_solver = Velocities3D(
        positions=positions_first_transmit,
        velocities=np.diff(positions_all_transmits[:, [0, -1]], axis=1)[:, 0] / dt,
    ).to_2d()

    intensities = image.metadata["scat_amp"][:, 0]
    intensities = intensities / np.max(intensities)
    velocities_2d_solver = _filter_solver_velocities_harmonic(
        velocities_2d_solver,
        intensities=intensities,
        neighborhood_radius=neighborhood_radius,
        min_relative_intensity=min_intensity,
        max_velocity_magnitude=max_velocity_magnitude,
    )
    console.log("Filtered solver velocities: %d points" % len(velocities_2d_solver))

    return velocities_2d_solver


def _nanmean_maps(maps: list[Image]) -> Image:
    stacked = np.stack([m.array for m in maps], axis=0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        mean_array = np.nanmedian(stacked, axis=0)
    return Image(mean_array, limits=maps[0].limits, metadata=maps[0].metadata)


def _parse_transmits(stem: str) -> list[int]:
    match = TX_PATTERN.match(stem)
    if match is None:
        raise ValueError(f"Could not parse transmit range from '{stem}'")
    start, end = int(match.group(1)), int(match.group(2))
    return list(range(start, end + 1))


def _load_time_to_next_transmit(source_file: str | Path) -> np.ndarray | None:
    """Loads the (n_frames, n_tx) transmit timing table from the raw acquisition.

    This gives the real, physical time between transmits so that solver and
    baseline velocities (and therefore strain rates) come out in correct units.
    Only this small dataset is read, not the multi-gigabyte raw RF data.
    """
    source_file = Path(source_file)
    if not source_file.exists():
        console.log(
            f"[yellow]Source file {source_file} not found; "
            "velocities will be computed with dt=1 per transmit (arbitrary units)."
        )
        return None
    with h5py.File(source_file, "r") as f:
        scan = f["scan"] if "scan" in f else f["tracks/track_0/scan"]
        return np.asarray(scan["time_to_next_transmit"])


def _define_mask(grid: np.ndarray, frame: int) -> np.ndarray:
    """Boolean mask that is True for grid points outside the chained boxes."""
    box_endpoints = heart_wall_boxes(frame)
    flat_grid = grid.reshape(-1, grid.shape[-1])
    inside = _points_in_any_box(flat_grid, box_endpoints)
    return ~inside.reshape(grid.shape[:-1])


def _burst_dt(
    time_to_next_transmit: np.ndarray | None, frame_index: int, transmits: list[int]
) -> float:
    if time_to_next_transmit is None:
        return float(len(transmits) - 1)
    gaps = time_to_next_transmit[frame_index, transmits[:-1]]
    return float(gaps.sum())


if __name__ == "__main__":
    main()

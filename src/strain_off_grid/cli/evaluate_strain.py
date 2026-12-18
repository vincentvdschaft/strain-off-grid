"""Compute strain rate maps for the simulated phantoms from a sweep of solutions."""

import argparse
from dataclasses import fields
from pathlib import Path

import numpy as np
from imagelib import Image
from storepari import (
    AxesSettings,
    DimsSettings,
    GridSettings,
    NapariImage,
    ViewerSettings,
    ViewerState,
)

from strain_off_grid import console
from strain_off_grid.phantoms import load_dataclass
from strain_off_grid.strain.evaluate import (
    ORTHOGONAL_AXIS,
    PRINCIPAL_AXIS,
    MapSettings,
    StrainRateMaps,
    compute_strain_maps_multi,
)

DIRECTIONS = {
    0: ("principal", PRINCIPAL_AXIS),
    1: ("orthogonal", ORTHOGONAL_AXIS),
    2: ("vertical", np.array([0.0, 1.0])),
}
CONTRAST_FRACTION = 0.8


def main() -> None:
    args = _parse_arguments()
    paths = sorted(Path(path) for path in args.paths)
    name, direction = DIRECTIONS[args.direction]
    settings = MapSettings(Image.load(paths[0]).limits[1:], args.map_pixel_size)
    maps = compute_strain_maps_multi(paths, settings, direction)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    _save_maps(maps, out_dir / f"strain_maps_{name}.hdf5", phantom_path=paths[0])
    _show_in_napari(maps, out_dir / "viewer_state.hdf5", args.no_show)


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="Solution files, one per frame")
    parser.add_argument(
        "--direction",
        type=int,
        default=0,
        choices=sorted(DIRECTIONS),
        help="0=principal axis, 1=orthogonal axis, 2=vertical",
    )
    parser.add_argument("--map-pixel-size", type=float, default=2e-4)
    parser.add_argument("--no-show", action="store_true", help="Do not open napari")
    parser.add_argument("--out", default="out/", help="Output folder")
    return parser.parse_args()


def _save_maps(maps: StrainRateMaps, path: Path, phantom_path: Path) -> None:
    path.unlink(missing_ok=True)
    for field in fields(maps):
        getattr(maps, field.name).save(
            path, group=f"/{field.name}", append=path.exists()
        )
    load_dataclass(str(phantom_path), group="/custom/phantom").to_hdf5(
        path, group="/phantom"
    )
    console.log(f"Saved strain maps to {path}")


def _show_in_napari(maps: StrainRateMaps, state_path: Path, no_show: bool) -> None:
    limit = CONTRAST_FRACTION * np.nanmax(np.abs(maps.ground_truth.array))
    layers = [
        _strain_layer(getattr(maps, field.name), field.name, limit)
        for field in fields(maps)
    ]
    viewer_state = ViewerState(layers=layers, settings=_viewer_settings(len(layers)))
    viewer_state.to_hdf5(state_path)
    if not no_show:
        viewer_state.run()


def _strain_layer(image: Image, name: str, limit: float) -> NapariImage:
    return NapariImage(
        data=image.array,
        name=f"Strain rate ({name})",
        scale=image.scale,
        translate=image.translate,
        contrast_limits=(-limit, limit),
        colormap="coolwarm",
        colorbar=True,
    )


def _viewer_settings(n_layers: int) -> ViewerSettings:
    return ViewerSettings(
        dims=DimsSettings(ndisplay=2, order=(0, 1), axis_labels=["frame", "z", "x"]),
        axes=AxesSettings(visible=True),
        grid=GridSettings(enabled=True, shape=(1, n_layers), stride=1),
    )

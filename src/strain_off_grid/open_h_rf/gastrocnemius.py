"""Calf muscle recordings with one plane wave, repeated at 500 Hz.

The dataset holds the muscle thickness and the fascicle length over time, tracked by
its authors in the B-mode images. Their rates of change are used as references.
"""

from dataclasses import dataclass, fields
from pathlib import Path

import h5py
import numpy as np
from scipy.signal import butter, sosfiltfilt

from strain_off_grid.open_h_rf.remote import (
    open_remote,
    read_group,
    repeat_transmit,
    save_window,
)

GASTROCNEMIUS_SUBJECTS = ("PAT01", "PAT02", "PAT03", "PAT04", "PAT05")
TRACKING = "metadata/tracking_125fps"
TRACKING_RATE = 125.0
TRACKING_DEPTH_OFFSET_PIXELS = 55  # documented by the authors of the dataset
REFERENCE_CUTOFF_FREQUENCY = 3.0
FIRST_WINDOW_TIME, LAST_WINDOW_TIME = 0.5, 8.5  # tracked reliably until 9 s


@dataclass
class MuscleReference:
    """Tracked muscle shape and deformation at the time of every window.

    Attributes:
        time: Center time of every window in s.
        thickness_strain_rate: Relative rate of change of the thickness in 1/s.
        fascicle_strain_rate: Relative rate of change of the fascicle length in 1/s.
        fascicle_direction: Unit vectors (x, z), shape (n_windows, 2).
        superficial_line: Depth offset and slope of the upper muscle boundary,
            z = offset + slope * x, shape (n_windows, 2).
        deep_line: The same for the lower muscle boundary.
    """

    time: np.ndarray
    thickness_strain_rate: np.ndarray
    fascicle_strain_rate: np.ndarray
    fascicle_direction: np.ndarray
    superficial_line: np.ndarray
    deep_line: np.ndarray

    @classmethod
    def load(cls, path: str | Path) -> "MuscleReference":
        with h5py.File(path, "r") as file:
            group = file["custom/reference"]
            return cls(**{field.name: group[field.name][()] for field in fields(cls)})

    def is_inside_muscle(self, positions: np.ndarray, window: int) -> np.ndarray:
        """Whether (..., 2) positions are between the two muscle boundaries."""
        x, z = positions[..., 0], positions[..., 1]
        upper = np.polynomial.Polynomial(self.superficial_line[window])(x)
        lower = np.polynomial.Polynomial(self.deep_line[window])(x)
        return (z > upper) & (z < lower)


@dataclass
class _PixelGrid:
    x0: float
    z0: float
    dx: float
    dz: float

    def line_to_meters(self, slope_intercept: np.ndarray) -> np.ndarray:
        """Converts row = slope * column + intercept into (offset, slope) in m."""
        slope, intercept = slope_intercept.T
        slope_meters = slope * self.dz / self.dx
        row = intercept + TRACKING_DEPTH_OFFSET_PIXELS
        offset = self.z0 + row * self.dz - slope_meters * self.x0
        return np.stack([offset, slope_meters], axis=-1)


def download_gastrocnemius_windows(
    recording: str, out_path: Path, n_windows: int, n_tx: int = 5
) -> None:
    """Saves short bursts of consecutive transmits, one burst per frame.

    Args:
        recording: Name such as "PAT02_hr1".
        out_path: Where to save the zea file.
        n_windows: Number of bursts, spread evenly over the recording.
        n_tx: Number of consecutive transmits in a burst.
    """
    subject = recording.split("_")[0]
    with open_remote(f"politorino/data/{subject}/{recording}.hdf5") as file:
        scan = read_group(file["tracks/track_0/scan"])
        interval = float(scan["time_to_next_transmit"][0, 0])
        times = np.linspace(FIRST_WINDOW_TIME, LAST_WINDOW_TIME, n_windows)
        starts = np.round(times / interval).astype(int) - n_tx // 2
        raw_data = _read_bursts(file["tracks/track_0/data/raw_data"], starts, n_tx)
        reference = _read_reference(file, (starts + n_tx // 2) * interval)
        probe = read_group(file["probe"])
    scan = repeat_transmit(scan, n_tx)
    scan["time_to_next_transmit"] = np.full((n_windows, n_tx), interval, np.float32)
    save_window(out_path, raw_data, scan, probe, vars(reference))


def _read_bursts(raw_data: h5py.Dataset, starts: np.ndarray, n_tx: int) -> np.ndarray:
    return np.stack([raw_data[start : start + n_tx, 0] for start in starts])


def _read_reference(file: h5py.File, time: np.ndarray) -> MuscleReference:
    tracks = {
        name: file[f"{TRACKING}_{name}/samples"][()].astype(float)
        for name in ("faslen", "thickness", "super_coef", "deep_coef", "x", "y")
    }
    samples = np.round(time * TRACKING_RATE).astype(int)
    grid = _read_pixel_grid(file["tracks/track_0/data/image_das/coordinates"])
    return MuscleReference(
        time=time,
        thickness_strain_rate=_relative_rate(tracks["thickness"])[samples],
        fascicle_strain_rate=_relative_rate(tracks["faslen"])[samples],
        fascicle_direction=_fascicle_direction(tracks["x"], tracks["y"], grid)[samples],
        superficial_line=grid.line_to_meters(tracks["super_coef"][samples]),
        deep_line=grid.line_to_meters(tracks["deep_coef"][samples]),
    )


def _read_pixel_grid(coordinates: h5py.Dataset) -> _PixelGrid:
    first, last = coordinates[0, 0, 0], coordinates[0, -1, -1]
    _, n_rows, n_columns, _ = coordinates.shape
    return _PixelGrid(
        x0=float(first[0]),
        z0=float(first[2]),
        dx=float(last[0] - first[0]) / (n_columns - 1),
        dz=float(last[2] - first[2]) / (n_rows - 1),
    )


def _relative_rate(length: np.ndarray) -> np.ndarray:
    """Rate of change of the logarithm of a length, after a low-pass filter."""
    return np.gradient(_low_pass(np.log(length)), 1 / TRACKING_RATE)


def _low_pass(signal: np.ndarray) -> np.ndarray:
    sections = butter(2, REFERENCE_CUTOFF_FREQUENCY, fs=TRACKING_RATE, output="sos")
    return sosfiltfilt(sections, signal, axis=0)


def _fascicle_direction(
    columns: np.ndarray, rows: np.ndarray, grid: _PixelGrid
) -> np.ndarray:
    """Mean direction of the tracked fascicle segments, pointing to positive x."""
    x = (columns[..., 1] - columns[..., 0]) * grid.dx
    z = (rows[..., 1] - rows[..., 0]) * grid.dz
    sign = np.where(x < 0, -1.0, 1.0)
    direction = _low_pass(np.stack([np.mean(sign * x, -1), np.mean(sign * z, -1)], -1))
    return direction / np.linalg.norm(direction, axis=-1, keepdims=True)

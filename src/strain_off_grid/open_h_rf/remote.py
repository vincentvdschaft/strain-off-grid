"""Read parts of the large Open-H-RF files without downloading them whole."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import zea
from huggingface_hub import HfFileSystem

REPOSITORY = "datasets/nvidia/Open-H-RF"
BLOCK_SIZE = 2**20
PER_TRANSMIT_KEYS = (
    "azimuth_angles",
    "focus_distances",
    "initial_times",
    "polar_angles",
    "t0_delays",
    "transmit_origins",
    "tx_apodizations",
    "waveforms_one_way",
    "waveforms_two_way",
)


@contextmanager
def open_remote(path: str) -> Iterator[h5py.File]:
    """Opens a file of the dataset. Uses the HF_TOKEN environment variable."""
    remote_path = f"{REPOSITORY}/{path}"
    with HfFileSystem().open(remote_path, block_size=BLOCK_SIZE) as stream:
        with h5py.File(stream, "r") as file:
            yield file


def read_group(group: h5py.Group) -> dict:
    """Reads the numeric and string datasets directly inside a group."""
    return {
        key: _decode(item[()])
        for key, item in group.items()
        if isinstance(item, h5py.Dataset)
    }


def _decode(value):
    return value.decode() if isinstance(value, bytes) else value


def repeat_transmit(scan: dict, n_tx: int) -> dict:
    """Describes ``n_tx`` repetitions of the only transmit in ``scan``."""
    repeated = {key: np.repeat(scan[key], n_tx, axis=0) for key in PER_TRANSMIT_KEYS}
    return {**scan, **repeated}


def save_window(
    path: Path, raw_data: np.ndarray, scan: dict, probe: dict, custom: dict
) -> None:
    """Saves the channel data as a zea file with extra arrays in /custom/reference."""
    path.parent.mkdir(parents=True, exist_ok=True)
    zea.File.create(
        path,
        data={"raw_data": raw_data},
        scan=scan,
        probe=probe,
        metadata={"credit": "Open-H-RF, https://huggingface.co/datasets/nvidia/Open-H-RF"},
        overwrite=True,
        ignore_warnings=True,
    )
    with h5py.File(path, "a") as file:
        for key, value in custom.items():
            file.create_dataset(f"custom/reference/{key}", data=value)

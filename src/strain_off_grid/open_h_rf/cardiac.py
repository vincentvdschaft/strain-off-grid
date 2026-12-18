"""Cardiac recordings with 80 diverging waves per frame, at 33 frames per second.

The same transmit repeats only once per frame. The short interval between transmits
with neighboring angles is used for the solver, and the full frames as reference.
"""

from pathlib import Path

import numpy as np

from strain_off_grid.open_h_rf.remote import open_remote, read_group, save_window

CARDIAC_SUBJECTS = tuple(f"subject-{number:03d}" for number in range(1, 13))
DIVERGING_TRACK = "tracks/track_5"


def download_cardiac_window(subject: str, out_path: Path, middle_frame: int) -> None:
    """Saves a frame together with the frame before and after it."""
    frames = slice(middle_frame - 1, middle_frame + 2)
    with open_remote(f"tue-cardiac/data/{subject}.hdf5") as file:
        track = file[DIVERGING_TRACK]
        raw_data = track["data/raw_data"][frames]
        scan = read_group(track["scan"])
        probe = read_group(file["probe"])
    scan["time_to_next_transmit"] = scan["time_to_next_transmit"][frames]
    reference = {"middle_frame": np.array(middle_frame)}
    save_window(out_path, raw_data, scan, probe, reference)

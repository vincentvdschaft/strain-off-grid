"""Download one transmit from a zea file and regroup consecutive frames of it.

Every output frame holds `N_TX_PER_FRAME` transmits. Each of them is transmit
`SELECTED_TRANSMIT` of a consecutive source frame, so output frame `i`, transmit `j`
is source frame `FIRST_SOURCE_FRAME + i * N_TX_PER_FRAME + j`.
"""

from pathlib import Path

import hdf5plugin  # noqa: F401
import numpy as np
import zea

SOURCE_PATH = "hf://nvidia/Open-H-RF/waterloo-carotid/data/Acq1.hdf5"
OUTPUT_PATH = Path("combined.hdf5")
SELECTED_TRANSMIT = 0
N_TX_PER_FRAME = 5
FIRST_SOURCE_FRAME = 0
N_OUTPUT_FRAMES = 9

PER_TRANSMIT_FIELDS = (
    "center_frequency",
    "demodulation_frequency",
    "initial_times",
    "t0_delays",
    "tx_apodizations",
    "focus_distances",
    "transmit_origins",
    "polar_angles",
    "azimuth_angles",
    "waveforms_one_way",
    "waveforms_two_way",
)


def repeat_selected_transmit(
    value: np.ndarray, selected_transmit: int, n_tx: int
) -> np.ndarray:
    """Take one transmit from a per-transmit field and repeat it `n_tx` times.

    Args:
        value: Field with the transmit axis first, or a scalar.
        selected_transmit: Index of the transmit to keep.
        n_tx: Number of copies along the new transmit axis.

    Returns:
        The repeated field, or the scalar unchanged.
    """
    value = np.asarray(value)
    if value.ndim == 0:
        return value
    return np.repeat(value[selected_transmit : selected_transmit + 1], n_tx, axis=0)


def transmit_times(
    time_to_next_transmit: np.ndarray, n_frames: int, n_tx: int
) -> np.ndarray:
    """Compute the start time of every source transmit.

    Args:
        time_to_next_transmit: `(n_frames, n_tx)` or flat `(n_frames * n_tx - 1,)` intervals.
        n_frames: Number of source frames.
        n_tx: Number of transmits per source frame.

    Returns:
        Start times with shape `(n_frames, n_tx)`, relative to the first transmit.
    """
    intervals = np.asarray(time_to_next_transmit, dtype=np.float64).reshape(-1)
    intervals = intervals[: n_frames * n_tx - 1]
    times = np.concatenate([[0.0], np.cumsum(intervals)])
    return times.reshape(n_frames, n_tx)


def combined_time_to_next_transmit(
    times: np.ndarray, source_frames: range, selected_transmit: int
) -> np.ndarray:
    """Compute intervals between consecutive uses of the selected transmit.

    The last interval uses the next source frame when it exists, otherwise it
    repeats the previous interval.

    Args:
        times: Source transmit start times with shape `(n_frames, n_tx)`.
        source_frames: Source frames that end up in the output.
        selected_transmit: Index of the transmit to keep.

    Returns:
        Flat intervals, one per output transmit.
    """
    selected_times = times[:, selected_transmit]
    last_index = min(source_frames.stop + 1, len(selected_times))
    intervals = np.diff(selected_times[source_frames.start : last_index])
    if len(intervals) == len(source_frames):
        return intervals
    return np.append(intervals, intervals[-1])


def combine_scan(
    scan: dict, source_frames: range, n_source_frames: int, n_source_tx: int
) -> dict:
    """Adapt scan parameters to the selected transmit and the new frame layout.

    Args:
        scan: Scan parameters as returned by `Parameters.to_scan_dict`.
        source_frames: Source frames that end up in the output.
        n_source_frames: Number of frames in the source file.
        n_source_tx: Number of transmits per frame in the source file.

    Returns:
        The adapted scan dict.
    """
    for field in PER_TRANSMIT_FIELDS:
        if scan.get(field) is None:
            continue
        scan[field] = repeat_selected_transmit(
            scan[field], SELECTED_TRANSMIT, N_TX_PER_FRAME
        )

    if scan.get("time_to_next_transmit") is None:
        return scan
    times = transmit_times(scan["time_to_next_transmit"], n_source_frames, n_source_tx)
    intervals = combined_time_to_next_transmit(times, source_frames, SELECTED_TRANSMIT)
    scan["time_to_next_transmit"] = intervals.reshape(-1, N_TX_PER_FRAME).astype(
        np.float32
    )
    return scan


def combine_raw_data(raw_data: np.ndarray) -> np.ndarray:
    """Group single-transmit source frames into frames of `N_TX_PER_FRAME` transmits.

    Args:
        raw_data: Selected transmit data with shape `(n_source_frames, n_ax, n_el, n_ch)`.

    Returns:
        Data with shape `(n_output_frames, N_TX_PER_FRAME, n_ax, n_el, n_ch)`.
    """
    return raw_data.reshape(-1, N_TX_PER_FRAME, *raw_data.shape[1:])


def download_combined_file(source_path: str, output_path: Path) -> None:
    """Stream the selected transmit, regroup it into frames and write a new zea file.

    Args:
        source_path: Local or `hf://` path to a zea file.
        output_path: Where to write the combined file.
    """
    n_source_frames_used = N_OUTPUT_FRAMES * N_TX_PER_FRAME
    source_frames = range(FIRST_SOURCE_FRAME, FIRST_SOURCE_FRAME + n_source_frames_used)

    with zea.File(source_path) as file:
        n_source_frames, n_source_tx = file.n_frames, file.n_tx
        if source_frames.stop > n_source_frames:
            raise ValueError(
                f"Need {source_frames.stop} source frames, file has {n_source_frames}."
            )
        raw_data = file.data.raw_data[
            source_frames.start : source_frames.stop, SELECTED_TRANSMIT
        ]
        parameters = file.load_parameters()

    scan = combine_scan(
        parameters.to_scan_dict(), source_frames, n_source_frames, n_source_tx
    )
    zea.File.create(
        output_path,
        data={"raw_data": combine_raw_data(raw_data)},
        scan=scan,
        probe=parameters.to_probe_dict() or None,
        description=(
            f"Transmit {SELECTED_TRANSMIT} of frames {source_frames.start}-{source_frames.stop} "
            f"of {source_path}, {N_TX_PER_FRAME} consecutive frames per output frame"
        ),
        overwrite=True,
    )


if __name__ == "__main__":
    download_combined_file(SOURCE_PATH, OUTPUT_PATH)
    zea.File(OUTPUT_PATH).summary()

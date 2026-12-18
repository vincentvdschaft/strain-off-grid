"""Download a subset of frames from a Hugging Face zea file and save it locally."""

from pathlib import Path

import numpy as np
import zea

SOURCE_PATH = "hf://nvidia/Open-H-RF/waterloo-carotid/data/Acq1.hdf5"
OUTPUT_PATH = Path("partial.hdf5")
FRAME_SLICE = slice(None)
FRAME_SLICE = slice(0, 9)


def slice_frame_dependent_scan_fields(scan: dict, frame_slice: slice) -> dict:
    """Keep only the selected frames in scan fields that have an n_frames axis.

    Args:
        scan: Scan parameters as returned by `Parameters.to_scan_dict`.
        frame_slice: Frames to keep.

    Returns:
        The scan dict with frame-dependent fields sliced.
    """
    time_to_next_transmit = scan.get("time_to_next_transmit")
    if time_to_next_transmit is None:
        return scan
    scan["time_to_next_transmit"] = np.asarray(time_to_next_transmit)[frame_slice]
    return scan


def download_partial_file(
    source_path: str, output_path: Path, frame_slice: slice
) -> None:
    """Stream the selected frames of `raw_data` and write them to a new zea file.

    Args:
        source_path: Local or `hf://` path to a zea file.
        output_path: Where to write the partial file.
        frame_slice: Frames to download.
    """
    with zea.File(source_path) as file:
        raw_data = file.data.raw_data[frame_slice]
        parameters = file.load_parameters()

    scan = slice_frame_dependent_scan_fields(parameters.to_scan_dict(), frame_slice)
    zea.File.create(
        output_path,
        data={"raw_data": raw_data},
        scan=scan,
        probe=parameters.to_probe_dict() or None,
        description=f"Frames {frame_slice.start}-{frame_slice.stop} of {source_path}",
        overwrite=True,
    )


if __name__ == "__main__":
    download_partial_file(SOURCE_PATH, OUTPUT_PATH, FRAME_SLICE)
    zea.File(OUTPUT_PATH).summary()

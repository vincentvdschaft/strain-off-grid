import numpy as np
from imagelib import Image
from zea.tracking import BlockMatchingTracker

from strain_off_grid.dimconvert import reduce_3d_to_2d
from strain_off_grid.velocities import Velocities2D

# Normalized cross-correlation and a search radius of 21 pixels, as the conference
# paper describes, give larger errors than these settings on both phantoms.
DEFAULT_SEARCH_RANGE = 10
DEFAULT_METRIC = "ssd"


def get_baseline_tracking_positions(
    image0: Image,
    image1: Image,
    positions0: np.ndarray,
    dt: float,
    block_size: tuple[int, int] = (5, 5),
    search_range: int = DEFAULT_SEARCH_RANGE,
    metric: str = DEFAULT_METRIC,
) -> np.ndarray:
    positions0 = reduce_3d_to_2d(positions0)

    tracker = BlockMatchingTracker(
        extent=image0.extent,
        block_size=block_size,
        search_range=search_range,
        metric=metric,
    )

    return tracker.track(
        prev_frame=image0.array,
        next_frame=image1.array,
        points=positions0,
    )


def get_baseline_tracking_velocities(
    image0: Image,
    image1: Image,
    positions0: np.ndarray,
    dt: float,
    block_size: tuple[int, int] = (5, 5),
    search_range: int = DEFAULT_SEARCH_RANGE,
    metric: str = DEFAULT_METRIC,
) -> Velocities2D:
    positions1 = get_baseline_tracking_positions(
        image0=image0,
        image1=image1,
        positions0=positions0,
        dt=dt,
        block_size=block_size,
        search_range=search_range,
        metric=metric,
    )

    return Velocities2D(
        positions=positions0,
        velocities=(positions1 - positions0) / dt,
    )

"""Scatterer positions and amplitudes of the phantoms."""

import numpy as np

from strain_off_grid.phantoms import DynamicPhantom

BRIGHT_FRACTION = 0.2
EDGE_GAIN = 2.0


def sample_scatterers(
    phantom: DynamicPhantom, n_scatterers: int, edge_width: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Samples speckle scatterers, a fraction of bright ones, and bright edges.

    Args:
        phantom: Phantom to fill with scatterers.
        n_scatterers: Number of scatterers.
        edge_width: Width in m over which the amplitude increases towards the
            phantom boundary. No bright edges when None.

    Returns:
        Positions at time 0 of shape (n_scatterers, 3) and amplitudes of shape
        (n_scatterers,).
    """
    positions = phantom.sample_points(n_scatterers)
    amplitudes = _brighten_some(np.random.rayleigh(scale=2.0, size=len(positions)))
    if edge_width is None:
        return positions, amplitudes
    distances = phantom.distances_to_edge(positions, 0.0)
    return positions, amplitudes * _edge_gain(distances, edge_width)


def _brighten_some(amplitudes: np.ndarray) -> np.ndarray:
    n_bright = int(BRIGHT_FRACTION * len(amplitudes))
    bright = np.random.choice(len(amplitudes), size=n_bright, replace=False)
    amplitudes[bright] = (amplitudes[bright] + 1.0) * 5.0
    return amplitudes


def _edge_gain(distances: np.ndarray, edge_width: float) -> np.ndarray:
    return 1.0 + EDGE_GAIN * np.exp(-np.square(distances / edge_width))

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial.distance import cdist

from strain_off_grid.velocities import Velocities2D

DEFAULT_KERNEL_SIZE = 6e-3
CUTOFF_IN_KERNEL_SIZES = 3.0
MIN_POINTS_IN_FIT = 6
N_FIT_ITERATIONS = 8
MEDIAN_TO_STANDARD_DEVIATION = 1.48
SMALLEST_RESIDUAL_SCALE = 1e-9
SMALLEST_RELATIVE_DETERMINANT = 1e-6
TARGETS_PER_CHUNK = 256


def compute_strain_rate_map(
    velocities: Velocities2D,
    directions: np.ndarray,
    target_grid: np.ndarray,
    kernel_size: float = DEFAULT_KERNEL_SIZE,
) -> np.ndarray:
    """Compute a directional strain rate map from scattered velocity vectors.

    Fits a linear velocity field around every grid point. Points further away count
    less, and so do points that deviate strongly from the fit (Huber weights).

    Args:
        velocities: Source positions (M, xy) and velocities (M, xy).
        directions: Direction(s) to project onto, shape (2,) or (N, xy).
        target_grid: Positions to evaluate the map at, shape (..., xy).
        kernel_size: Standard deviation of the gaussian distance weights.

    Returns:
        strain_rate_map: Normal strain rate per grid point, shape (...,). NaN where
            fewer than 6 points are nearby or where they lie on one line.
    """
    targets = target_grid.reshape(-1, 2)
    strain_rates = fit_strain_rates(velocities, targets, kernel_size)
    directions = np.broadcast_to(directions, targets.shape)
    return project_strain_rates(strain_rates, directions).reshape(
        target_grid.shape[:-1]
    )


def fit_strain_rates(
    velocities: Velocities2D, targets: np.ndarray, kernel_size: float
) -> np.ndarray:
    """Strain rate tensors at the (N, 2) targets, shape (N, 2, 2)."""
    if len(velocities.positions) < MIN_POINTS_IN_FIT:
        return np.full((len(targets), 2, 2), np.nan)
    n_chunks = max(1, len(targets) // TARGETS_PER_CHUNK)

    def fit_chunk(chunk: np.ndarray) -> np.ndarray:
        return _fit_velocity_gradients(velocities, chunk, kernel_size)

    with ThreadPoolExecutor(os.cpu_count()) as executor:
        gradients = list(executor.map(fit_chunk, np.array_split(targets, n_chunks)))
    return _symmetric_part(np.concatenate(gradients))


def _symmetric_part(tensors: np.ndarray) -> np.ndarray:
    return 0.5 * (tensors + np.swapaxes(tensors, -1, -2))


@np.errstate(invalid="ignore")
def _fit_velocity_gradients(
    velocities: Velocities2D, targets: np.ndarray, kernel_size: float
) -> np.ndarray:
    """Robust velocity gradients at every target, shape (n_targets, 2, 2)."""
    distances = cdist(targets, velocities.positions)
    is_near = distances < CUTOFF_IN_KERNEL_SIZES * kernel_size
    distance_weights = np.exp(-0.5 * (distances / kernel_size) ** 2) * is_near
    weights = distance_weights
    for _ in range(N_FIT_ITERATIONS):
        gradients, residuals = _weighted_linear_fit(velocities, weights)
        weights = distance_weights * _huber_weights(residuals, is_near)
    gradients[is_near.sum(axis=1) < MIN_POINTS_IN_FIT] = np.nan
    return gradients


def _weighted_linear_fit(
    velocities: Velocities2D, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fits one linear velocity field for every row of weights.

    Returns:
        gradients: d velocity_j / d position_i, shape (n_fits, 2, 2).
        residuals: Distance of every velocity to the fit, shape (n_fits, n_points).
    """
    positions, vectors = velocities.positions, velocities.velocities
    weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-300)
    mean_position, mean_velocity = weights @ positions, weights @ vectors
    covariance = _weighted_covariance(weights, positions, positions)
    cross_covariance = _weighted_covariance(weights, positions, vectors)
    gradients = _solve_or_nan(covariance, cross_covariance)
    offsets = mean_velocity - np.einsum("ni,nij->nj", mean_position, gradients)
    predicted = offsets[:, None] + positions @ gradients
    return gradients, np.linalg.norm(vectors - predicted, axis=-1)


def _weighted_covariance(
    weights: np.ndarray, first: np.ndarray, second: np.ndarray
) -> np.ndarray:
    """Covariance of two (n_points, 2) arrays per row of weights, shape (n, 2, 2)."""
    products = np.einsum("mi,mj->mij", first, second).reshape(-1, 4)
    mean_of_products = (weights @ products).reshape(-1, 2, 2)
    product_of_means = np.einsum("ni,nj->nij", weights @ first, weights @ second)
    return mean_of_products - product_of_means


def _solve_or_nan(covariance: np.ndarray, cross_covariance: np.ndarray) -> np.ndarray:
    """Solves for the gradients, with NaN where the points lie on one line."""
    size = np.trace(covariance, axis1=1, axis2=2) ** 2
    is_solvable = np.linalg.det(covariance) > SMALLEST_RELATIVE_DETERMINANT * size
    gradients = np.full_like(cross_covariance, np.nan)
    gradients[is_solvable] = np.linalg.solve(
        covariance[is_solvable], cross_covariance[is_solvable]
    )
    return gradients


def _huber_weights(residuals: np.ndarray, is_near: np.ndarray) -> np.ndarray:
    """Weight 1 for residuals within the typical size, decreasing beyond it."""
    scale = MEDIAN_TO_STANDARD_DEVIATION * _median_of_selected(residuals, is_near)
    scale = scale[:, None] + SMALLEST_RESIDUAL_SCALE
    return np.minimum(1.0, scale / np.maximum(residuals, SMALLEST_RESIDUAL_SCALE))


def _median_of_selected(values: np.ndarray, is_selected: np.ndarray) -> np.ndarray:
    """Median of the selected values in every row, infinite for rows without any."""
    ordered = np.sort(np.where(is_selected, values, np.inf), axis=1)
    last = np.maximum(is_selected.sum(axis=1) - 1, 0)
    rows = np.arange(len(values))
    return 0.5 * (ordered[rows, last // 2] + ordered[rows, (last + 1) // 2])


def project_strain_rates(
    strain_rates: np.ndarray, directions: np.ndarray
) -> np.ndarray:
    """Project strain rate tensors onto directions to get normal strain rates.

    Args:
        strain_rates: Strain rate tensors, shape (M, 2, 2).
        directions: Direction vectors, shape (M, 2). Need not be normalized.

    Returns:
        strain_rates_along_directions: Normal strain rate per point, shape (M,).
    """
    _check_array_is_n_by_2(directions, "directions")
    normals = _normalize_rows(np.asarray(directions, dtype=float))
    return np.einsum("mi,mij,mj->m", normals, strain_rates, normals)


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / norms


def _check_array_is_n_by_2(arr: np.ndarray, name: str) -> None:
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{name} must be a 2D array of shape (N, 2), got {arr.shape}")

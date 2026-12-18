"""Prior that lets neighboring scatterers follow a locally linear motion."""

import dataclasses

import jax.numpy as jnp
import numpy as np
from scipy.spatial.distance import cdist

from strain_off_grid.solver.datatypes import ParamsType, StaticVars
from strain_off_grid.solver.datatypes.config import SolverConfig

CUTOFF_IN_RADII = 3.0
RELATIVE_REGULARIZATION = 1e-9


def add_motion_prior(
    static_vars: StaticVars, opt_vars: ParamsType, config: SolverConfig
) -> StaticVars:
    """Prepares the motion prior for the current scatterers and their neighbors."""
    if config.motion_smoothness_weight == 0.0:
        return static_vars
    positions = np.asarray(opt_vars.scat_pos.data[:, 0], dtype=np.float64)
    matrix = local_linear_residual_matrix(positions, config.motion_smoothness_radius)
    matrix = np.sqrt(config.motion_smoothness_weight) * matrix
    return dataclasses.replace(
        static_vars, motion_residual_matrix=jnp.asarray(matrix, dtype=jnp.float32)
    )


def motion_smoothness_loss(opt_vars: ParamsType, static_vars: StaticVars):
    """Squared deviation of every displacement from a linear fit to its neighbors.

    A linear fit leaves uniform strain and rotation unpenalized.
    """
    if static_vars.motion_residual_matrix is None:
        return 0.0
    positions = opt_vars.scat_pos.data / static_vars.wavelength
    displacements = positions[:, -1] - positions[:, 0]
    return jnp.sum(jnp.square(static_vars.motion_residual_matrix @ displacements))


def local_linear_residual_matrix(positions: np.ndarray, radius: float) -> np.ndarray:
    """Matrix that subtracts from each value a linear fit to the values around it.

    Args:
        positions: Scatterer positions of shape (n_scat, 2).
        radius: Standard deviation of the gaussian distance weights in m.

    Returns:
        Matrix of shape (n_scat, n_scat).
    """
    weights = _neighbor_weights(positions, radius)
    offsets = (positions[None] - positions[:, None]) / radius
    design = np.concatenate([np.ones_like(offsets[..., :1]), offsets], axis=-1)
    weighted_design = weights[..., None] * design
    normal_matrices = np.einsum("ijk,ijl->ikl", weighted_design, design)
    size = np.trace(normal_matrices, axis1=1, axis2=2)[:, None, None]
    normal_matrices += RELATIVE_REGULARIZATION * size * np.eye(3)
    value_at_center = np.linalg.inv(normal_matrices)[:, 0]
    linear_fit = np.einsum("ijk,ik->ij", weighted_design, value_at_center)
    return np.eye(len(positions)) - linear_fit


def _neighbor_weights(positions: np.ndarray, radius: float) -> np.ndarray:
    distances = cdist(positions, positions) / radius
    return np.exp(-0.5 * distances**2) * (distances < CUTOFF_IN_RADII)

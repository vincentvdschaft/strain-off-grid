import numpy as np

from strain_off_grid.solver.motion_prior import local_linear_residual_matrix

RADIUS = 6e-3


def _random_positions() -> np.ndarray:
    return np.random.default_rng(0).uniform(-10e-3, 10e-3, (200, 2))


def test_uniform_strain_and_rotation_are_not_penalized():
    positions = _random_positions()
    gradient = np.array([[0.5, -2.0], [1.0, -0.3]])
    displacements = positions @ gradient + np.array([1e-3, 2e-3])
    residuals = local_linear_residual_matrix(positions, RADIUS) @ displacements
    np.testing.assert_allclose(residuals, 0.0, atol=1e-9)


def test_one_deviating_scatterer_is_penalized():
    displacements = np.zeros((200, 2))
    displacements[0, 0] = 1.0
    matrix = local_linear_residual_matrix(_random_positions(), RADIUS)
    assert 0.9 < np.linalg.norm(matrix @ displacements) < 1.1


def test_isolated_scatterer_is_free_to_move():
    positions = np.array([[0.0, 0.0], [1.0, 0.0]])
    matrix = local_linear_residual_matrix(positions, RADIUS)
    np.testing.assert_allclose(matrix, 0.0, atol=1e-6)

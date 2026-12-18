import numpy as np

from strain_off_grid.open_h_rf.agreement import agreement
from strain_off_grid.open_h_rf.burst import median_strain_rate
from strain_off_grid.strain.strain_curves import smooth_periodic_curve
from strain_off_grid.velocities import Velocities2D


def test_periodic_smoothing_keeps_a_constant_curve():
    np.testing.assert_allclose(smooth_periodic_curve(np.ones(10)), 1.0)


def test_strain_rate_of_a_linear_velocity_field():
    positions = np.random.default_rng(0).uniform(-10e-3, 10e-3, (300, 2))
    velocities = Velocities2D(positions, positions * np.array([-0.5, 2.0]))
    grid = np.zeros((1, 2))
    assert np.isclose(median_strain_rate(velocities, np.array([0.0, 1.0]), grid), 2.0)
    assert np.isclose(median_strain_rate(velocities, np.array([1.0, 0.0]), grid), -0.5)


def test_agreement_ignores_missing_values():
    result = agreement([1.0, 2.0, np.nan, 4.0], [0.0, 1.0, 2.0, 3.0])
    assert result["n"] == 3
    assert np.isclose(result["bias"], 1.0)
    assert np.isclose(result["correlation"], 1.0)

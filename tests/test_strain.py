import numpy as np

from strain_off_grid.open_h_rf.agreement import agreement
from strain_off_grid.open_h_rf.burst import median_strain_rate
from strain_off_grid.strain.evaluate import _filter_solver_velocities_harmonic
from strain_off_grid.strain.strain_curves import smooth_periodic_curve
from strain_off_grid.strain.strain_rate_map import compute_strain_rate_map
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


def test_one_very_bright_scatterer_does_not_remove_distant_ones():
    positions = np.array([[0.0, 0.0], [1e-3, 0.0], [50e-3, 0.0], [51e-3, 0.0]])
    velocities = Velocities2D(positions, np.zeros((4, 2)))
    kept = _filter_solver_velocities_harmonic(
        velocities, np.array([1.0, 0.01, 0.02, 0.01]), neighborhood_radius=5e-3
    )
    np.testing.assert_allclose(kept.positions, positions[[0, 2, 3]])


def _linear_velocity_field(n_points: int = 300) -> Velocities2D:
    positions = np.random.default_rng(0).uniform(-10e-3, 10e-3, (n_points, 2))
    return Velocities2D(positions, positions * np.array([-0.5, 2.0]))


def test_outliers_barely_change_the_strain_rate():
    velocities = _linear_velocity_field()
    velocities.velocities[::10] += np.array([0.08, 0.0])
    strain_rate = compute_strain_rate_map(velocities, [1.0, 0.0], np.zeros((1, 2)))
    np.testing.assert_allclose(strain_rate, -0.5, atol=0.05)


def test_strain_rate_is_missing_without_enough_points():
    x_axis = np.linspace(-5e-3, 5e-3, 20)
    on_one_line = np.stack([x_axis, np.zeros(20)], axis=-1)
    for positions in (np.zeros((0, 2)), on_one_line[:5], on_one_line):
        velocities = Velocities2D(positions, np.ones_like(positions))
        strain_rate = compute_strain_rate_map(velocities, [1.0, 0.0], np.zeros((1, 2)))
        assert np.isnan(strain_rate).all()

import numpy as np
import pytest

from strain_off_grid import ShortAxisPhantom


@pytest.fixture
def ring() -> ShortAxisPhantom:
    return ShortAxisPhantom(
        b=np.array([0.0, 0.0, 40e-3]),
        inner_diameter_min=30e-3,
        inner_diameter_max=40e-3,
        outer_diameter_min=40.5e-3,
        outer_diameter_max=50e-3,
        thickness_variation=0.0,
        torsion_amplitude=np.deg2rad(12.0),
    )


@pytest.mark.parametrize("time", [0.0, 0.1, 0.25, 0.5, 0.75])
def test_points_sampled_at_a_time_are_inside_the_phantom(ring, time):
    points = ring.sample_points_at_time(500, time)
    assert ring.points_in_phantom(points, time).mean() > 0.99


def test_edge_distance_is_relative_to_the_ring_center(ring):
    distances = ring.distances_to_edge(ring.sample_points(2000), 0.0)
    wall_thickness = 22.625e-3 - 17.5e-3
    assert distances.min() >= 0.0
    assert distances.max() <= wall_thickness / 2 + 1e-4


def test_principal_axis_of_the_ring_is_tangential(ring):
    right_of_center = np.array([[20e-3, 0.0, 40e-3]])
    np.testing.assert_allclose(
        np.abs(ring.principal_axis(right_of_center)), [[0.0, 1.0]], atol=1e-6
    )

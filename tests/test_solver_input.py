from types import SimpleNamespace

import numpy as np

from strain_off_grid.solver.initialize import (
    _repeat_parameters_per_frame,
    _times_to_peak,
)

PER_TRANSMIT_KEYS = (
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


class _Parameters(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def test_parameters_are_ordered_as_frames_then_transmits():
    parameters = _Parameters({key: np.arange(3) for key in PER_TRANSMIT_KEYS}, n_tx=3)
    repeated = _repeat_parameters_per_frame(parameters, n_frames=2)
    np.testing.assert_array_equal(repeated.polar_angles, [0, 1, 2, 0, 1, 2])


def test_time_to_peak_comes_from_the_waveform():
    time = np.arange(400) / 250e6
    pulse = np.exp(-(((time - 0.6e-6) / 0.2e-6) ** 2)) * np.cos(2e6 * np.pi * 4 * time)
    parameters = SimpleNamespace(
        n_tx=1, waveforms_two_way=pulse[None].astype(np.float32), center_frequency=4e6
    )
    assert abs(_times_to_peak(parameters, None)[0] - 0.6e-6) < 0.05e-6
    np.testing.assert_allclose(_times_to_peak(parameters, 1e-6), [1e-6])

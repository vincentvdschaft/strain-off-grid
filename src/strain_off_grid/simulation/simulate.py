"""Simulate channel data of a moving phantom with field_jax."""

import numpy as np
from field_jax.zea_interface import SimulatedAcquisition, simulate_acquisition
from rich.progress import track

from strain_off_grid.phantoms import DynamicPhantom
from strain_off_grid.simulation.acquisition import (
    AcquisitionSettings,
    build_parameters,
    simulation_options,
    time_gain_compensation,
)


def transmit_times(
    n_frames: int, n_tx: int, frame_rate: float, pulse_repetition_frequency: float
) -> np.ndarray:
    """Start time of every transmit, shape (n_frames, n_tx)."""
    frame_times = np.arange(n_frames) / frame_rate
    return frame_times[:, None] + np.arange(n_tx) / pulse_repetition_frequency


def time_to_next_transmit(times: np.ndarray, frame_rate: float) -> np.ndarray:
    """Interval after every transmit, shape (n_frames, n_tx)."""
    end_of_acquisition = len(times) / frame_rate
    intervals = np.diff(np.append(times.ravel(), end_of_acquisition))
    return intervals.reshape(times.shape).astype(np.float32)


def simulate_phantom_acquisition(
    phantom: DynamicPhantom,
    positions: np.ndarray,
    amplitudes: np.ndarray,
    times: np.ndarray,
    settings: AcquisitionSettings,
) -> SimulatedAcquisition:
    """Simulates the channel data, moving the scatterers between transmits.

    Args:
        phantom: Phantom that moves the scatterers.
        positions: Scatterer positions at time 0, shape (n_scatterers, 3).
        amplitudes: Scatterer amplitudes, shape (n_scatterers,).
        times: Start time of every transmit, shape (n_frames, n_tx).
        settings: The acquisition to simulate.

    Returns:
        Time gain compensated channel data with a maximum of 1, and its parameters.
    """
    frames = [
        _simulate_frame(phantom, positions, amplitudes, frame_times, settings)
        for frame_times in track(times, description="Simulating frames")
    ]
    gain = time_gain_compensation(settings)
    raw_data = np.concatenate([frame.raw_data for frame in frames])
    raw_data = raw_data * gain[:, None, None]
    raw_data = raw_data / np.abs(raw_data).max()
    parameters = frames[0].parameters
    parameters["tgc_gain_curve"] = gain
    return SimulatedAcquisition(raw_data=raw_data, parameters=parameters)


def _simulate_frame(phantom, positions, amplitudes, frame_times, settings):
    moved = np.stack([phantom.translate_to_time(positions, t) for t in frame_times])
    repeated_amplitudes = np.broadcast_to(amplitudes, moved.shape[:-1])
    return simulate_acquisition(
        build_parameters(settings),
        moved[None],
        repeated_amplitudes[None],
        simulation_options(settings),
    )

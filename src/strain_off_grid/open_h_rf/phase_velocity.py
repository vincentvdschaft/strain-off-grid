"""Axial velocity from the phase of repeated transmits (Kasai autocorrelation)."""

from pathlib import Path

import numpy as np
import zea
from imagelib import Image
from scipy.ndimage import map_coordinates, uniform_filter

from strain_off_grid.solver.initialize import beamform_all_frames, preprocess_rf_data
from strain_off_grid.velocities import Velocities2D

AVERAGING_SIZE = 1e-3


def load_axial_velocity_image(
    path: str | Path, frame: int, target_region: list[float], f_number: float = 1.0
) -> Image:
    """Axial velocity in m/s, positive away from the probe, averaged over a burst."""
    with zea.File(path) as file:
        raw_data = file.data.raw_data[frame : frame + 1]
        parameters = file.load_parameters()
        interval = float(file.scan.time_to_next_transmit[frame, 0])
    data, parameters = preprocess_rf_data(raw_data, parameters, harmonic=True)
    images = beamform_all_frames(
        data[0],
        parameters,
        target_region,
        f_number=f_number,
        enable_pfield=False,
        beamformer="delay_and_sum",
    )
    wavelength = float(parameters.sound_speed) / mean_frequency(data, parameters)
    return axial_velocity_from_phase(images, interval, wavelength)


def mean_frequency(data: np.ndarray, parameters: zea.Parameters) -> float:
    """Power-weighted mean frequency of baseband data (..., n_ax, n_el, 2) in Hz.

    Attenuation and the transducer shift it below the demodulation frequency, which
    would otherwise bias the velocity.
    """
    signal = np.asarray(data[..., 0]) + 1j * np.asarray(data[..., 1])
    power = np.square(np.abs(np.fft.fft(signal, axis=-2)))
    offsets = np.fft.fftfreq(signal.shape[-2], 1 / float(parameters.sampling_frequency))
    mean_offset = np.sum(power * offsets[:, None]) / np.sum(power)
    return float(parameters.demodulation_frequency + mean_offset)


def axial_velocity_from_phase(
    images: Image, interval: float, wavelength: float
) -> Image:
    """Axial velocity from complex images of shape (n_transmits, z, x)."""
    products = images.array[1:] * np.conj(images.array[:-1])
    autocorrelation = _average_in_space(products.mean(axis=0), images.scale[1:])
    displacement = -np.angle(autocorrelation) * wavelength / (4 * np.pi)
    return Image(displacement / interval, limits=images.limits[1:])


def _average_in_space(values: np.ndarray, pixel_sizes) -> np.ndarray:
    size = [max(1, round(AVERAGING_SIZE / pixel_size)) for pixel_size in pixel_sizes]
    return uniform_filter(values.real, size) + 1j * uniform_filter(values.imag, size)


def sample_axial_velocities(image: Image, positions: np.ndarray) -> Velocities2D:
    """Velocities at (n, 2) positions (x, z), with a lateral component of zero."""
    z_limit, x_limit = image.limits
    row = (positions[:, 1] - z_limit.min) / image.scale[0]
    column = (positions[:, 0] - x_limit.min) / image.scale[1]
    axial = map_coordinates(image.array, [row, column], order=1, mode="nearest")
    return Velocities2D(positions, np.stack([np.zeros_like(axial), axial], axis=-1))

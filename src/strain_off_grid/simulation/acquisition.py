"""The simulated S5-1 phased array acquisition."""

from dataclasses import dataclass

import numpy as np
import zea
from field_jax import FieldSettings
from field_jax.zea_interface import SimulationOptions
from scipy.signal.windows import kaiser
from zea.beamform.delays import compute_t0_delays_focused, compute_t0_delays_planewave

FOCUS_DISTANCES = {"focused": 73.92e-3, "diverging": -10e-3, "planewave": np.inf}
DECIBELS_TO_NEPERS = np.log(10) / 20


@dataclass(frozen=True)
class AcquisitionSettings:
    """Probe, medium and transmit sequence of a simulated acquisition.

    Attributes:
        attenuation: Attenuation of the medium in dB/cm/MHz.
        elevation_focus: Elevation lens focus in m.
        angle_step: Steering angle between consecutive transmits in rad.
    """

    focal_type: str = "diverging"
    n_tx: int = 3
    angle_step: float = 0.0
    n_el: int = 80
    aperture_width: float = 20e-3
    element_height: float = 10e-3
    elevation_focus: float = 70e-3
    center_frequency: float = 3.9e6
    n_ax: int = 4096
    sound_speed: float = 1540.0
    attenuation: float = 0.54

    @property
    def pitch(self) -> float:
        return self.aperture_width / (self.n_el - 1)

    @property
    def sampling_frequency(self) -> float:
        return 4 * self.center_frequency

    @property
    def polar_angles(self) -> np.ndarray:
        return (np.arange(self.n_tx) - (self.n_tx - 1) / 2) * self.angle_step

    @property
    def focus_distances(self) -> np.ndarray:
        return np.full(self.n_tx, FOCUS_DISTANCES[self.focal_type])

    @property
    def probe_geometry(self) -> np.ndarray:
        x = (np.arange(self.n_el) - (self.n_el - 1) / 2) * self.pitch
        return np.stack([x, np.zeros_like(x), np.zeros_like(x)], axis=-1)


def build_parameters(settings: AcquisitionSettings) -> zea.Parameters:
    """Describes the acquisition as zea parameters."""
    apodization = kaiser(settings.n_el, beta=2.0)
    return zea.Parameters(
        probe_geometry=settings.probe_geometry.astype(np.float32),
        element_width=np.float32(0.9 * settings.pitch),
        element_height=np.float32(settings.element_height),
        sampling_frequency=np.float32(settings.sampling_frequency),
        center_frequency=np.float32(settings.center_frequency),
        demodulation_frequency=np.float32(settings.center_frequency),
        sound_speed=np.float32(settings.sound_speed),
        t0_delays=_t0_delays(settings).astype(np.float32),
        tx_apodizations=np.tile(apodization, (settings.n_tx, 1)).astype(np.float32),
        initial_times=np.zeros(settings.n_tx, dtype=np.float32),
        focus_distances=settings.focus_distances.astype(np.float32),
        transmit_origins=np.zeros((settings.n_tx, 3), dtype=np.float32),
        polar_angles=settings.polar_angles.astype(np.float32),
        azimuth_angles=np.zeros(settings.n_tx, dtype=np.float32),
        n_ax=settings.n_ax,
        n_tx=settings.n_tx,
        n_el=settings.n_el,
    )


def _t0_delays(settings: AcquisitionSettings) -> np.ndarray:
    if settings.focal_type == "planewave":
        delays = compute_t0_delays_planewave(
            settings.probe_geometry, settings.polar_angles
        )
        return np.asarray(delays)
    delays = compute_t0_delays_focused(
        transmit_origins=np.zeros((settings.n_tx, 3)),
        focus_distances=settings.focus_distances,
        probe_geometry=settings.probe_geometry,
        polar_angles=settings.polar_angles,
    )
    return np.asarray(delays)


def simulation_options(settings: AcquisitionSettings) -> SimulationOptions:
    """Field II options with frequency dependent attenuation.

    Field II splits the attenuation into a constant part, the value at the center
    frequency, and a part that grows linearly around it.
    """
    decibels_per_meter_hertz = settings.attenuation * 1e2 * 1e-6
    return SimulationOptions(
        elevation_focus=settings.elevation_focus,
        settings=FieldSettings(
            use_attenuation=settings.attenuation > 0,
            attenuation=decibels_per_meter_hertz * settings.center_frequency,
            frequency_attenuation=decibels_per_meter_hertz,
            attenuation_center_frequency=settings.center_frequency,
            single_precision=True,
        ),
    )


def time_gain_compensation(settings: AcquisitionSettings) -> np.ndarray:
    """Gain per sample that undoes the attenuation at the center frequency."""
    time = np.arange(settings.n_ax) / settings.sampling_frequency
    path_length_cm = settings.sound_speed * time * 1e2
    center_frequency_mhz = settings.center_frequency * 1e-6
    gain = settings.attenuation * center_frequency_mhz * path_length_cm
    return np.exp(DECIBELS_TO_NEPERS * gain).astype(np.float32)

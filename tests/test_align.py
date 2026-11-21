import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from imu_frame_calib.align import (
    estimate_time_offset,
    fit_camera_imu_rotation,
    is_offset_reliable,
    mean_gyro_at,
    rotation_angle_degrees,
)
from imu_frame_calib.synthetic import signed_permutations

TRUE_ROTATION = Rotation.from_rotvec([0.3, -1.2, 0.8]).as_matrix()
TRUE_BIAS = np.array([0.02, -0.03, 0.01])


def smooth_gyro(duration=30.0, rate_hz=200.0, seed=0):
    """Gyro rates that turn about all three axes, in rad/s."""
    rng = np.random.default_rng(seed)
    time = np.arange(0.0, duration, 1.0 / rate_hz)
    gyro = np.zeros((len(time), 3))
    for axis in range(3):
        for _ in range(4):
            frequency = rng.uniform(0.1, 1.5)
            phase = rng.uniform(0, 2 * np.pi)
            gyro[:, axis] += rng.uniform(0.1, 0.5) * np.sin(2 * np.pi * frequency * time + phase)
    return time, gyro


def camera_measurements(time, gyro, query_times, rotation, noise=0.01, seed=1):
    """What a camera would report: the true rate in its frame, with noise."""
    rng = np.random.default_rng(seed)
    true_rates = mean_gyro_at(time, gyro, query_times, half_window=0.005)
    camera_rates = true_rates @ rotation.T
    return camera_rates + rng.normal(0.0, noise, camera_rates.shape)


def test_time_offset_is_recovered():
    time, gyro = smooth_gyro()
    true_offset = 0.023

    # Camera time t corresponds to IMU time t + offset
    camera_times = np.arange(1.0, 29.0, 0.05)
    camera_rates = camera_measurements(time, gyro, camera_times + true_offset, TRUE_ROTATION)

    offset, _, _ = estimate_time_offset(camera_times, camera_rates, time, gyro, half_window=0.005)

    assert offset == pytest.approx(true_offset, abs=0.002)


@pytest.mark.parametrize("matrix_index", range(48))
def test_rotation_bias_and_mirroring_are_recovered(matrix_index):
    axis_matrix = signed_permutations()[matrix_index]
    time, gyro = smooth_gyro()
    camera_times = np.arange(1.0, 29.0, 0.05)
    camera_rates = camera_measurements(time, gyro, camera_times, TRUE_ROTATION)

    # The IMU stores its axes under axis_matrix and reads with a bias
    stored_gyro = mean_gyro_at(time, gyro, camera_times, half_window=0.005) @ axis_matrix.T
    stored_gyro = stored_gyro + TRUE_BIAS

    result = fit_camera_imu_rotation(stored_gyro, camera_rates)

    expected_matrix = TRUE_ROTATION @ axis_matrix.T
    assert result["mirrored"] == (np.linalg.det(axis_matrix) < 0)
    assert rotation_angle_degrees(result["matrix"], expected_matrix) < 0.5
    assert np.allclose(result["gyro_bias"], TRUE_BIAS, atol=0.005)


def test_outliers_are_trimmed():
    time, gyro = smooth_gyro()
    camera_times = np.arange(1.0, 29.0, 0.05)
    camera_rates = camera_measurements(time, gyro, camera_times, TRUE_ROTATION)
    stored_gyro = mean_gyro_at(time, gyro, camera_times, half_window=0.005)

    # A fifth of the camera estimates are unrelated to the motion
    rng = np.random.default_rng(2)
    num_bad = len(camera_rates) // 5
    camera_rates[:num_bad] = rng.normal(0.0, 0.5, (num_bad, 3))

    result = fit_camera_imu_rotation(stored_gyro, camera_rates)

    assert rotation_angle_degrees(result["matrix"], TRUE_ROTATION) < 1.0


def test_single_axis_motion_has_low_excitation():
    time, gyro = smooth_gyro()
    gyro[:, 0] = 0.0
    gyro[:, 1] = 0.0
    camera_times = np.arange(1.0, 29.0, 0.05)
    camera_rates = camera_measurements(time, gyro, camera_times, TRUE_ROTATION)
    stored_gyro = mean_gyro_at(time, gyro, camera_times, half_window=0.005)

    result = fit_camera_imu_rotation(stored_gyro, camera_rates)

    assert result["excitation_ratio"] < 0.1


def test_flat_offset_curve_is_unreliable():
    offsets = np.linspace(-0.1, 0.1, 201)
    flat = 0.2 + 0.01 * np.sin(offsets * 50)
    peaked = 0.9 - 20 * (offsets - 0.01) ** 2
    edge = 0.6 + offsets

    assert not is_offset_reliable(offsets, flat)
    assert is_offset_reliable(offsets, peaked)
    assert not is_offset_reliable(offsets, edge)

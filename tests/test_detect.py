import numpy as np
import pytest

from imu_frame_calib.detect import (
    detect_accel_unit,
    detect_time_unit,
    detect_up_axis,
    find_quietest_window,
    inspect_imu,
)
from imu_frame_calib.synthetic import apply_convention, make_recording, signed_permutations


@pytest.fixture(scope="module")
def recording():
    return make_recording()


def test_signed_permutations_split_into_rotations_and_reflections():
    matrices = signed_permutations()
    determinants = np.round([np.linalg.det(matrix) for matrix in matrices])

    assert len(matrices) == 48
    assert np.sum(determinants == 1) == 24
    assert np.sum(determinants == -1) == 24


TIME_UNIT_CASES = [("s", 1.0), ("ms", 1e-3), ("us", 1e-6), ("ns", 1e-9)]


@pytest.mark.parametrize("unit_name, seconds_per_unit", TIME_UNIT_CASES)
def test_time_unit(unit_name, seconds_per_unit):
    # 200 Hz on a Unix clock, the way VECtor and MVSEC stamp their IMU
    time_seconds = 1.6e9 + np.arange(1000) / 200.0
    time = time_seconds / seconds_per_unit

    detected_unit, _, rate_hz = detect_time_unit(time)

    assert detected_unit == unit_name
    assert rate_hz == pytest.approx(200.0, rel=1e-3)


def test_accel_unit_and_scale_error():
    assert detect_accel_unit(1.0)[0] == "g"
    assert detect_accel_unit(9.81)[0] == "m/s^2"

    # MVSEC reads 8.77 m/s^2 at rest, which is still m/s^2 but 10.6% low
    unit_name, _, scale_error_percent = detect_accel_unit(8.77)
    assert unit_name == "m/s^2"
    assert scale_error_percent == pytest.approx(-10.6, abs=0.1)


def test_up_axis_and_tilt():
    tilt = np.radians(16.0)
    gravity_vector = np.array([0.0, -np.cos(tilt), -np.sin(tilt)]) * 9.81

    axis_index, axis_sign, tilt_degrees = detect_up_axis(gravity_vector)

    assert (axis_index, axis_sign) == (1, -1)
    assert tilt_degrees == pytest.approx(16.0, abs=1e-6)


def test_quietest_window_is_inside_the_still_period(recording):
    quiet_slice, _ = find_quietest_window(recording["accel"], recording["gyro"], rate_hz=200.0)
    assert quiet_slice.stop <= 2.0 * 200


@pytest.mark.parametrize("matrix_index", range(48))
def test_every_axis_convention_is_recovered(recording, matrix_index):
    axis_matrix = signed_permutations()[matrix_index]
    converted = apply_convention(recording, axis_matrix)

    report = inspect_imu(converted["time"], converted["accel"], converted["gyro"])

    # Up was +z before the change of axes, so it is now column z of the matrix
    expected_up = axis_matrix[:, 2]
    expected_axis = int(np.argmax(np.abs(expected_up)))
    expected_sign = int(expected_up[expected_axis])
    assert (report["up_axis"], report["up_sign"]) == (expected_axis, expected_sign)

    # A reflection shows up as a gyro that turns the wrong way for the accelerometer
    expected_gyro_sign = int(round(np.linalg.det(axis_matrix)))
    assert report["gyro_observable"]
    assert report["gyro_check"]["best_unit"] == "rad/s"
    assert report["gyro_check"]["best_sign"] == expected_gyro_sign


def test_units_are_recovered_together(recording):
    axis_matrix = signed_permutations()[7]
    converted = apply_convention(
        recording, axis_matrix, time_unit_seconds=1e-9, accel_in_g=True, gyro_in_degrees=True
    )

    report = inspect_imu(converted["time"], converted["accel"], converted["gyro"])

    assert report["time_unit"] == "ns"
    assert report["accel_unit"] == "g"
    assert report["gyro_check"]["best_unit"] == "deg/s"


def test_gyro_check_is_inconclusive_without_tilt(recording):
    # Spinning only about the vertical never moves gravity, so the gyro cannot be checked
    yaw_only = dict(recording)
    yaw_only["gyro"] = recording["gyro"].copy()
    yaw_only["gyro"][:, :2] = 0.0
    yaw_only["accel"] = np.tile([0.0, 0.0, 9.81], (len(recording["time"]), 1))

    report = inspect_imu(yaw_only["time"], yaw_only["accel"], yaw_only["gyro"])

    assert not report["gyro_observable"]

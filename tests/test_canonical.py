import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from imu_frame_calib.canonical import (
    camera_axes_in_imu,
    gyro_unit_from_camera,
    orientation_in_world,
    rotation_taking_vector_to_up,
    still_window_bias,
    write_canonical_csv,
)
from imu_frame_calib.synthetic import make_recording


@pytest.mark.parametrize("direction", [[0.3, -0.2, 0.9], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
def test_vector_is_turned_onto_up(direction):
    direction = np.array(direction)
    rotation = rotation_taking_vector_to_up(direction)
    turned = rotation.apply(direction / np.linalg.norm(direction))
    assert np.allclose(turned, [0.0, 0.0, 1.0], atol=1e-9)


def test_camera_axes_are_named_for_a_vector_style_mount():
    # VECtor: camera right = IMU -y, down = IMU -z, forward = IMU +x
    rotation_cam_imu = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    axes = camera_axes_in_imu(rotation_cam_imu)
    assert axes["right"][0] == "-y"
    assert axes["down"][0] == "-z"
    assert axes["forward"][0] == "+x"


@pytest.mark.parametrize("unit_name, radians_per_unit", [("rad/s", 1.0), ("deg/s", np.pi / 180)])
def test_gyro_unit_from_camera(unit_name, radians_per_unit):
    rng = np.random.default_rng(0)
    rotation_cam_imu = Rotation.from_rotvec([0.2, 0.5, -0.3]).as_matrix()
    true_rates = rng.normal(0.0, 1.0, (500, 3))

    gyro_rates = true_rates @ rotation_cam_imu / radians_per_unit
    # Event cameras read a little fast, so the check must tolerate a 20% scale error
    camera_rates = 1.2 * true_rates

    detected, _, _ = gyro_unit_from_camera(gyro_rates, camera_rates, np.zeros(3), rotation_cam_imu)
    assert detected == unit_name


def test_orientation_keeps_gravity_where_the_accelerometer_sees_it():
    recording = make_recording()
    time_seconds = recording["time"]

    # Quiet sample during the still start, where the accelerometer reads +z up
    quiet_index = 100
    up_in_body = recording["accel"][:200].mean(axis=0)
    orientations = orientation_in_world(time_seconds, recording["gyro"], up_in_body, quiet_index)

    # Up in the body, according to the orientation, against the accelerometer direction
    predicted_up = orientations.inv().apply([0.0, 0.0, 1.0])
    measured_up = recording["accel"] / np.linalg.norm(recording["accel"], axis=1, keepdims=True)
    angles = np.degrees(np.arccos(np.clip(np.sum(predicted_up * measured_up, axis=1), -1, 1)))

    assert np.median(angles) < 1.0


def test_heading_is_zero_at_the_start():
    recording = make_recording()
    tilted_up = np.array([0.0, -0.5, 0.8])
    orientations = orientation_in_world(recording["time"], recording["gyro"], tilted_up, 100)

    forward_in_world = orientations[0].apply([0.0, 0.0, 1.0])
    assert forward_in_world[1] == pytest.approx(0.0, abs=1e-9)
    assert forward_in_world[0] > 0


def test_csv_round_trip(tmp_path):
    num_samples = 5
    time_seconds = np.arange(num_samples) * 0.005
    accel = np.tile([0.0, -9.81, 0.0], (num_samples, 1))
    gyro = np.zeros((num_samples, 3))
    orientations = Rotation.identity(num_samples)

    path = tmp_path / "out.csv"
    write_canonical_csv(path, time_seconds, accel, gyro, orientations, ["test recording"])

    loaded = np.loadtxt(path, delimiter=",", comments="#")
    assert loaded.shape == (num_samples, 11)
    assert np.allclose(loaded[:, 2], -9.81)
    assert np.allclose(loaded[:, 10], 1.0)


def test_still_window_bias_needs_a_still_window():
    rng = np.random.default_rng(3)
    bias = np.array([0.015, -0.022, -0.010])

    still = bias + rng.normal(0.0, 0.004, (1000, 3))
    held_in_hand = bias + rng.normal(0.0, 0.03, (1000, 3))

    assert np.allclose(still_window_bias(still, 1.0), bias, atol=0.001)
    assert still_window_bias(held_in_hand, 1.0) is None

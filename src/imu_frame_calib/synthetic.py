"""Synthetic IMU recordings with known conventions, for testing the detectors."""

import itertools

import numpy as np
from scipy.spatial.transform import Rotation

STANDARD_GRAVITY = 9.81


def make_recording(duration_seconds=20.0, rate_hz=200.0, still_seconds=2.0, seed=0):
    """A sensor that sits still, then rocks about all three axes.

    The sensor frame is right-handed with +z up at the start. The accelerometer reports
    specific force in m/s^2, so it reads +9.81 on z at rest. The gyro reports body rates
    in rad/s. There is no linear acceleration, only rotation, plus white noise.
    """
    rng = np.random.default_rng(seed)
    num_samples = int(duration_seconds * rate_hz)
    time_seconds = np.arange(num_samples) / rate_hz

    # Smooth body rates, switched on after the still period
    moving = (time_seconds > still_seconds).astype(float)
    gyro = np.stack(
        [
            0.6 * np.sin(2 * np.pi * 0.31 * time_seconds),
            0.5 * np.sin(2 * np.pi * 0.23 * time_seconds + 1.0),
            0.4 * np.sin(2 * np.pi * 0.17 * time_seconds + 2.0),
        ],
        axis=1,
    )
    gyro = gyro * moving[:, None]

    # Integrate the body rates to get the sensor orientation in the world
    orientations = [Rotation.identity()]
    for i in range(1, num_samples):
        step = Rotation.from_rotvec(gyro[i - 1] / rate_hz)
        orientations.append(orientations[-1] * step)
    orientations = Rotation.concatenate(orientations)

    # Specific force at rest is gravity's reaction, pointing up in the world
    up_in_world = np.array([0.0, 0.0, STANDARD_GRAVITY])
    accel = orientations.inv().apply(up_in_world)

    accel = accel + rng.normal(0.0, 0.05, accel.shape)
    gyro = gyro + rng.normal(0.0, 0.005, gyro.shape)
    return {"time": time_seconds, "accel": accel, "gyro": gyro}


def signed_permutations():
    """All 48 matrices that map the sensor axes onto each other, with sign flips.

    24 have determinant +1 (rotations, a different mounting) and 24 have determinant -1
    (reflections, a mirrored axis convention).
    """
    matrices = []
    for order in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            matrix = np.zeros((3, 3))
            for row in range(3):
                matrix[row, order[row]] = signs[row]
            matrices.append(matrix)
    return matrices


def apply_convention(
    recording, axis_matrix, time_unit_seconds=1.0, accel_in_g=False, gyro_in_degrees=False
):
    """Rewrites a recording as a device with a different axis convention and units would store it.

    Both sensors go through the same axis_matrix, the way a datasheet axis convention
    applies to the whole chip. For a reflection this breaks the right-hand rule between
    the gyro and the accelerometer, which is what the detectors should catch.
    """
    accel = recording["accel"] @ axis_matrix.T
    gyro = recording["gyro"] @ axis_matrix.T
    time = recording["time"] / time_unit_seconds

    if accel_in_g:
        accel = accel / STANDARD_GRAVITY
    if gyro_in_degrees:
        gyro = np.degrees(gyro)

    return {"time": time, "accel": accel, "gyro": gyro}

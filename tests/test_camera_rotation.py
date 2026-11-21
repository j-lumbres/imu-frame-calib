import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from imu_frame_calib.camera_rotation import (
    angular_velocity_from_event_window,
    contrast,
    event_frames,
    kabsch_rotation,
    rotation_between_bearings,
    rotation_from_essential_matrix,
    to_bearings,
)

CAMERA = {
    "width": 346,
    "height": 260,
    "K": np.array([[226.0, 0.0, 173.0], [0.0, 226.0, 130.0], [0.0, 0.0, 1.0]]),
    "distortion": np.zeros(4),
    "model": "radtan",
}


def random_scene_points(num_points, rng, min_depth=5.0, max_depth=20.0):
    directions = rng.uniform([-0.7, -0.5, 1.0], [0.7, 0.5, 1.0], (num_points, 3))
    return directions * rng.uniform(min_depth, max_depth, (num_points, 1))


def test_kabsch_recovers_rotation_from_noisy_vectors():
    rng = np.random.default_rng(0)
    true_rotation = Rotation.from_rotvec([0.4, -1.1, 0.7]).as_matrix()
    from_vectors = rng.normal(size=(200, 3))
    to_vectors = from_vectors @ true_rotation.T + rng.normal(0.0, 0.01, (200, 3))

    estimate = kabsch_rotation(from_vectors, to_vectors)

    assert np.allclose(estimate, true_rotation, atol=1e-2)
    assert np.linalg.det(estimate) == pytest.approx(1.0)


def test_rotation_ransac_ignores_outliers():
    rng = np.random.default_rng(1)
    true_rotation = Rotation.from_rotvec([0.01, -0.02, 0.015]).as_matrix()
    bearings_1 = to_bearings(rng.uniform(-0.5, 0.5, (150, 2)))
    bearings_2 = bearings_1 @ true_rotation.T

    # A third of the matches point somewhere unrelated
    bearings_2[:50] = to_bearings(rng.uniform(-0.5, 0.5, (50, 2)))

    estimate, inliers = rotation_between_bearings(bearings_1, bearings_2, threshold_radians=1e-3)

    assert inliers[50:].all()
    assert np.allclose(estimate, true_rotation, atol=1e-6)


def test_essential_matrix_handles_translation_that_biases_pure_rotation():
    rng = np.random.default_rng(2)
    points_1 = random_scene_points(200, rng, min_depth=2.0, max_depth=6.0)

    # Camera turns 1 deg about y and moves 10 cm sideways, as a drone might in 0.1 s
    rotation_12 = Rotation.from_rotvec([0.0, np.radians(1.0), 0.0]).as_matrix()
    translation_12 = np.array([0.1, 0.0, 0.0])
    points_2 = (points_1 - translation_12) @ rotation_12

    normalized_1 = points_1[:, :2] / points_1[:, 2:]
    normalized_2 = points_2[:, :2] / points_2[:, 2:]

    essential_rotation = rotation_from_essential_matrix(normalized_1, normalized_2, 1e-3)
    pure_rotation, _ = rotation_between_bearings(
        to_bearings(normalized_1), to_bearings(normalized_2), threshold_radians=0.05
    )

    # Both return b2 = R b1, so the camera rotation is the transpose
    essential_error = Rotation.from_matrix(essential_rotation @ rotation_12).magnitude()
    pure_error = Rotation.from_matrix(pure_rotation @ rotation_12).magnitude()
    assert np.degrees(essential_error) < 0.05
    assert np.degrees(pure_error) > 0.5


def make_rotating_events(true_velocity, num_events=20_000, duration=0.03, seed=3):
    """Events from fixed points seen by a camera that turns at a constant rate."""
    rng = np.random.default_rng(seed)
    points = random_scene_points(400, rng)
    point_index = rng.integers(0, len(points), num_events)
    event_times = np.sort(rng.uniform(0.0, duration, num_events))

    # Camera orientation is R(t) = exp(w t), so a world point is seen at R(t)^T p
    orientations = Rotation.from_rotvec(np.outer(event_times, true_velocity))
    points_in_camera = orientations.inv().apply(points[point_index])
    bearings = points_in_camera / np.linalg.norm(points_in_camera, axis=1, keepdims=True)
    return bearings, event_times


def test_contrast_maximization_recovers_angular_velocity():
    true_velocity = np.array([0.3, -0.5, 0.8])
    bearings, event_times = make_rotating_events(true_velocity)

    estimate, _ = angular_velocity_from_event_window(
        bearings, event_times, CAMERA, initial_guesses=[np.zeros(3)]
    )

    assert np.allclose(estimate, true_velocity, atol=0.01)


def test_contrast_is_lower_for_the_opposite_rotation():
    true_velocity = np.array([0.3, -0.5, 0.8])
    bearings, event_times = make_rotating_events(true_velocity)
    reference_time = 0.015

    true_contrast = contrast(true_velocity, bearings, event_times, reference_time, CAMERA)
    still_contrast = contrast(np.zeros(3), bearings, event_times, reference_time, CAMERA)
    opposite_contrast = contrast(-true_velocity, bearings, event_times, reference_time, CAMERA)

    assert true_contrast > still_contrast > opposite_contrast


def test_event_frames_put_events_where_they_happened():
    camera = dict(CAMERA)
    events = {
        "time": np.linspace(0.0, 0.01, 1000),
        "x": np.full(1000, 100, dtype=np.int16),
        "y": np.full(1000, 50, dtype=np.int16),
    }
    # A few events elsewhere so the bright spot is not the only nonzero pixel
    events["x"][::50] = 10

    frames = event_frames(events, camera, frame_times=[0.005], events_per_frame=1000)

    assert frames.shape == (1, camera["height"], camera["width"])
    assert frames.dtype == np.uint8
    row, column = np.unravel_index(np.argmax(frames[0]), frames[0].shape)
    assert (row, column) == (50, 100)

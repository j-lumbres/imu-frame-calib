"""Camera angular velocity without ground truth, from frames or from events.

Both methods return the angular velocity of the camera in its own frame (x right,
y down, z forward), in rad/s, at a list of times. `align` matches these against the
gyro to find the rotation between the IMU and the camera.

Events use a pure rotation model, since within a few tens of milliseconds the camera
turns far more than it moves relative to the scene depth. Frames are about 30 ms apart
and are compared four frames apart, which is long enough for translation to matter, so
the frame method switches to the essential matrix when the points show parallax.
"""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from imu_frame_calib.cameras import pixels_to_normalized


def to_bearings(normalized):
    """Unit vectors from normalized image coordinates."""
    bearings = np.concatenate([normalized, np.ones((len(normalized), 1))], axis=1)
    return bearings / np.linalg.norm(bearings, axis=1, keepdims=True)


def kabsch_rotation(from_vectors, to_vectors):
    """The rotation R that best maps from_vectors onto to_vectors (to = R from).

    This is the SVD solution to Wahba's problem. The middle sign fix keeps R a proper
    rotation when the best fit would otherwise be a reflection.
    """
    cross_covariance = to_vectors.T @ from_vectors
    u, _, vt = np.linalg.svd(cross_covariance)
    sign_fix = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    return u @ sign_fix @ vt


def rotation_between_bearings(
    bearings_1, bearings_2, threshold_radians, num_iterations=200, seed=0
):
    """RANSAC over the pure rotation model b2 = R b1, with Kabsch on 2-point samples.

    Returns R and the inlier mask, or (None, None) when there are too few matches.
    """
    num_matches = len(bearings_1)
    if num_matches < 8:
        return None, None

    rng = np.random.default_rng(seed)
    best_inliers = None
    best_count = 0
    for _ in range(num_iterations):
        sample = rng.choice(num_matches, size=2, replace=False)
        rotation = kabsch_rotation(bearings_1[sample], bearings_2[sample])

        predicted = bearings_1 @ rotation.T
        angle_errors = np.arccos(np.clip(np.sum(predicted * bearings_2, axis=1), -1.0, 1.0))
        inliers = angle_errors < threshold_radians

        if inliers.sum() > best_count:
            best_count = inliers.sum()
            best_inliers = inliers

    # Refit on every inlier of the best sample
    rotation = kabsch_rotation(bearings_1[best_inliers], bearings_2[best_inliers])
    return rotation, best_inliers


def rotation_from_essential_matrix(normalized_1, normalized_2, threshold_radians):
    """Rotation b2 = R b1 from the essential matrix, which also allows translation."""
    essential, mask = cv2.findEssentialMat(
        normalized_1,
        normalized_2,
        np.eye(3),
        method=cv2.RANSAC,
        prob=0.999,
        threshold=threshold_radians,
    )
    if essential is None:
        return None

    # findEssentialMat can return several stacked solutions; the first is the best
    _, rotation, _, _ = cv2.recoverPose(
        essential[:3], normalized_1, normalized_2, np.eye(3), mask=mask
    )
    return rotation


def angular_velocity_from_frames(
    frames,
    frame_times,
    camera,
    frame_gap=4,
    max_features=300,
    parallax_threshold_pixels=1.0,
):
    """Camera angular velocity between pairs of frames frame_gap apart.

    Corners are tracked with pyramidal Lucas-Kanade and kept only if tracking back gives
    the starting point within 1 px. The tracked points are undistorted to bearings.

    The rotation comes from one of two models. The pure rotation model (RANSAC with
    Kabsch) is fitted first. If its median residual, the parallax left after removing
    rotation, is under parallax_threshold_pixels, the camera barely translated and that
    rotation is kept. Otherwise translation would bias it, and the essential matrix is
    used instead. The essential matrix cannot be used everywhere, because without
    translation it is undefined and returns arbitrary rotations.
    """
    focal_length = camera["K"][0, 0]
    # One pixel of error, as an angle
    pixel_angle = 1.0 / focal_length

    times = []
    angular_velocities = []
    used_essential_flags = []
    for i in range(len(frames) - frame_gap):
        first_frame = frames[i]
        second_frame = frames[i + frame_gap]

        corners = cv2.goodFeaturesToTrack(
            first_frame, maxCorners=max_features, qualityLevel=0.01, minDistance=7
        )
        if corners is None:
            continue

        tracked, status, _ = cv2.calcOpticalFlowPyrLK(first_frame, second_frame, corners, None)
        tracked_back, status_back, _ = cv2.calcOpticalFlowPyrLK(
            second_frame, first_frame, tracked, None
        )
        round_trip_error = np.linalg.norm(corners - tracked_back, axis=2).ravel()
        good = (status.ravel() == 1) & (status_back.ravel() == 1) & (round_trip_error < 1.0)

        first_points = corners.reshape(-1, 2)[good]
        second_points = tracked.reshape(-1, 2)[good]
        normalized_1 = pixels_to_normalized(camera, first_points[:, 0], first_points[:, 1])
        normalized_2 = pixels_to_normalized(camera, second_points[:, 0], second_points[:, 1])
        bearings_1 = to_bearings(normalized_1)
        bearings_2 = to_bearings(normalized_2)

        rotation, inliers = rotation_between_bearings(bearings_1, bearings_2, 3.0 * pixel_angle)
        if rotation is None:
            continue

        residuals = np.arccos(
            np.clip(np.sum((bearings_1 @ rotation.T) * bearings_2, axis=1), -1, 1)
        )
        parallax_pixels = np.median(residuals) / pixel_angle
        used_essential = parallax_pixels >= parallax_threshold_pixels

        if used_essential:
            rotation = rotation_from_essential_matrix(normalized_1, normalized_2, pixel_angle)
            if rotation is None:
                continue

        # A fixed point seen from a camera that turned by R_12 moves as b2 = R_12^T b1
        rotation_first_to_second = rotation.T

        time_step = frame_times[i + frame_gap] - frame_times[i]
        rotation_vector = Rotation.from_matrix(rotation_first_to_second).as_rotvec()

        times.append(0.5 * (frame_times[i] + frame_times[i + frame_gap]))
        angular_velocities.append(rotation_vector / time_step)
        used_essential_flags.append(used_essential)

    return np.array(times), np.array(angular_velocities), np.array(used_essential_flags)


def warp_events(bearings, event_times, reference_time, angular_velocity):
    """Moves each event bearing to where it would have been seen at the reference time.

    Under rotation alone a fixed point's bearing changes as db/dt = -w x b, so over a short
    time it moves back by (t - t_ref) (w x b). First order is enough for tens of ms.
    """
    time_offsets = (event_times - reference_time)[:, None]
    rotation_term = np.cross(np.broadcast_to(angular_velocity, bearings.shape), bearings)
    return bearings + time_offsets * rotation_term


def image_of_warped_events(warped_bearings, camera, blur_sigma=1.0):
    """Counts warped events per pixel on an ideal pinhole image, then blurs slightly.

    The blur makes the variance a smooth function of the angular velocity, which the
    optimizer needs.
    """
    focal_length = camera["K"][0, 0]
    center_x = camera["K"][0, 2]
    center_y = camera["K"][1, 2]

    in_front = warped_bearings[:, 2] > 0
    warped_bearings = warped_bearings[in_front]
    pixel_x = focal_length * warped_bearings[:, 0] / warped_bearings[:, 2] + center_x
    pixel_y = focal_length * warped_bearings[:, 1] / warped_bearings[:, 2] + center_y

    column = np.round(pixel_x).astype(int)
    row = np.round(pixel_y).astype(int)
    inside = (column >= 0) & (column < camera["width"]) & (row >= 0) & (row < camera["height"])

    flat_index = row[inside] * camera["width"] + column[inside]
    counts = np.bincount(flat_index, minlength=camera["width"] * camera["height"])
    image = counts.reshape(camera["height"], camera["width"]).astype(float)
    return gaussian_filter(image, blur_sigma)


def contrast(angular_velocity, bearings, event_times, reference_time, camera):
    warped = warp_events(bearings, event_times, reference_time, angular_velocity)
    image = image_of_warped_events(warped, camera)
    return image.var()


def angular_velocity_from_event_window(bearings, event_times, camera, initial_guesses):
    """Rotational contrast maximization on one window of events.

    The angular velocity that lines events up along the true edges gives the sharpest
    image, measured as the variance of the warped event count image. Each initial guess
    is optimized with Nelder-Mead, and the best result wins. Returns (w, contrast).
    """
    reference_time = 0.5 * (event_times[0] + event_times[-1])

    def negative_contrast(angular_velocity):
        return -contrast(angular_velocity, bearings, event_times, reference_time, camera)

    best_velocity = None
    best_contrast = -np.inf
    for guess in initial_guesses:
        result = minimize(
            negative_contrast,
            guess,
            method="Nelder-Mead",
            options={
                "xatol": 1e-3,
                "fatol": 1e-6,
                "initial_simplex": guess + 0.2 * np.vstack([np.zeros(3), np.eye(3)]),
            },
        )
        if -result.fun > best_contrast:
            best_contrast = -result.fun
            best_velocity = result.x

    return best_velocity, best_contrast


def angular_velocity_from_events(
    events,
    camera,
    pixel_lookup,
    window_centers,
    events_per_window=30_000,
    max_window_seconds=0.1,
):
    """Runs contrast maximization on a window of events around each center time.

    Each window holds a fixed number of events, so it is short when the camera moves fast
    and long when it moves slowly. Windows longer than max_window_seconds are skipped,
    since the camera is then nearly still and the constant-rate model stops holding.
    The previous result is used as one of the initial guesses, next to zero.
    """
    times = []
    angular_velocities = []
    contrasts = []
    previous_velocity = np.zeros(3)

    for center_time in window_centers:
        center_index = np.searchsorted(events["time"], center_time)
        first = center_index - events_per_window // 2
        last = center_index + events_per_window // 2
        if first < 0 or last > len(events["time"]):
            continue

        event_times = events["time"][first:last]
        if event_times[-1] - event_times[0] > max_window_seconds:
            continue

        normalized = pixel_lookup[events["y"][first:last], events["x"][first:last]]
        bearings = to_bearings(normalized)

        initial_guesses = [previous_velocity, np.zeros(3)]
        velocity, window_contrast = angular_velocity_from_event_window(
            bearings, event_times, camera, initial_guesses
        )

        times.append(0.5 * (event_times[0] + event_times[-1]))
        angular_velocities.append(velocity)
        contrasts.append(window_contrast)
        previous_velocity = velocity

    return np.array(times), np.array(angular_velocities), np.array(contrasts)


def gyro_in_camera_frame(imu_time, gyro, rotation_cam_imu, query_times, half_window):
    """Mean gyro rate over each window, turned into the camera frame.

    Used only to check the camera estimates against the published calibration.
    """
    reference = []
    for query_time in query_times:
        in_window = np.abs(imu_time - query_time) <= half_window
        reference.append(gyro[in_window].mean(axis=0))
    return np.array(reference) @ rotation_cam_imu.T


def event_frames(events, camera, frame_times, events_per_frame=40_000, blur_sigma=1.0):
    """Grayscale images made by counting events around each time, for the frame method.

    Rotation-only contrast maximization cannot tell rotation from translation, but the
    essential matrix can. Turning events into frames lets the event camera use the same
    tracking and model switch as a normal camera. At about 4 million events per second a
    40,000-event window spans about 10 ms, short enough for sharp edges at 100 deg/s.
    The counts are blurred slightly and scaled so the 99.5th percentile maps to 255,
    which keeps a few hot pixels from washing out the rest of the image.
    """
    num_pixels = camera["width"] * camera["height"]

    frames = []
    for frame_time in frame_times:
        center = np.searchsorted(events["time"], frame_time)
        first = max(center - events_per_frame // 2, 0)
        last = center + events_per_frame // 2

        flat_index = events["y"][first:last].astype(int) * camera["width"] + events["x"][first:last]
        counts = np.bincount(flat_index, minlength=num_pixels).astype(float)
        image = gaussian_filter(counts.reshape(camera["height"], camera["width"]), blur_sigma)

        brightest = np.percentile(image, 99.5)
        if brightest > 0:
            image = 255.0 * image / brightest
        frames.append(np.clip(image, 0, 255).astype(np.uint8))

    return np.array(frames)

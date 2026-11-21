"""Rotation, gyro bias, and time offset between the IMU and a camera.

Only angular velocities are used: the gyro, and the camera estimates from
camera_rotation.py. No calibration file or ground truth enters the fit.
"""

import numpy as np


def mean_gyro_at(imu_time, gyro, query_times, half_window):
    """Mean gyro reading over a window around each query time."""
    means = []
    for query_time in query_times:
        in_window = np.abs(imu_time - query_time) <= half_window
        means.append(gyro[in_window].mean(axis=0))
    return np.array(means)


def estimate_time_offset(
    camera_times, camera_rates, imu_time, gyro, half_window, max_offset=0.1, step=0.001
):
    """Finds the offset that best lines up |camera rate| with |gyro rate|.

    The norms do not depend on either frame or on the gyro unit, so this works before the
    rotation is known. The offset is added to the camera times: camera time t matches
    IMU time t + offset. Returns the offset, and all offsets with their correlations.

    The correlation is taken on ranks (Spearman), not on the values. A few failed frame
    pairs can report thousands of deg/s, and on values they alone set the correlation.
    """
    camera_speed = np.linalg.norm(camera_rates, axis=1)
    camera_rank = np.argsort(np.argsort(camera_speed))

    offsets = np.arange(-max_offset, max_offset + step / 2, step)
    correlations = []
    for offset in offsets:
        gyro_speed = np.linalg.norm(
            mean_gyro_at(imu_time, gyro, camera_times + offset, half_window), axis=1
        )
        gyro_rank = np.argsort(np.argsort(gyro_speed))
        correlations.append(np.corrcoef(camera_rank, gyro_rank)[0, 1])
    correlations = np.array(correlations)

    best_offset = offsets[np.argmax(correlations)]
    return best_offset, offsets, correlations


def is_offset_reliable(offsets, correlations, min_correlation=0.5):
    """An offset counts only if the peak is inside the search range and clearly correlated.

    A peak on the edge of the range, or a flat curve, means |camera| and |gyro| do not
    share enough structure, and the offset is a guess.
    """
    best = int(np.argmax(correlations))
    peak_inside = 0 < best < len(offsets) - 1
    return bool(peak_inside and correlations[best] >= min_correlation)


def orthogonal_fit(from_vectors, to_vectors):
    """Best rotation and best reflection mapping from_vectors onto to_vectors.

    Kabsch takes the SVD of the cross-covariance and forces the determinant to +1. Forcing
    it to -1 instead gives the best reflection. Comparing the two fits says whether the
    two sensors use axes of the same handedness.
    """
    cross_covariance = to_vectors.T @ from_vectors
    u, _, vt = np.linalg.svd(cross_covariance)
    natural_sign = np.sign(np.linalg.det(u @ vt))

    best_rotation = u @ np.diag([1.0, 1.0, natural_sign]) @ vt
    best_reflection = u @ np.diag([1.0, 1.0, -natural_sign]) @ vt
    return best_rotation, best_reflection


def fit_with_bias(gyro_rates, camera_rates, want_reflection, keep_fraction, num_rounds):
    """Orthogonal matrix M and gyro bias b with camera_rate = M (gyro_rate - b).

    The two are found in turns. With b fixed, the SVD fit gives M, a rotation or a
    reflection as asked. With M fixed, b is the mean of gyro - M^T camera. After each
    round the pairs with the largest residual are dropped, keeping keep_fraction of them.
    """
    gyro_bias = np.zeros(3)
    kept = np.ones(len(gyro_rates), dtype=bool)
    for _ in range(num_rounds):
        rotation, reflection = orthogonal_fit(gyro_rates[kept] - gyro_bias, camera_rates[kept])
        matrix = reflection if want_reflection else rotation

        # camera = M (gyro - b), so b = gyro - M^T camera, and row vectors give camera @ M
        gyro_bias = np.mean(gyro_rates[kept] - camera_rates[kept] @ matrix, axis=0)

        predicted = (gyro_rates - gyro_bias) @ matrix.T
        residuals = np.linalg.norm(camera_rates - predicted, axis=1)
        kept = residuals <= np.quantile(residuals, keep_fraction)

    return matrix, gyro_bias, kept, float(np.median(residuals[kept]))


def fit_camera_imu_rotation(gyro_rates, camera_rates, keep_fraction=0.7, num_rounds=10):
    """Rotation R_cam_imu and gyro bias b with camera_rate = R (gyro_rate - b).

    Trimming keeps frame pairs with bad tracks, or event windows where translation won,
    from pulling the fit. The bias matters, since MVSEC's gyro is off by about 1.5 deg/s
    while the drone turns at about 5 deg/s.

    The same fit is run with a reflection in place of the rotation. If the reflection
    fits better, the IMU axes are mirrored relative to the camera, and its matrix is the
    one returned. The result also gives how evenly the gyro directions cover 3D, as the
    ratio of the smallest to the largest singular value of the unit gyro directions. A
    ratio near zero means the motion turned about one axis only, and the rotation about
    that axis is not determined.
    """
    rotation, rotation_bias, rotation_kept, rotation_residual = fit_with_bias(
        gyro_rates, camera_rates, False, keep_fraction, num_rounds
    )
    reflection, reflection_bias, reflection_kept, reflection_residual = fit_with_bias(
        gyro_rates, camera_rates, True, keep_fraction, num_rounds
    )

    mirrored = reflection_residual < rotation_residual
    if mirrored:
        matrix, gyro_bias, kept = reflection, reflection_bias, reflection_kept
    else:
        matrix, gyro_bias, kept = rotation, rotation_bias, rotation_kept

    unbiased_gyro = gyro_rates[kept] - gyro_bias
    unit_gyro = unbiased_gyro / np.linalg.norm(unbiased_gyro, axis=1, keepdims=True)
    singular_values = np.linalg.svd(unit_gyro, compute_uv=False)

    return {
        "matrix": matrix,
        "gyro_bias": gyro_bias,
        "mirrored": bool(mirrored),
        "num_pairs": int(kept.sum()),
        "rotation_residual": rotation_residual,
        "reflection_residual": reflection_residual,
        "excitation_ratio": float(singular_values[-1] / singular_values[0]),
    }


def rotation_angle_degrees(rotation_a, rotation_b):
    """Angle of the rotation that takes rotation_b to rotation_a.

    Also works for two reflections, since their product is a rotation.
    """
    relative = rotation_a @ rotation_b.T
    cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def bootstrap_spread(gyro_rates, camera_rates, fitted_matrix, num_resamples=50, seed=0):
    """How far fits on resampled pairs land from the full fit, in degrees.

    The pairs are drawn again with replacement and the fit is repeated. The spread is a
    measure of uncertainty that needs no calibration file or ground truth.
    """
    rng = np.random.default_rng(seed)
    angles = []
    for _ in range(num_resamples):
        sample = rng.integers(0, len(gyro_rates), len(gyro_rates))
        resampled = fit_camera_imu_rotation(gyro_rates[sample], camera_rates[sample])
        angles.append(rotation_angle_degrees(resampled["matrix"], fitted_matrix))
    return np.array(angles)

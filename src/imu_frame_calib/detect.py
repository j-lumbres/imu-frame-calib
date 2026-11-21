"""Working out the conventions of a raw IMU recording from the data alone.

Nothing here reads a calibration file or ground truth. The checks are, in order:
    1. timestamp unit and sample rate, from the spacing between samples
    2. the quietest window, used as the static reference
    3. accelerometer unit and scale, from the magnitude of gravity
    4. which sensor axis points up, from the direction of gravity
    5. gyro unit and sign, by checking that the gyro turns gravity the way the
       accelerometer sees it turn

The accelerometer is assumed to report specific force, so it reads +9.81 m/s^2 along
the up axis at rest. A device that reports the gravity vector instead (the opposite
sign) looks exactly like one mounted upside down, and no IMU-only check can separate
the two.
"""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Rotation

STANDARD_GRAVITY = 9.81

# Seconds per unit for the timestamp units that datasets use
TIME_UNITS = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}

# Real IMUs run between 10 Hz and 10 kHz. The range spans exactly a factor of 1000,
# so only one of the time units above can put the median rate inside it.
MIN_RATE_HZ = 10.0
MAX_RATE_HZ = 10_000.0

GYRO_UNITS = {"rad/s": 1.0, "deg/s": np.pi / 180.0}

AXIS_NAMES = ["x", "y", "z"]


def detect_time_unit(time):
    """Returns the timestamp unit, its scale to seconds, and the sample rate in Hz."""
    median_step = np.median(np.diff(time))

    for unit_name, seconds_per_unit in TIME_UNITS.items():
        rate_hz = 1.0 / (median_step * seconds_per_unit)
        if MIN_RATE_HZ <= rate_hz < MAX_RATE_HZ:
            return unit_name, seconds_per_unit, rate_hz

    message = f"No time unit gives a rate between 10 Hz and 10 kHz (median step {median_step})"
    raise ValueError(message)


def find_quietest_window(accel, gyro, rate_hz, window_seconds=1.0):
    """Finds the window where the sensor moves least.

    Two things are measured per window. The accelerometer part is the standard deviation
    of |accel| divided by its mean. The gyro part is the mean of |gyro|. Each is divided
    by its median over all windows, so neither depends on the sensor units, and the two
    are added. The accelerometer alone misses a slow rotation, which keeps |accel| fixed.
    Returns the slice of samples and the accelerometer part of the chosen window.
    """
    window_length = int(round(window_seconds * rate_hz))
    accel_norm = np.linalg.norm(accel, axis=1)
    gyro_norm = np.linalg.norm(gyro, axis=1)

    window_starts = np.arange(0, len(accel_norm) - window_length + 1, max(1, window_length // 4))
    accel_scores = []
    gyro_scores = []
    for start in window_starts:
        accel_window = accel_norm[start : start + window_length]
        accel_scores.append(accel_window.std() / accel_window.mean())
        gyro_scores.append(gyro_norm[start : start + window_length].mean())
    accel_scores = np.array(accel_scores)
    gyro_scores = np.array(gyro_scores)

    combined_scores = accel_scores / np.median(accel_scores) + gyro_scores / np.median(gyro_scores)
    best = int(np.argmin(combined_scores))

    quiet_slice = slice(window_starts[best], window_starts[best] + window_length)
    return quiet_slice, accel_scores[best]


def detect_accel_unit(gravity_magnitude):
    """Decides between g and m/s^2, and returns how far gravity is from its true value.

    The unit closest on a log scale wins, since a scale error is a ratio, not an offset.
    """
    distance_to_g = abs(np.log(gravity_magnitude / 1.0))
    distance_to_meters = abs(np.log(gravity_magnitude / STANDARD_GRAVITY))

    if distance_to_g < distance_to_meters:
        unit_name = "g"
        meters_per_unit = STANDARD_GRAVITY
    else:
        unit_name = "m/s^2"
        meters_per_unit = 1.0

    # Percent difference between the measured magnitude and 1 g
    scale_error_percent = 100.0 * (gravity_magnitude * meters_per_unit / STANDARD_GRAVITY - 1.0)
    return unit_name, meters_per_unit, scale_error_percent


def detect_up_axis(gravity_vector):
    """Returns the sensor axis closest to up as (index, sign), and the tilt from it in degrees."""
    up_direction = gravity_vector / np.linalg.norm(gravity_vector)

    axis_index = int(np.argmax(np.abs(up_direction)))
    axis_sign = int(np.sign(up_direction[axis_index]))

    tilt_degrees = np.degrees(np.arccos(abs(up_direction[axis_index])))
    return axis_index, axis_sign, tilt_degrees


def integrate_gyro(gyro_rad, time_seconds):
    """Orientation of the sensor at every sample, relative to the first sample."""
    orientations = [Rotation.identity()]
    current = Rotation.identity()
    for i in range(1, len(time_seconds)):
        step_seconds = time_seconds[i] - time_seconds[i - 1]
        # Body-frame rates, so each small rotation is applied on the right
        current = current * Rotation.from_rotvec(gyro_rad[i - 1] * step_seconds)
        orientations.append(current)
    return Rotation.concatenate(orientations)


def check_gyro_against_gravity(
    accel,
    gyro,
    time_seconds,
    rate_hz,
    smoothing_seconds=0.1,
    window_seconds=0.5,
    min_turn_degrees=2.0,
):
    """Finds the gyro unit and sign that best explain how gravity turns in the sensor frame.

    Gravity is fixed in the world, so in the sensor frame it turns opposite to the sensor.
    Over each window the gyro is integrated and used to predict where gravity should end
    up, and the prediction is compared with where the smoothed accelerometer says it is.
    The candidate (unit, sign) with the smallest median error wins. A sign of -1 means the
    gyro turns the wrong way for the accelerometer axes, so the axes are mirrored.

    Only rotation about a horizontal axis moves gravity, so windows where gravity turned
    less than min_turn_degrees are skipped. The result also gives the error with no
    rotation at all, so a check that cannot beat it can be reported as unobservable.

    The gyro bias is not removed. Over a 0.5 s window a typical MEMS bias of 0.02 rad/s
    turns gravity by about 0.6 deg, and a quiet window that is not truly still gives a
    worse bias estimate than none.
    """
    # Averaging removes vibration and most of the short linear accelerations
    smoothing_length = max(1, int(round(smoothing_seconds * rate_hz)))
    smoothed_accel = uniform_filter1d(accel, smoothing_length, axis=0)
    gravity_direction = smoothed_accel / np.linalg.norm(smoothed_accel, axis=1, keepdims=True)

    window_length = int(round(window_seconds * rate_hz))
    last_start = len(time_seconds) - window_length - smoothing_length
    window_starts = np.arange(smoothing_length, last_start, window_length // 4)
    window_ends = window_starts + window_length

    start_directions = gravity_direction[window_starts]
    end_directions = gravity_direction[window_ends]

    # How far gravity turned in each window according to the accelerometer
    observed_cosine = np.clip(np.sum(start_directions * end_directions, axis=1), -1.0, 1.0)
    observed_turn_degrees = np.degrees(np.arccos(observed_cosine))
    used_windows = observed_turn_degrees > min_turn_degrees

    result = {
        "num_windows": int(used_windows.sum()),
        "no_rotation_error_degrees": float(np.median(observed_turn_degrees[used_windows]))
        if used_windows.any()
        else np.nan,
        "candidates": {},
    }
    if not used_windows.any():
        result["best_unit"] = None
        result["best_sign"] = None
        return result

    for unit_name, radians_per_unit in GYRO_UNITS.items():
        for sign in [1, -1]:
            gyro_rad = sign * radians_per_unit * gyro
            orientations = integrate_gyro(gyro_rad, time_seconds)

            # Rotation of the sensor from the start to the end of each window
            relative = orientations[window_starts].inv() * orientations[window_ends]

            # Gravity seen from the sensor turns the opposite way
            predicted_end = relative.inv().apply(start_directions)
            error_cosine = np.clip(np.sum(predicted_end * end_directions, axis=1), -1.0, 1.0)
            error_degrees = np.degrees(np.arccos(error_cosine))

            result["candidates"][(unit_name, sign)] = float(np.median(error_degrees[used_windows]))

    best_unit, best_sign = min(result["candidates"], key=result["candidates"].get)
    result["best_unit"] = best_unit
    result["best_sign"] = best_sign
    result["best_error_degrees"] = result["candidates"][(best_unit, best_sign)]
    return result


def is_gyro_check_conclusive(gyro_check, margin=0.75):
    """The answer counts only if the best candidate clearly beats two alternatives.

    It has to beat assuming no rotation at all, or the gyro explains nothing. It also has
    to beat the same unit with the opposite sign, or the data cannot tell which way the
    gyro turns, and the mirrored-axes answer would be a guess.
    """
    if gyro_check["best_unit"] is None:
        return False

    best_error = gyro_check["best_error_degrees"]
    no_rotation_error = gyro_check["no_rotation_error_degrees"]
    flipped_key = (gyro_check["best_unit"], -gyro_check["best_sign"])
    flipped_error = gyro_check["candidates"][flipped_key]

    beats_no_rotation = best_error < margin * no_rotation_error
    beats_flipped_sign = best_error < margin * flipped_error
    return beats_no_rotation and beats_flipped_sign


def inspect_imu(time, accel, gyro):
    """Runs every check on a raw recording and collects the answers in one dict."""
    time_unit, seconds_per_unit, rate_hz = detect_time_unit(time)
    time_seconds = (time - time[0]) * seconds_per_unit

    quiet_slice, quiet_score = find_quietest_window(accel, gyro, rate_hz)
    gravity_vector = accel[quiet_slice].mean(axis=0)
    gravity_magnitude = np.linalg.norm(gravity_vector)

    accel_unit, meters_per_unit, scale_error_percent = detect_accel_unit(gravity_magnitude)
    up_axis, up_sign, tilt_degrees = detect_up_axis(gravity_vector)

    gyro_check = check_gyro_against_gravity(accel, gyro, time_seconds, rate_hz)
    gyro_observable = is_gyro_check_conclusive(gyro_check)

    return {
        "num_samples": len(time),
        "duration_seconds": float(time_seconds[-1]),
        "time_unit": time_unit,
        "rate_hz": float(rate_hz),
        "quiet_window_seconds": (
            float(time_seconds[quiet_slice.start]),
            float(time_seconds[quiet_slice.stop - 1]),
        ),
        "quiet_window_score": float(quiet_score),
        "gravity_vector": gravity_vector,
        "accel_unit": accel_unit,
        "gravity_scale_error_percent": float(scale_error_percent),
        "up_axis": up_axis,
        "up_sign": up_sign,
        "up_tilt_degrees": float(tilt_degrees),
        "gyro_check": gyro_check,
        "gyro_observable": bool(gyro_observable),
    }


def format_report(report):
    """Turns the dict from inspect_imu into the text block printed for a recording."""
    up_name = ("+" if report["up_sign"] > 0 else "-") + AXIS_NAMES[report["up_axis"]]
    quiet_start, quiet_end = report["quiet_window_seconds"]
    gravity_text = np.array2string(report["gravity_vector"], precision=3)
    quiet_score = report["quiet_window_score"]
    scale_error = report["gravity_scale_error_percent"]

    lines = [
        f"samples          {report['num_samples']} over {report['duration_seconds']:.1f} s",
        f"timestamps       {report['time_unit']}, {report['rate_hz']:.1f} Hz",
        f"quiet window     {quiet_start:.1f} to {quiet_end:.1f} s (|a| std/mean {quiet_score:.4f})",
        f"gravity          {gravity_text}",
        f"accel unit       {report['accel_unit']}, gravity {scale_error:+.1f}% from 9.81 m/s^2",
        f"up axis          {up_name}, tilted {report['up_tilt_degrees']:.1f} deg",
    ]

    gyro_check = report["gyro_check"]
    if report["gyro_observable"]:
        mirrored = "no" if gyro_check["best_sign"] > 0 else "yes"
        lines.append(f"gyro unit        {gyro_check['best_unit']}")
        lines.append(f"mirrored axes    {mirrored}")
    else:
        lines.append("gyro unit        not observable from the IMU alone")
        lines.append("mirrored axes    not observable from the IMU alone")

    lines.append(
        f"gravity check    {gyro_check['num_windows']} windows, "
        f"no-rotation error {gyro_check['no_rotation_error_degrees']:.2f} deg"
    )
    for (unit_name, sign), error in gyro_check["candidates"].items():
        sign_text = "+" if sign > 0 else "-"
        lines.append(f"                 {sign_text}{unit_name:6s} error {error:.2f} deg")

    return "\n".join(lines)

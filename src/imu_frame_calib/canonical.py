"""Writing an IMU recording in one canonical frame, with orientation and a report.

Canonical body frame: the camera frame, x right, y down, z forward. Every camera
dataset already uses it, so two devices end up comparable no matter how their IMU
chips were mounted.

Canonical world frame: z up, and the camera's forward direction at the first sample
points along +x. Heading cannot be observed from a gyro and an accelerometer, so it is
fixed by this choice, the same way visual-inertial odometry fixes it.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from imu_frame_calib.detect import AXIS_NAMES, STANDARD_GRAVITY, integrate_gyro


def gyro_unit_from_camera(gyro_rates, camera_rates, gyro_bias, rotation_cam_imu):
    """Decides rad/s or deg/s from the size of the camera rates.

    The camera always measures rad/s. The median ratio of |camera| to |gyro| is close to
    1 for a gyro in rad/s and close to pi/180 for one in deg/s, so the nearer one on a
    log scale wins. This also works when the IMU-only check of detect.py cannot decide,
    as on a flying drone. Returns the unit name, radians per unit, and the ratio.
    """
    unbiased = (gyro_rates - gyro_bias) @ rotation_cam_imu.T
    gyro_speed = np.linalg.norm(unbiased, axis=1)
    camera_speed = np.linalg.norm(camera_rates, axis=1)

    moving = gyro_speed > np.quantile(gyro_speed, 0.25)
    ratio = np.median(camera_speed[moving] / gyro_speed[moving])

    distance_to_radians = abs(np.log(ratio / 1.0))
    distance_to_degrees = abs(np.log(ratio / (np.pi / 180.0)))
    if distance_to_radians < distance_to_degrees:
        return "rad/s", 1.0, float(ratio)
    return "deg/s", np.pi / 180.0, float(ratio)


def still_window_bias(gyro_in_window, radians_per_unit, max_std=0.01):
    """Gyro bias from the quiet window, but only if the sensor was truly still there.

    The bias fitted together with the rotation is needed for the rotation, but it also
    soaks up the camera's own errors. On VECtor, whose gyro is already corrected at the
    factory, removing it made the orientation drift by 28 deg over 44 s. A still window
    gives a direct reading instead. Still means the gyro noise in the window is under
    max_std rad/s on every axis, which a hand or an idling motor exceeds. Returns the
    bias in gyro units, or None when the window was not still.
    """
    noise = gyro_in_window.std(axis=0) * radians_per_unit
    if np.max(noise) >= max_std:
        return None
    return gyro_in_window.mean(axis=0)


def camera_axes_in_imu(rotation_cam_imu):
    """Names the IMU axis closest to each camera axis, for example right = -y.

    Row k of R_cam_imu is camera axis k written in IMU coordinates.
    """
    names = {}
    for camera_axis, label in enumerate(["right", "down", "forward"]):
        row = rotation_cam_imu[camera_axis]
        imu_axis = int(np.argmax(np.abs(row)))
        sign = "+" if row[imu_axis] > 0 else "-"
        angle = np.degrees(np.arccos(abs(row[imu_axis])))
        names[label] = (sign + AXIS_NAMES[imu_axis], float(angle))
    return names


def rotation_taking_vector_to_up(direction):
    """Smallest rotation that turns direction onto world +z."""
    direction = direction / np.linalg.norm(direction)
    up = np.array([0.0, 0.0, 1.0])
    axis = np.cross(direction, up)
    sine = np.linalg.norm(axis)
    cosine = np.dot(direction, up)
    if sine < 1e-9:
        if cosine > 0:
            return Rotation.identity()
        return Rotation.from_rotvec([np.pi, 0.0, 0.0])
    return Rotation.from_rotvec(axis / sine * np.arctan2(sine, cosine))


def orientation_in_world(time_seconds, gyro_body, up_in_body, quiet_index):
    """Orientation of the body in the canonical world frame at every sample.

    1. The gyro (already in the body frame, rad/s, bias removed) is integrated from the
       first sample, which gives each orientation relative to the first one.
    2. At the quiet window, the accelerometer gives the up direction in the body frame.
       That fixes roll and pitch there, with an arbitrary heading.
    3. The relative orientations carry this back to the first sample.
    4. The world is turned about z so the camera's forward axis points along +x at the
       first sample.

    Only the gyro moves the orientation after that, so roll and pitch drift with the gyro.
    """
    relative = integrate_gyro(gyro_body, time_seconds)

    # World-from-body at the quiet sample, with heading still arbitrary
    world_from_body_quiet = rotation_taking_vector_to_up(up_in_body)
    world_from_body_start = world_from_body_quiet * relative[quiet_index].inv()

    # Heading of the camera's forward axis (body +z) at the first sample
    forward_in_world = world_from_body_start.apply([0.0, 0.0, 1.0])
    heading = np.arctan2(forward_in_world[1], forward_in_world[0])
    level_heading = Rotation.from_rotvec([0.0, 0.0, -heading])

    return level_heading * world_from_body_start * relative


def write_canonical_csv(path, time_seconds, accel_body, gyro_body, orientations, header_lines):
    """Writes time (s), accel (m/s^2), gyro (rad/s), and the world-from-body quaternion."""
    quaternions = orientations.as_quat()  # x, y, z, w
    columns = np.column_stack([time_seconds, accel_body, gyro_body, quaternions])

    header = "\n".join(header_lines)
    header += "\ntime_s,ax,ay,az,gx,gy,gz,qx,qy,qz,qw"
    np.savetxt(path, columns, delimiter=",", header=header, fmt="%.9f", comments="# ")


def format_full_report(
    name, imu_report, fit, gyro_unit, axes, offset, offset_reliable, spread, output_bias
):
    """One text block with everything found for a recording."""
    up_name = ("+" if imu_report["up_sign"] > 0 else "-") + AXIS_NAMES[imu_report["up_axis"]]
    bias_text = np.array2string(fit["gyro_bias"], precision=4)

    lines = [
        name,
        f"  timestamps       {imu_report['time_unit']}, {imu_report['rate_hz']:.1f} Hz",
        f"  accelerometer    {imu_report['accel_unit']}, gravity "
        f"{imu_report['gravity_scale_error_percent']:+.1f}% from {STANDARD_GRAVITY} m/s^2",
        f"  up axis          {up_name}, tilted {imu_report['up_tilt_degrees']:.1f} deg at rest",
        f"  gyro unit        {gyro_unit[0]} (|camera| / |gyro| = {gyro_unit[2]:.3f})",
        f"  gyro bias (fit)  {bias_text} (gyro units, IMU axes)",
        f"  mirrored axes    {'yes' if fit['mirrored'] else 'no'}",
    ]
    for label in ["right", "down", "forward"]:
        imu_axis, angle = axes[label]
        lines.append(f"  camera {label:8s} IMU {imu_axis}, {angle:.1f} deg off")
    if output_bias is None:
        lines.append("  bias removed     none (no still period)")
    else:
        still_text = np.array2string(output_bias, precision=4)
        lines.append(f"  bias removed     {still_text} (still period mean)")
    if offset_reliable:
        lines.append(f"  time offset      {1000 * offset:+.0f} ms (camera t = IMU t - offset)")
    else:
        lines.append("  time offset      not found, 0 used")
    lines.append(
        f"  fit              {fit['num_pairs']} pairs, excitation {fit['excitation_ratio']:.2f}, "
        f"bootstrap spread {np.median(spread):.2f} deg (90th pct {np.percentile(spread, 90):.2f})"
    )
    return "\n".join(lines)

"""Camera data for MVSEC and VECtor: intrinsics, frames, and events.

A camera is a dict with
    width, height    image size in pixels
    K                3x3 intrinsic matrix
    distortion       distortion coefficients
    model            "equidistant" (fisheye) or "radtan"

Events are a dict with time in seconds on the dataset clock, x and y in pixels, and
polarity as +1 or -1. Times stay in seconds so they line up with the IMU without any
conversion.
"""

from pathlib import Path

import cv2
import numpy as np
import yaml
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

MVSEC_EVENT_TOPIC = "/davis/left/events"
MVSEC_FRAME_TOPIC = "/davis/left/image_raw"


def read_mvsec_camera(camchain_path):
    with open(camchain_path) as file:
        camchain = yaml.safe_load(file)
    cam0 = camchain["cam0"]

    fx, fy, cx, cy = cam0["intrinsics"]
    width, height = cam0["resolution"]
    return {
        "width": width,
        "height": height,
        "K": np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]),
        "distortion": np.array(cam0["distortion_coeffs"]),
        "model": cam0["distortion_model"],
    }


def read_vector_event_camera(intrinsic_yaml_path):
    with open(intrinsic_yaml_path) as file:
        calibration = yaml.safe_load(file)

    # VECtor writes a ROS camera_info file, where plumb_bob is the radtan model
    return {
        "width": calibration["image_width"],
        "height": calibration["image_height"],
        "K": np.array(calibration["camera_matrix"]["data"]).reshape(3, 3),
        "distortion": np.array(calibration["distortion_coefficients"]["data"][:4]),
        "model": "radtan",
    }


def read_vector_rotation_event_imu(camera_imu_yaml_path, joint_camera_yaml_path):
    """Published rotation from the VECtor IMU frame to the left event camera frame.

    The IMU is calibrated against the left regular camera (cam0), and the event camera
    (cam2) against cam0, so the chain is R_event_imu = R_cam0_cam2^T R_cam0_imu.
    """
    with open(camera_imu_yaml_path) as file:
        camera_imu = yaml.safe_load(file)
    with open(joint_camera_yaml_path) as file:
        joint = yaml.safe_load(file)

    rotation_cam0_imu = np.array(camera_imu["cam0"]["T_cam_imu"])[:3, :3]
    rotation_cam0_event = np.array(joint["cam2"]["T_cam0_cam2"]).reshape(4, 4)[:3, :3]
    return rotation_cam0_event.T @ rotation_cam0_imu


def pixels_to_normalized(camera, x, y):
    """Undistorts pixel coordinates to the normalized image plane (z = 1)."""
    points = np.stack([x, y], axis=1).astype(np.float64).reshape(-1, 1, 2)

    if camera["model"] == "equidistant":
        undistorted = cv2.fisheye.undistortPoints(points, camera["K"], camera["distortion"])
    else:
        undistorted = cv2.undistortPoints(points, camera["K"], camera["distortion"])

    return undistorted.reshape(-1, 2)


def normalized_pixel_lookup(camera):
    """Normalized coordinates of every pixel, so events can be undistorted by indexing."""
    columns, rows = np.meshgrid(np.arange(camera["width"]), np.arange(camera["height"]))
    normalized = pixels_to_normalized(camera, columns.ravel(), rows.ravel())
    return normalized.reshape(camera["height"], camera["width"], 2)


def read_mvsec_frames(data_bag_path):
    """Left DAVIS grayscale frames and their times in seconds."""
    typestore = get_typestore(Stores.ROS1_NOETIC)

    frames = []
    times = []
    with AnyReader([Path(data_bag_path)], default_typestore=typestore) as reader:
        connections = [c for c in reader.connections if c.topic == MVSEC_FRAME_TOPIC]
        for connection, _, raw_message in reader.messages(connections=connections):
            message = reader.deserialize(raw_message, connection.msgtype)
            image = np.frombuffer(message.data, dtype=np.uint8)
            frames.append(image.reshape(message.height, message.width))
            times.append(message.header.stamp.sec + message.header.stamp.nanosec * 1e-9)

    return np.array(frames), np.array(times)


def read_mvsec_events(data_bag_path, cache_path):
    """Left DAVIS events. Reading the bag takes about 10 s, so the result is cached."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        cached = np.load(cache_path)
        return {key: cached[key] for key in cached.files}

    typestore = get_typestore(Stores.ROS1_NOETIC)

    times = []
    xs = []
    ys = []
    polarities = []
    with AnyReader([Path(data_bag_path)], default_typestore=typestore) as reader:
        connections = [c for c in reader.connections if c.topic == MVSEC_EVENT_TOPIC]
        for connection, _, raw_message in reader.messages(connections=connections):
            message = reader.deserialize(raw_message, connection.msgtype)
            for event in message.events:
                times.append(event.ts.sec + event.ts.nanosec * 1e-9)
                xs.append(event.x)
                ys.append(event.y)
                polarities.append(1 if event.polarity else -1)

    events = {
        "time": np.array(times),
        "x": np.array(xs, dtype=np.int16),
        "y": np.array(ys, dtype=np.int16),
        "polarity": np.array(polarities, dtype=np.int8),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **events)
    return events


def read_vector_events(event_hdf5_path, start_seconds, end_seconds):
    """VECtor events between two Unix times in seconds.

    VECtor stores event times in microseconds relative to t_offset, and ms_to_idx[k] is
    the index of the first event at or after millisecond k, so a time range can be read
    without loading all 111 million events.
    """
    # VECtor compresses events with Zstandard, which h5py reads once hdf5plugin is imported
    import h5py
    import hdf5plugin  # noqa: F401

    with h5py.File(event_hdf5_path, "r") as file:
        offset_us = int(file["t_offset"][0])
        ms_to_idx = file["ms_to_idx"]
        num_events = file["events/t"].shape[0]

        start_ms = max(int((start_seconds * 1e6 - offset_us) // 1000), 0)
        end_ms = int((end_seconds * 1e6 - offset_us) // 1000) + 1
        first = int(ms_to_idx[start_ms]) if start_ms < len(ms_to_idx) else num_events
        last = int(ms_to_idx[end_ms]) if end_ms < len(ms_to_idx) else num_events

        time_us = file["events/t"][first:last].astype(np.int64) + offset_us
        x = file["events/x"][first:last].astype(np.int16)
        y = file["events/y"][first:last].astype(np.int16)
        polarity = file["events/p"][first:last].astype(np.int8) * 2 - 1

    return {"time": time_us * 1e-6, "x": x, "y": y, "polarity": polarity}

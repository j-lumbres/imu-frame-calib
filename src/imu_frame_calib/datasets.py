"""Raw IMU loaders for MVSEC and VECtor.

The loaders return the numbers exactly as each dataset stores them, with no unit
conversion and no change of axes. Working those out is the job of detect.py.

Each loader returns a dict with
    time     raw timestamps, shape (N,)
    accel    accelerometer, shape (N, 3)
    gyro     gyroscope, shape (N, 3)
"""

from pathlib import Path

import numpy as np
import yaml
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

MVSEC_IMU_TOPIC = "/davis/left/imu"


def read_mvsec_imu(data_bag_path):
    """Reads the left DAVIS IMU from an MVSEC data bag."""
    typestore = get_typestore(Stores.ROS1_NOETIC)

    rows = []
    with AnyReader([Path(data_bag_path)], default_typestore=typestore) as reader:
        imu_connections = [c for c in reader.connections if c.topic == MVSEC_IMU_TOPIC]
        for connection, _, raw_message in reader.messages(connections=imu_connections):
            message = reader.deserialize(raw_message, connection.msgtype)
            stamp = message.header.stamp
            accel = message.linear_acceleration
            gyro = message.angular_velocity
            rows.append(
                [
                    stamp.sec + stamp.nanosec * 1e-9,
                    accel.x,
                    accel.y,
                    accel.z,
                    gyro.x,
                    gyro.y,
                    gyro.z,
                ]
            )

    rows = np.array(rows)
    return {"time": rows[:, 0], "accel": rows[:, 1:4], "gyro": rows[:, 4:7]}


def read_vector_imu(imu_txt_path):
    """Reads a VECtor <sequence>.synced.imu.txt file.

    Columns are time, gyro xyz, accel xyz, then an orientation quaternion (x, y, z, w)
    that the IMU's own filter computes. The quaternion is kept but never used by the
    detectors, since most devices do not provide one.
    """
    rows = np.loadtxt(imu_txt_path, comments="#")
    return {
        "time": rows[:, 0],
        "gyro": rows[:, 1:4],
        "accel": rows[:, 4:7],
        "quaternion": rows[:, 7:11],
    }


def read_mvsec_rotation_cam_imu(camchain_path):
    """Published rotation from the left DAVIS IMU frame to the left DAVIS camera frame."""
    with open(camchain_path) as file:
        camchain = yaml.safe_load(file)
    transform_cam_imu = np.array(camchain["cam0"]["T_cam_imu"])
    return transform_cam_imu[:3, :3]


def read_vector_rotation_cam_imu(camera_imu_yaml_path):
    """Published rotation from the VECtor IMU frame to the left regular camera frame.

    VECtor calibrates the IMU against the regular cameras only. Reaching the event
    camera needs the joint camera calibration, which comes in a later step.
    """
    with open(camera_imu_yaml_path) as file:
        calibration = yaml.safe_load(file)
    transform_cam_imu = np.array(calibration["cam0"]["T_cam_imu"])
    return transform_cam_imu[:3, :3]

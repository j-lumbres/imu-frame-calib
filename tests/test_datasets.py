"""Checks on the real recordings. Skipped when the data is not in data/raw/."""

import os
from pathlib import Path

import numpy as np
import pytest

from imu_frame_calib.cameras import (
    pixels_to_normalized,
    read_mvsec_camera,
    read_vector_event_camera,
    read_vector_events,
    read_vector_rotation_event_imu,
)
from imu_frame_calib.datasets import (
    read_mvsec_imu,
    read_mvsec_rotation_cam_imu,
    read_vector_imu,
    read_vector_rotation_cam_imu,
)
from imu_frame_calib.detect import inspect_imu

RAW_DIR = Path(os.environ.get("IMU_RAW_DIR", Path(__file__).parent.parent / "data" / "raw"))
MVSEC_BAG = RAW_DIR / "mvsec" / "indoor_flying4_data.bag"
MVSEC_CAMCHAIN = RAW_DIR / "mvsec" / "calib" / "camchain_imucam_indoor_flying.yaml"
VECTOR_IMU = RAW_DIR / "vector" / "school_scooter1.synced.imu.txt"
VECTOR_CAMERA_IMU = RAW_DIR / "vector" / "calib" / "large_scale_camera_imu_extrinsic_results1.yaml"

needs_mvsec = pytest.mark.skipif(not MVSEC_BAG.exists(), reason="MVSEC bag not in data/raw/")
needs_vector = pytest.mark.skipif(not VECTOR_IMU.exists(), reason="VECtor IMU not in data/raw/")


def camera_up_in_imu_frame(rotation_cam_imu):
    # Camera frames have y pointing down, so up is -y, taken back into the IMU frame
    return rotation_cam_imu.T @ np.array([0.0, -1.0, 0.0])


@needs_mvsec
def test_mvsec_report():
    imu = read_mvsec_imu(MVSEC_BAG)
    report = inspect_imu(imu["time"], imu["accel"], imu["gyro"])

    assert report["time_unit"] == "s"
    assert report["rate_hz"] == pytest.approx(1000.0, rel=0.01)
    assert report["accel_unit"] == "m/s^2"
    assert (report["up_axis"], report["up_sign"]) == (1, -1)

    # A multirotor's accelerometer follows its thrust, not gravity, once it flies
    assert not report["gyro_observable"]


@needs_vector
def test_vector_report():
    imu = read_vector_imu(VECTOR_IMU)
    report = inspect_imu(imu["time"], imu["accel"], imu["gyro"])

    assert report["time_unit"] == "s"
    assert report["rate_hz"] == pytest.approx(200.0, rel=0.01)
    assert report["accel_unit"] == "m/s^2"
    assert (report["up_axis"], report["up_sign"]) == (2, 1)
    assert report["gyro_observable"]
    assert report["gyro_check"]["best_unit"] == "rad/s"
    assert report["gyro_check"]["best_sign"] == 1


@needs_mvsec
def test_mvsec_up_axis_agrees_with_published_calibration():
    rotation_cam_imu = read_mvsec_rotation_cam_imu(MVSEC_CAMCHAIN)
    camera_up = camera_up_in_imu_frame(rotation_cam_imu)
    assert int(np.argmax(np.abs(camera_up))) == 1
    assert np.sign(camera_up[1]) == -1


@needs_vector
def test_vector_up_axis_agrees_with_published_calibration():
    rotation_cam_imu = read_vector_rotation_cam_imu(VECTOR_CAMERA_IMU)
    camera_up = camera_up_in_imu_frame(rotation_cam_imu)
    assert int(np.argmax(np.abs(camera_up))) == 2
    assert np.sign(camera_up[2]) == 1


VECTOR_EVENTS = RAW_DIR / "vector" / "school_scooter1.synced.left_event.hdf5"
VECTOR_JOINT = RAW_DIR / "vector" / "calib" / "large_scale_joint_camera_extrinsic_results.yaml"
VECTOR_EVENT_INTRINSICS = RAW_DIR / "vector" / "calib" / "left_event_camera_intrinsic_results.yaml"

needs_vector_events = pytest.mark.skipif(
    not VECTOR_EVENTS.exists(), reason="VECtor events not in data/raw/"
)


@needs_vector_events
def test_vector_events_cover_the_requested_time():
    imu = read_vector_imu(VECTOR_IMU)
    start = imu["time"][0] + 10.0
    events = read_vector_events(VECTOR_EVENTS, start, start + 0.05)

    assert len(events["time"]) > 10_000
    assert events["time"][0] >= start - 1e-3
    assert events["time"][-1] <= start + 0.05 + 1e-3
    assert set(np.unique(events["polarity"])) <= {-1, 1}


@needs_vector_events
def test_vector_event_camera_chain_is_a_rotation():
    rotation_event_imu = read_vector_rotation_event_imu(VECTOR_CAMERA_IMU, VECTOR_JOINT)
    camera = read_vector_event_camera(VECTOR_EVENT_INTRINSICS)

    assert np.allclose(rotation_event_imu @ rotation_event_imu.T, np.eye(3), atol=1e-6)
    assert (camera["width"], camera["height"]) == (640, 480)


@needs_mvsec
def test_mvsec_undistortion_keeps_the_center_fixed():
    camera = read_mvsec_camera(MVSEC_CAMCHAIN)
    center_x = camera["K"][0, 2]
    center_y = camera["K"][1, 2]

    normalized = pixels_to_normalized(camera, np.array([center_x]), np.array([center_y]))

    assert np.allclose(normalized, 0.0, atol=1e-9)

"""Checks on the real recordings. Skipped when the data is not in data/raw/."""

import os
from pathlib import Path

import numpy as np
import pytest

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

# IMU frame self-calibration

This is a work in progress. Every dataset and device stores its IMU differently. Gravity can sit on any axis with either sign, acceleration comes in g or m/s², rates in deg/s or rad/s, and timestamps in seconds, microseconds, or nanoseconds. This repository works those conventions out from the raw data, without a calibration file or ground truth, so that any IMU can be put in one frame.

The plan is to recover the full IMU frame by matching the gyro against the rotation a camera sees, from events or from frames. The first part, below, uses the IMU alone.

## What the IMU alone gives

`imu_frame_calib.detect.inspect_imu` runs five checks in order.

1. The timestamp unit is the one that puts the median sample rate between 10 Hz and 10 kHz. That range spans a factor of 1000, so only one unit fits.
2. The quiet window is the 1 s window where |accel| varies least and |gyro| is smallest, each relative to its median over the recording.
3. The accelerometer unit is g or m/s², whichever is closer on a log scale to the magnitude of gravity in the quiet window. The distance from 9.81 m/s² is reported as a scale error.
4. The up axis is the sensor axis closest to the mean accelerometer reading in the quiet window.
5. The gyro unit and sign come from checking that the gyro turns gravity the way the accelerometer sees it turn. Over 0.5 s windows the gyro is integrated under each of four candidates (±rad/s, ±deg/s), and the candidate with the smallest median error between predicted and observed gravity wins. A negative sign means the gyro turns the wrong way for the accelerometer axes, so the axes are mirrored.

| | MVSEC `indoor_flying4` | VECtor `school_scooter1` |
|---|---|---|
| Platform | DAVIS IMU on a hexacopter | Xsens IMU on a scooter |
| Timestamps | s, 1001 Hz | s, 200 Hz |
| Accelerometer | m/s², gravity 10.6% low | m/s², gravity 1.2% low |
| Up axis | −y, tilted 16.1° | +z, tilted 17.3° |
| Gyro unit and mirrored axes | not observable | rad/s, not mirrored |
| Gravity from camera up (published calibration) | 16.9° | 16.8° |

The last row is only a check. In both datasets the detected up axis matches the up axis of the camera in the published camera-IMU calibration. The angle between them is the tilt of the camera at the start of the recording, and for MVSEC it agrees with the 16.9° tilt of the ground-truth frame.

![Quiet window and gravity check](figures/01_quiet_window_and_gravity_check.png)

The gravity check fails on MVSEC, and that is expected. Once a multirotor flies, its accelerometer measures thrust and drag, which stay close to the body's vertical axis, so the reading barely turns when the drone tilts. No candidate beats assuming no rotation at all (2.68° against 2.69°). On the scooter the accelerometer does follow gravity, and +rad/s (2.74°) beats both no rotation (4.15°) and −rad/s (6.21°). The check only gives an answer when the best candidate is at least 25% better than both of those.

Two things cannot be found from an IMU alone. A device that reports the gravity vector instead of specific force looks exactly like one mounted upside down. Rotation about the vertical never moves gravity, so the forward axis and the heading stay unknown. The camera step is for those.

## Tests

```
pip install -e ".[dev]"
pytest
```

`tests/test_detect.py` builds a synthetic recording and rewrites it under all 48 signed axis permutations (24 rotations and 24 reflections), and in every case checks the up axis and whether the axes are mirrored. `tests/test_datasets.py` needs the recordings in `data/raw/` and is skipped without them.

## Data

| Dataset | Files in `data/raw/` |
|---|---|
| [MVSEC](https://daniilidis-group.github.io/mvsec/) | `mvsec/indoor_flying4_data.bag`, `mvsec/calib/camchain_imucam_indoor_flying.yaml` |
| [VECtor](https://star-datasets.github.io/vector/) | `vector/school_scooter1.synced.imu.txt`, `vector/calib/large_scale_camera_imu_extrinsic_results1.yaml` |

## License

The code is MIT licensed. The repository holds no dataset files. The figure and the notebook outputs are computed from MVSEC and VECtor data, see [ATTRIBUTION.md](ATTRIBUTION.md).

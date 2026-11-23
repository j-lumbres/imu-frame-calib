# IMU frame self-calibration

Every dataset and device stores its IMU differently. Gravity can sit on any axis with either sign, acceleration comes in g or m/s², rates in deg/s or rad/s, and timestamps in seconds, microseconds, or nanoseconds. This repository works those conventions out from the raw data, without a calibration file or ground truth, so that any IMU can be put in one frame. The IMU alone gives the units and the up axis. Matching the gyro against the rotation a camera sees, from events or from frames, gives the rest of the frame.

![Events warped under the raw IMU axes and under the recovered rotation](figures/06_hero.png)

Events over 30 ms, warped with the gyro. Read as camera axes, the raw IMU axes blur the image further (variance 1.14 against 1.44 with no warp on `sofa_fast1`), while the recovered rotation sharpens it (2.30). The right panels repeat this for all 48 signed axis conventions over the 20 fastest moments of each sequence.

| | MVSEC `indoor_flying4` (frames) | VECtor `sofa_fast1` (events) | VECtor `school_scooter1` (events) |
|---|---|---|---|
| IMU to camera rotation, error against published | 1.52° | 3.16° | 2.12° |
| Orientation, median error against motion capture | | 0.86° | 0.90° |

Ground truth and the published calibrations are used only to score these results.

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

## Camera angular velocity

`imu_frame_calib.camera_rotation` estimates how fast the camera turns, in its own frame, from frames or from events. The next section matches this against the gyro. To check the estimates here, the gyro is turned into the camera frame with the published calibration, which the method itself never sees.

**Frames.** Corners are tracked with Lucas-Kanade between frames four apart (about 127 ms on MVSEC), undistorted to unit bearing vectors, and fitted with two models. The pure rotation model is RANSAC over Kabsch on two-point samples. If its median residual is under 1 px, the camera barely translated and that rotation is kept. Otherwise the essential matrix is used, since translation would bias the pure rotation fit. The essential matrix cannot be used alone, because with no translation it is undefined and returns arbitrary rotations. On MVSEC the pure rotation model is kept for 28% of frame pairs, most of them in the 5 s before take-off.

**Events.** Rotational contrast maximization warps each event bearing back to the window's middle time with a candidate angular velocity $\omega$, using $\dot{b} = -\omega \times b$, accumulates the warped events into an image, and searches (Nelder-Mead) for the $\omega$ that maximizes the image variance. Windows hold a fixed number of events. On synthetic events from a rotating camera it recovers $\omega$ to within 0.01 rad/s.

| Data | Estimates | Median error (deg/s) | Correlation x / y / z | Gyro spread x / y / z (deg/s) |
|---|---|---|---|---|
| MVSEC frames | 619 | 2.1 | 0.77 / 0.69 / 0.88 | 3.2 / 2.2 / 3.8 |
| MVSEC events | 67 | 63.5 | 0.38 / 0.48 / 0.59 | 3.7 / 2.8 / 4.5 |
| VECtor `school_scooter1` events | 98 | 19.5 | 0.24 / 0.78 / 0.27 | 4.9 / 20.9 / 6.4 |
| VECtor `sofa_fast1` events (handheld) | 94 | 33.6 | 0.96 / 0.97 / 0.96 | 39.3 / 54.4 / 64.2 |

![Camera angular velocity against the calibrated gyro](figures/02_camera_angular_velocity.png)

Frames work. Events follow the gyro only where rotation dominates, and even then they overestimate it. Contrast maximization with a rotation-only warp has no way to tell rotation from translation, so it explains whatever flow it sees as rotation. The hexacopter turns at about 5 deg/s while flying close to the floor and walls, so the flow from translation is many times larger, and the optimizer settles on 50 to 100 deg/s. In windows of 15,000 to 30,000 events the wrong $\omega$ gives 1.2 to 1.8 times the contrast of the gyro's $\omega$, so the failure is in the model, not the optimizer. On the scooter the yaw rate (camera y) reaches 50 deg/s and is tracked (correlation 0.78), while pitch and roll, which stay under 7 deg/s, are swamped by the forward motion.

The handheld `sofa_fast1` sequence turns at a median of 76 deg/s, and all three axes now follow the gyro (correlation 0.96 to 0.97). The estimates are still 1.24 times too large in the median, and the error tracks the camera's speed from ground truth (correlation 0.83) more than its rotation rate (0.54). A hand turns the rig about the wrist or elbow, behind the camera, so every rotation also moves the camera sideways, here 0.58 m per radian in the median, about a sofa roughly a meter away. That sideways motion makes flow in the same direction as the rotation, and the overestimate grows with it, from 1.10 below 0.3 m/rad to 1.41 above 0.6 m/rad. Ground truth is used only for this check.

## Camera-IMU rotation

`imu_frame_calib.align` puts the gyro and the camera estimates together. No calibration file or ground truth enters it.

1. **Time offset.** The magnitude of the camera rate is correlated with the magnitude of the gyro rate over offsets of ±100 ms. Magnitudes do not depend on either frame or on the gyro unit, so this works before the rotation is known. The correlation is taken on ranks, since a few failed frame pairs can report thousands of deg/s. The offset counts only if the peak is inside the range and the correlation is at least 0.5. Otherwise 0 is used and the report says so.
2. **Rotation and gyro bias.** The model is $\omega_{cam} = R(\omega_{gyro} - b)$. With $b$ fixed, Kabsch gives $R$. With $R$ fixed, $b$ is the mean of $\omega_{gyro} - R^\top \omega_{cam}$. The two alternate for 10 rounds, and each round keeps the 70% of pairs with the smallest residual.
3. **Mirrored axes.** The same fit is run with $R$ forced to be a reflection (determinant −1). Whichever fits better wins.
4. **Checks.** Excitation is the ratio of the smallest to the largest singular value of the gyro directions, near 0 when the motion turned about one axis only. A bootstrap over the pairs gives the spread of the fit.

| | MVSEC frames | VECtor `sofa_fast1` events (CMax) | VECtor `school_scooter1` events (CMax) |
|---|---|---|---|
| Time offset | +2 ms (correlation 0.86) | −8 ms (0.93) | not found (0.27) |
| Residual, rotation / reflection (deg/s) | 0.87 / 1.53 | 18.96 / 40.49 | 13.26 / 15.05 |
| Mirrored | no | no | no |
| Excitation | 0.64 | 0.53 | 0.54 |
| Bootstrap spread, median / 90th percentile | 1.71° / 3.12° | 2.66° / 6.24° | 9.63° / 28.19° |
| **Error against published rotation** | **1.52°** | **11.41°** | **12.90°** |

![Time offset and the MVSEC fit](figures/03_offset_and_fit.png)

On MVSEC frames the rotation lands 1.52° from the published one, inside its own bootstrap spread. The gyro bias comes out as (−0.94, −1.29, −0.56) deg/s, against (−0.86, −1.28, −0.56) deg/s averaged over the 3.5 s before take-off when the drone sat still. The bias matters here, because the drone turns at about 5 deg/s, and fitting without it gave errors up to 6°.

With contrast maximization (CMax) the two event results fail in different ways. On the scooter the method knows it failed, since the offset curve is flat and the bootstrap spread reaches 28°. On `sofa_fast1` it does not. The offset is clear, the spread is under 3°, and the answer is still 11° off. The error is the translation bias described in the previous section, shared by every pair. The pivot of the hand is not on the optical axis, so translation mixes the axes of the camera rate as well as scaling them, and part of that mixing looks to Kabsch like a rotation. Trimming and the bootstrap cannot see a bias that every pair shares.

The fit treats every axis convention the same way. With the gyro rewritten under each of the 48 signed axis permutations, all three datasets return the same error as above, and the mirrored flag is right in all 144 cases.

## Event frames

The essential matrix separates rotation from translation where rotation-only CMax cannot, so the event camera is given the frame path. `camera_rotation.event_frames` counts 40,000 events around each time (about 10 ms on `sofa_fast1`, 14 ms on the scooter), blurs the counts slightly, and scales them to 8 bits. Frames are made at 60 Hz and compared two apart (33 ms) with the same corner tracking and model switch as MVSEC.

| | VECtor `sofa_fast1` event frames | VECtor `school_scooter1` event frames |
|---|---|---|
| Rate estimates, kept in fit | 2319, 1623 | 2551, 1786 |
| Time offset | −9 ms (correlation 0.91) | +7 ms (0.69) |
| Residual, rotation / reflection (deg/s) | 13.11 / 29.45 | 5.25 / 8.55 |
| Excitation | 0.55 | 0.64 |
| Bootstrap spread, median / 90th percentile | 0.44° / 0.55° | 0.75° / 1.10° |
| **Error against published rotation** | **3.16°** (CMax 11.41°) | **2.12°** (CMax 12.90°) |

![Event frames against the fitted gyro](figures/04_event_frames_fit.png)

Event frames cut the error by a factor of 3.6 on the handheld sequence and 6.1 on the scooter, and the scooter offset, which CMax could not find, now has a clear peak. Both errors are still larger than their bootstrap spreads, so 2 to 3° of the error is shared by every pair. The rates about camera x and y come out 1.06 to 1.2 times the calibrated gyro while z is near 1.0, and that ratio no longer grows with how far the camera moves per radian turned. A scale that touches x and y but not z is what a focal length error would cause, so the event camera intrinsics, or the published calibration itself, may account for the rest. That has not been tested.

## Canonical output

`imu_frame_calib.canonical` writes a recording in one frame that does not depend on how the IMU was mounted.

- **Body frame** is the camera frame, x right, y down, z forward.
- **World frame** has z up, and the camera's forward axis points along +x at the first sample. Heading cannot be observed from a gyro and an accelerometer, so this choice fixes it, as visual-inertial odometry does.
- **Units** are seconds, m/s², and rad/s. The gyro unit comes from the camera. The median of |camera rate| / |gyro rate| is near 1 for rad/s and near π/180 for deg/s. This settles MVSEC, where the IMU alone could not.
- **Orientation** is the gyro integrated from the first sample. Roll and pitch are set at the quiet window from the accelerometer and carried back to the start. The heading is then turned to zero.

Each output is a CSV with time, acceleration, angular velocity, and the world-from-body quaternion, and the full report in its header.

```
VECtor school_scooter1 (event frames)
  timestamps       s, 200.0 Hz
  accelerometer    m/s^2, gravity -1.2% from 9.81 m/s^2
  up axis          +z, tilted 17.3 deg at rest
  gyro unit        rad/s (|camera| / |gyro| = 1.130)
  gyro bias (fit)  [ 0.0006 -0.0079 -0.0112] (gyro units, IMU axes)
  mirrored axes    no
  camera right    IMU -y, 2.4 deg off
  camera down     IMU -z, 2.7 deg off
  camera forward  IMU +x, 1.2 deg off
  bias removed     none (no still period)
  time offset      +7 ms (camera t = IMU t - offset)
  fit              1786 pairs, excitation 0.64, bootstrap spread 0.75 deg (90th pct 1.10)
```

The fitted gyro bias is not removed from the output unless a still period confirms it. The fit needs a bias term to find the rotation, but the term also absorbs the camera's own errors. VECtor's gyro is already corrected at the factory, and removing the fitted 0.6 deg/s bias made the scooter's orientation drift by 28° over 44 s. The output therefore removes the mean of the quiet window, and only when the gyro noise there is under 0.01 rad/s on every axis. MVSEC passes (0.006 rad/s before take-off). The hand-held sofa (0.015) and the idling scooter (0.036) do not, so nothing is removed for them.

![Orientation in the canonical frame](figures/05_orientation.png)

Ground truth checks the result. The rotation since the first sample does not depend on the choice of body or world frame, so it can be compared with motion capture directly. The median error is 0.86° on `sofa_fast1` and 0.90° on `school_scooter1`, and the scooter ends at 56.9° against 57.2° after 44 s and two half turns.

## Tests

```
pip install -e ".[dev]"
pytest
```

`tests/test_canonical.py` checks the canonical frame, the gyro unit from the camera, the still-period rule, and the CSV. `tests/test_align.py` recovers a known rotation, gyro bias, and time offset from synthetic rates under all 48 axis conventions, with outliers and with single-axis motion. `tests/test_camera_rotation.py` checks Kabsch, the RANSAC rotation fit, the essential matrix under translation, contrast maximization on synthetic events, and event frames. `tests/test_detect.py` builds a synthetic recording and rewrites it under all 48 signed axis permutations (24 rotations and 24 reflections), and in every case checks the up axis and whether the axes are mirrored. `tests/test_datasets.py` needs the recordings in `data/raw/` and is skipped without them.

## Data

| Dataset | Files in `data/raw/` |
|---|---|
| [MVSEC](https://daniilidis-group.github.io/mvsec/) | `mvsec/indoor_flying4_data.bag`, `mvsec/calib/camchain_imucam_indoor_flying.yaml` |
| [VECtor](https://star-datasets.github.io/vector/), large-scale | `vector/school_scooter1.synced.imu.txt`, `vector/school_scooter1.synced.gt.txt`, `vector/school_scooter1.synced.left_event.hdf5`, and in `vector/calib/` the files `large_scale_camera_imu_extrinsic_results1.yaml`, `large_scale_joint_camera_extrinsic_results.yaml`, `left_event_camera_intrinsic_results.yaml` |
| [VECtor](https://star-datasets.github.io/vector/), small-scale | `vector_small/sofa_fast1.synced.imu.txt`, `vector_small/sofa_fast1.synced.gt.txt`, `vector_small/sofa_fast1.synced.left_event.hdf5`, and in `vector_small/calib/` the files `small_scale_camera_imu_extrinsic_results1.yaml`, `small_scale_joint_camera_extrinsic_results.yaml`, `left_event_camera_intrinsic_results.yaml` |

## License

The code is MIT licensed. The repository holds no dataset files. The figures and the notebook outputs are computed from MVSEC and VECtor data, see [ATTRIBUTION.md](ATTRIBUTION.md).

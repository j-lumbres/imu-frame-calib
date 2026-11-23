# Attribution

The figures in `figures/` and the outputs in `notebooks/` are computed from two public datasets. Neither dataset is included in this repository.

## MVSEC

- **Source:** https://daniilidis-group.github.io/mvsec/
- **Authors:** A. Z. Zhu, D. Thakur, T. Özaslan, B. Pfrommer, V. Kumar, and K. Daniilidis
- **Paper:** "The Multivehicle Stereo Event Camera Dataset: An Event Camera Dataset for 3D Perception."
  *IEEE Robotics and Automation Letters*, 2018.
- **License:** [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- **Used:** `indoor_flying4` IMU, frames, and events, and the `indoor_flying` calibration.

## VECtor

- **Source:** https://star-datasets.github.io/vector/
- **Authors:** L. Gao, Y. Liang, J. Yang, S. Wu, C. Wang, J. Chen, and L. Kneip
- **Paper:** "VECtor: A Versatile Event-Centric Benchmark for Multi-Sensor SLAM."
  *IEEE Robotics and Automation Letters*, 2022.
- **License:** BSD 3-Clause Clear License
- **Used:** `school_scooter1` IMU, left events, and ground truth with the large-scale calibration, and `sofa_fast1` IMU, left events, and ground truth with the small-scale calibration.

| File | Source | Changes |
|---|---|---|
| `figures/01_quiet_window_and_gravity_check.png` | MVSEC and VECtor IMU data | Computed and plotted by the code in this repository. |
| Outputs in `notebooks/01_conventions.ipynb` | MVSEC and VECtor IMU data and calibration | Computed by the code in this repository. |
| `figures/02_camera_angular_velocity.png` | MVSEC frames, events, and IMU; VECtor events and IMU from two sequences | Computed and plotted by the code in this repository. |
| Outputs in `notebooks/02_camera_angular_velocity.ipynb` | MVSEC and VECtor frames, events, IMU, and calibration | Computed by the code in this repository. |
| `figures/03_offset_and_fit.png` and the outputs in `notebooks/03_camera_imu_rotation.ipynb` | MVSEC frames, IMU, and calibration; VECtor events, IMU, and calibration from two sequences | Computed by the code in this repository. |
| `figures/04_event_frames_fit.png` and the outputs in `notebooks/04_event_frames.ipynb` | VECtor events, IMU, and calibration from two sequences | Computed by the code in this repository. |
| `figures/05_orientation.png` and the outputs in `notebooks/05_canonical_output.ipynb` | MVSEC frames and IMU; VECtor events, IMU, and ground truth from two sequences | Computed by the code in this repository. |
| `figures/06_hero.png` and the outputs in `notebooks/06_hero_figure.ipynb` | VECtor events, IMU, and calibration from two sequences | Computed and plotted by the code in this repository. |

The figures and notebook outputs derived from MVSEC are distributed under CC BY-SA 4.0. The rest of the repository is code under the MIT License in `LICENSE`.

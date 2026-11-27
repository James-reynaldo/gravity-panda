# Camera world pose from an ArUco marker

Estimates the world pose of an RGB(-D) camera from one ArUco marker whose pose in the world (robot) frame is known. Used in the Gravity Panda ball-catching project (TU Berlin AI and Robotics Lab) to express detected ball positions in robot coordinates.

    T_w_c = T_w_m · inv(T_c_m)        X_w = T_w_c · X_c

- `T_w_m`: known marker pose in the world frame
- `T_c_m`: marker pose in the camera frame (OpenCV `solvePnP`, marker corners from `cv2.aruco`)
- `T_w_c`: camera pose in the world frame (the extrinsic calibration)

The camera frame follows OpenCV (x right, y down, z forward). No Y-flip is applied, so `T_w_c` stays a proper rigid transform.

## Files
- `camera_extrinsics.py`: the transform maths and marker detection
- `calibrate_camera_pose.py`: command-line tool for an image plus intrinsics (`K`, `dist` in a `.npz`)
- `selftest.py`: synthetic test of the maths and of single-marker sensitivity (no camera needed)

## Usage
    python calibrate_camera_pose.py --image frame.png --intrinsics intrinsics.npz \
        --marker-id 100 --marker-length 0.095 --marker-xyz 0.0 0.5 0.65

Requires `opencv-contrib-python` and `numpy`.

## Accuracy (synthetic, not measured on the real robot)
`python selftest.py` projects a marker with a known camera pose, adds 0.5 px Gaussian corner noise and compares the recovered pose with the truth (median over 300 trials, 9.5 cm marker, camera 1.2 m away):

| Viewing angle | Marker size | Median position error |
|---|---|---|
| Looking straight at the marker | 9.5 cm | about 190 mm |
| 40° off the marker normal | 9.5 cm | about 21 mm |
| 40° off the marker normal | 20 cm | about 10 mm |

A single small marker seen head-on gives a poorly conditioned pose. View it at an angle, use a larger marker, a closer camera, or average several frames or markers. The real calibration error of the original project was not measured.

## Origin
Based on the exercise skeleton of the TU Berlin AI and Robotics Lab course (marker detection and `solvePnP`). The idea of calibrating the camera extrinsic from a marker at a known position and the transform calculation are my own.

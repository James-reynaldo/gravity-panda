"""Synthetic self-test of the transform maths (no camera needed).

Projects the 4 marker corners with a known camera pose, recovers the pose with
solvePnP and checks T_w_c against the truth. This tests the maths only, not real
camera accuracy.
"""
import cv2 as cv
import numpy as np

from camera_extrinsics import camera_pose_in_world, make_T, marker_object_points, marker_pose_in_camera

rng = np.random.default_rng(0)
K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
dist = np.zeros(5)
L = 0.095
T_w_m = make_T(np.eye(3), [0.0, 0.5, 0.65])

# true camera: 1.2 m above the marker, looking down, slightly rotated (z axis down)
R_w_c = cv.Rodrigues(np.array([np.pi, 0, 0]))[0] @ cv.Rodrigues(np.array([0.1, -0.15, 0.2]))[0]
T_w_c_true = make_T(R_w_c, [0.05, 0.45, 1.85])

T_c_m_true = np.linalg.inv(T_w_c_true) @ T_w_m
rvec, _ = cv.Rodrigues(T_c_m_true[:3, :3])
pix, _ = cv.projectPoints(marker_object_points(L).astype(np.float64), rvec, T_c_m_true[:3, 3], K, dist)
for sigma in (0.0, 0.5):
    corners = pix.reshape(4, 2) + rng.normal(0, sigma, (4, 2))
    T_c_m = marker_pose_in_camera(corners, K, dist, L)
    T_w_c = camera_pose_in_world(T_w_m, T_c_m)
    dpos = np.linalg.norm(T_w_c[:3, 3] - T_w_c_true[:3, 3])
    ang = np.degrees(np.linalg.norm(cv.Rodrigues(T_w_c[:3, :3].T @ T_w_c_true[:3, :3])[0]))
    print(f"pixel noise {sigma} px: position error {dpos*1000:.2f} mm, rotation error {ang:.3f} deg, det(R) = {np.linalg.det(T_w_c[:3,:3]):.3f}")

# Monte-Carlo: how noisy is a single-marker extrinsic estimate?
errs = []
for _ in range(300):
    corners = pix.reshape(4, 2) + rng.normal(0, 0.5, (4, 2))
    T = camera_pose_in_world(T_w_m, marker_pose_in_camera(corners, K, dist, L))
    errs.append(np.linalg.norm(T[:3, 3] - T_w_c_true[:3, 3]))
print(f"300 trials, 0.5 px corner noise: median position error {np.median(errs)*1000:.0f} mm, 90th percentile {np.percentile(errs,90)*1000:.0f} mm")

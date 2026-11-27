"""Camera world pose from an ArUco marker at a known world position.

Convention: T_a_b maps coordinates of frame b into frame a (X_a = T_a_b @ X_b).
    T_w_c = T_w_m @ inv(T_c_m)
where T_w_m is the known marker pose in the world frame and T_c_m is the marker
pose in the camera frame measured with OpenCV solvePnP. The camera frame follows
OpenCV (x right, y down, z forward). No Y-flip is applied, so T_w_c stays a
proper rigid transform (determinant of the rotation +1).
"""
import cv2 as cv
import numpy as np


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=float).reshape(3)
    return T


def rvec_tvec_to_T(rvec, tvec):
    R, _ = cv.Rodrigues(rvec)
    return make_T(R, tvec)


def marker_object_points(marker_length):
    h = marker_length / 2.0
    # corner order of OpenCV ArUco: top-left, top-right, bottom-right, bottom-left
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float32)


def marker_pose_in_camera(corners, K, dist, marker_length):
    """T_c_m from the 4 detected image corners of one marker."""
    ok, rvec, tvec = cv.solvePnP(
        marker_object_points(marker_length),
        np.asarray(corners, dtype=np.float32).reshape(4, 2),
        K, dist, flags=cv.SOLVEPNP_IPPE_SQUARE,
    )
    if not ok:
        raise RuntimeError("solvePnP failed")
    return rvec_tvec_to_T(rvec, tvec)


def camera_pose_in_world(T_w_m, T_c_m):
    """T_w_c from the known marker pose and the measured marker pose in the camera."""
    return T_w_m @ np.linalg.inv(T_c_m)


def detect_markers(image_bgr, dictionary=cv.aruco.DICT_ARUCO_ORIGINAL):
    detector = cv.aruco.ArucoDetector(
        cv.aruco.getPredefinedDictionary(dictionary), cv.aruco.DetectorParameters()
    )
    corners, ids, _ = detector.detectMarkers(image_bgr)
    if ids is None:
        return {}
    return {int(i[0]): c.reshape(4, 2) for i, c in zip(ids, corners)}

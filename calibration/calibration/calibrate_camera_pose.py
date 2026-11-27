"""Estimate the world pose of a camera from one ArUco marker with a known world pose.

Example (image file, intrinsics from a .npz with K and dist):
  python calibrate_camera_pose.py --image frame.png --intrinsics intrinsics.npz \
      --marker-id 100 --marker-length 0.095 --marker-xyz 0.0 0.5 0.65
The marker is assumed to be axis-aligned with the world frame (identity rotation);
pass --marker-rpy-deg if it is not.
"""
import argparse

import cv2 as cv
import numpy as np

from camera_extrinsics import camera_pose_in_world, detect_markers, make_T, marker_pose_in_camera


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--intrinsics", required=True, help=".npz with K (3x3) and dist (5,)")
    p.add_argument("--marker-id", type=int, required=True)
    p.add_argument("--marker-length", type=float, required=True, help="printed side length in metres")
    p.add_argument("--marker-xyz", type=float, nargs=3, required=True, help="marker position in world (m)")
    p.add_argument("--marker-rpy-deg", type=float, nargs=3, default=[0, 0, 0])
    args = p.parse_args()

    data = np.load(args.intrinsics)
    K, dist = data["K"], data["dist"]
    image = cv.imread(args.image)
    markers = detect_markers(image)
    if args.marker_id not in markers:
        raise SystemExit(f"marker {args.marker_id} not found; detected ids: {sorted(markers)}")

    rx, ry_, rz = np.deg2rad(args.marker_rpy_deg)
    Rx = cv.Rodrigues(np.array([rx, 0, 0]))[0]
    Ry = cv.Rodrigues(np.array([0, ry_, 0]))[0]
    Rz = cv.Rodrigues(np.array([0, 0, rz]))[0]
    T_w_m = make_T(Rz @ Ry @ Rx, args.marker_xyz)

    T_c_m = marker_pose_in_camera(markers[args.marker_id], K, dist, args.marker_length)
    T_w_c = camera_pose_in_world(T_w_m, T_c_m)
    np.set_printoptions(precision=4, suppress=True)
    print("T_w_c (camera pose in world):\n", T_w_c)
    np.save("T_w_c.npy", T_w_c)

    # Ball (or any camera-frame point) to world:  X_w = T_w_c @ [X_c, 1]


if __name__ == "__main__":
    main()

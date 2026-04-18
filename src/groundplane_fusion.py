#!/usr/bin/env python3
"""
Ground-plane bird's-eye fusion for 3x OAK-D-POE.
Projects each camera's RGB onto the floor plane using depth data,
then composites them in a shared ground coordinate system.
"""

import depthai as dai
import cv2
import numpy as np
import time
import json

CAMERAS = [
    {"ip": "169.254.1.10",  "name": "Camera 1", "id": "cam1"},
    {"ip": "169.254.1.11",  "name": "Camera 2", "id": "cam2"},
    {"ip": "169.254.1.222", "name": "Camera 3", "id": "cam3"},
]

WIDTH, HEIGHT, FPS = 640, 400, 10

# Ground plane output resolution (meters -> pixels)
GROUND_RESOLUTION = 200  # pixels per meter
GROUND_W_M = 8.0  # ground area width in meters
GROUND_H_M = 6.0  # ground area height in meters
GROUND_W_PX = int(GROUND_W_M * GROUND_RESOLUTION)
GROUND_H_PX = int(GROUND_H_M * GROUND_RESOLUTION)

# We'll offset the origin so cameras are roughly centered
ORIGIN_X_M = 4.0  # origin X offset in meters
ORIGIN_Y_M = 1.0  # origin Y offset in meters


def capture_camera(ip, name):
    """Capture RGB + depth from one camera."""
    print(f"  Connecting to {name} ({ip})...", flush=True)
    dev_info = dai.DeviceInfo(ip)
    device = dai.Device(dev_info)
    pipeline = dai.Pipeline(device)

    cam_node = pipeline.create(dai.node.ColorCamera)
    cam_node.setPreviewSize(WIDTH, HEIGHT)
    cam_node.setInterleaved(False)
    cam_node.setFps(FPS)
    cam_node.setBoardSocket(dai.CameraBoardSocket.CAM_A)
    rgb_q = cam_node.preview.createOutputQueue(maxSize=2, blocking=False)

    left = pipeline.create(dai.node.MonoCamera)
    right = pipeline.create(dai.node.MonoCamera)
    stereo = pipeline.create(dai.node.StereoDepth)

    left.setBoardSocket(dai.CameraBoardSocket.CAM_B)
    right.setBoardSocket(dai.CameraBoardSocket.CAM_C)
    left.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
    right.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
    left.setFps(FPS)
    right.setFps(FPS)

    stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.DEFAULT)
    stereo.setLeftRightCheck(True)
    stereo.setSubpixel(True)
    stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
    left.out.link(stereo.left)
    right.out.link(stereo.right)
    depth_q = stereo.depth.createOutputQueue(maxSize=2, blocking=False)

    pipeline.start()
    time.sleep(2)

    calib = device.readCalibration()
    intr = calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, WIDTH, HEIGHT)
    intrinsics = {
        "fx": intr[0][0], "fy": intr[1][1],
        "cx": intr[0][2], "cy": intr[1][2],
    }

    rgb_frame = None
    depth_frame = None
    for i in range(40):
        rd = rgb_q.tryGet()
        if rd is not None:
            rgb_frame = rd.getCvFrame()
        dd = depth_q.tryGet()
        if dd is not None:
            depth_frame = dd.getCvFrame()
        if rgb_frame is not None and depth_frame is not None and i > 10:
            break
        time.sleep(0.15)

    try:
        device.close()
    except Exception:
        pass
    time.sleep(2)

    if rgb_frame is None or depth_frame is None:
        raise Exception(f"No frames from {name}")

    # Resize depth to match RGB
    rh, rw = rgb_frame.shape[:2]
    dh, dw = depth_frame.shape[:2]
    if (dh, dw) != (rh, rw):
        depth_frame = cv2.resize(depth_frame, (rw, rh), interpolation=cv2.INTER_NEAREST)

    print(f"    {name} OK: RGB {rgb_frame.shape}, Depth {depth_frame.shape}", flush=True)
    return rgb_frame, depth_frame, intrinsics


def project_to_ground(rgb, depth, intrinsics, cam_transform):
    """
    Project camera image onto the ground plane using vectorized numpy.
    Returns (ground_image, ground_weight) in the shared ground coordinate system.
    """
    fx, fy = intrinsics["fx"], intrinsics["fy"]
    cx_i, cy_i = intrinsics["cx"], intrinsics["cy"]
    R = np.array(cam_transform["R"])
    t = np.array(cam_transform["t"])

    h, w = rgb.shape[:2]

    # Create pixel coordinate grids (every 2nd pixel for speed)
    step = 2
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    ys_flat = ys.ravel()
    xs_flat = xs.ravel()

    # Get depth values
    d_mm = depth[ys_flat, xs_flat].astype(np.float32)
    valid = (d_mm > 0) & (d_mm < 8000)
    ys_v = ys_flat[valid]
    xs_v = xs_flat[valid]
    d_m = d_mm[valid] / 1000.0

    # Pixel -> 3D camera frame (vectorized)
    x3d = (xs_v - cx_i) * d_m / fx
    y3d = (ys_v - cy_i) * d_m / fy
    z3d = d_m
    pts_cam = np.stack([x3d, y3d, z3d], axis=0)  # 3 x N

    # Camera -> world
    pts_world = R @ pts_cam + t.reshape(3, 1)  # 3 x N

    # Ground plane: use X (left-right) and Z (forward) as ground coords
    gx_m = pts_world[0] + ORIGIN_X_M
    gz_m = pts_world[2] + ORIGIN_Y_M

    gx_px = (gx_m * GROUND_RESOLUTION).astype(np.int32)
    gz_px = (gz_m * GROUND_RESOLUTION).astype(np.int32)

    # Filter in-bounds
    in_bounds = (gx_px >= 0) & (gx_px < GROUND_W_PX) & (gz_px >= 0) & (gz_px < GROUND_H_PX)
    gx_px = gx_px[in_bounds]
    gz_px = gz_px[in_bounds]
    colors = rgb[ys_v[in_bounds], xs_v[in_bounds]].astype(np.float32)

    # Accumulate on ground image
    ground_img = np.zeros((GROUND_H_PX, GROUND_W_PX, 3), dtype=np.float32)
    ground_weight = np.zeros((GROUND_H_PX, GROUND_W_PX), dtype=np.float32)

    np.add.at(ground_img, (gz_px, gx_px), colors)
    np.add.at(ground_weight, (gz_px, gx_px), 1.0)

    return ground_img, ground_weight


def main():
    print("=" * 50, flush=True)
    print("Ground-Plane Bird's-Eye Fusion", flush=True)
    print("=" * 50, flush=True)

    # Load calibration
    calib_path = "/home/gordon/oak-projects/calibration.json"
    try:
        with open(calib_path) as f:
            calib = json.load(f)
        print(f"Loaded calibration from {calib_path}", flush=True)
    except Exception as e:
        print(f"No calibration found: {e}", flush=True)
        print("Run auto_calibrate.py first!", flush=True)
        return

    transforms = calib.get("transforms", {})

    # Step 1: Capture
    print("\n[1] Capturing RGB + Depth...\n", flush=True)
    cam_data = {}
    for cam in CAMERAS:
        try:
            rgb, depth, intr = capture_camera(cam["ip"], cam["name"])
            cam_data[cam["id"]] = {"rgb": rgb, "depth": depth, "intrinsics": intr, "name": cam["name"]}
        except Exception as e:
            print(f"  {cam['name']} FAILED: {e}", flush=True)

    if not cam_data:
        print("No cameras available.", flush=True)
        return

    # Step 2: Define camera transforms in world frame
    # Camera 2 is the reference (identity)
    # Camera 1 -> Camera 2 transform gives us Camera 1's position relative to Camera 2
    print("\n[2] Projecting to ground plane...\n", flush=True)

    # Camera 2 = identity (reference frame)
    cam_world_transforms = {
        "cam2": {"R": np.eye(3).tolist(), "t": [0, 0, 0]},
    }

    # Camera 1 -> world: inverse of cam1_to_cam2
    if "cam1_to_cam2" in transforms:
        R12 = np.array(transforms["cam1_to_cam2"]["R"])
        t12 = np.array(transforms["cam1_to_cam2"]["t"])
        # If cam1_to_cam2 maps points from cam1 frame to cam2 frame:
        # pt_cam2 = R12 @ pt_cam1 + t12
        # Then cam1 in world (cam2) frame: just use R12, t12 directly
        # But we need the inverse to go from cam1 frame to world
        cam_world_transforms["cam1"] = {"R": R12.tolist(), "t": t12.tolist()}

    # Camera 3 -> world: cam2_to_cam3 inverse
    if "cam2_to_cam3" in transforms:
        R23 = np.array(transforms["cam2_to_cam3"]["R"])
        t23 = np.array(transforms["cam2_to_cam3"]["t"])
        # cam2_to_cam3: pt_cam3 = R23 @ pt_cam2 + t23
        # We need cam3 to world (cam2): pt_cam2 = R23^T @ (pt_cam3 - t23)
        R32 = R23.T
        t32 = -R23.T @ t23
        cam_world_transforms["cam3"] = {"R": R32.tolist(), "t": t32.tolist()}

    # Project each camera
    ground_img_total = np.zeros((GROUND_H_PX, GROUND_W_PX, 3), dtype=np.float32)
    ground_weight_total = np.zeros((GROUND_H_PX, GROUND_W_PX), dtype=np.float32)

    colors_label = [(0, 255, 0), (0, 200, 255), (255, 100, 0)]

    for i, cam in enumerate(CAMERAS):
        cid = cam["id"]
        if cid not in cam_data:
            continue
        if cid not in cam_world_transforms:
            print(f"  {cam['name']}: no world transform, skipping", flush=True)
            continue

        print(f"  Projecting {cam['name']}...", flush=True)
        cd = cam_data[cid]
        transform = cam_world_transforms[cid]
        gimg, gw = project_to_ground(cd["rgb"], cd["depth"], cd["intrinsics"], transform)
        ground_img_total += gimg
        ground_weight_total += gw
        print(f"    {cam['name']} projected ({int(np.sum(gw > 0))} ground pixels)", flush=True)

    # Normalize
    mask = ground_weight_total > 0
    for c in range(3):
        ground_img_total[:, :, c][mask] /= ground_weight_total[mask]

    result = np.clip(ground_img_total, 0, 255).astype(np.uint8)

    # Fill small holes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for c in range(3):
        result[:, :, c] = cv2.morphologyEx(result[:, :, c], cv2.MORPH_CLOSE, kernel)

    # Add grid overlay
    grid_color = (60, 60, 60)
    for x_m in range(int(GROUND_W_M) + 1):
        px = int(x_m * GROUND_RESOLUTION)
        cv2.line(result, (px, 0), (px, GROUND_H_PX - 1), grid_color, 1)
        cv2.putText(result, f"{x_m - int(ORIGIN_X_M)}m", (px + 2, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)
    for y_m in range(int(GROUND_H_M) + 1):
        py = int(y_m * GROUND_RESOLUTION)
        cv2.line(result, (0, py), (GROUND_W_PX - 1, py), grid_color, 1)
        cv2.putText(result, f"{y_m - int(ORIGIN_Y_M)}m", (2, py + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)

    # Crop to content
    gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    coords = cv2.findNonZero(gray)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        margin = 30
        x = max(0, x - margin)
        y = max(0, y - margin)
        w = min(GROUND_W_PX - x, w + 2 * margin)
        h = min(GROUND_H_PX - y, h + 2 * margin)
        result = result[y:y+h, x:x+w]

    output = "/home/gordon/birdseye_ground.jpg"
    cv2.imwrite(output, result, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"\nSaved to {output} ({result.shape[1]}x{result.shape[0]})", flush=True)
    print("Done!", flush=True)


if __name__ == "__main__":
    main()

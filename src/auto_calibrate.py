#!/usr/bin/env python3
"""
Auto-calibration for 3x OAK-D-POE cameras using blue markers + depth.
No unique IDs needed — matches markers by 3D proximity in overlapping regions.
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

# Blue marker HSV range
BLUE_LOW = np.array([90, 80, 50])
BLUE_HIGH = np.array([130, 255, 255])
MIN_MARKER_AREA = 50
MAX_MARKER_AREA = 15000


def detect_blue_markers(frame):
    """Detect blue tape markers in frame. Returns list of (cx, cy, area)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, BLUE_LOW, BLUE_HIGH)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    markers = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_MARKER_AREA or area > MAX_MARKER_AREA:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / h if h > 0 else 0
        if aspect < 0.5 or aspect > 2.0:
            continue
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0
        if solidity < 0.5:
            continue
        cx, cy = x + w // 2, y + h // 2
        markers.append({"cx": cx, "cy": cy, "w": w, "h": h, "area": int(area)})

    markers.sort(key=lambda m: m["cx"])
    return markers


def pixel_to_3d(cx, cy, depth_frame, intrinsics):
    """Convert pixel coordinate + depth to 3D point in camera frame."""
    # Sample a small region around the marker center for robust depth
    h, w = depth_frame.shape
    x1 = max(0, cx - 3)
    x2 = min(w, cx + 4)
    y1 = max(0, cy - 3)
    y2 = min(h, cy + 4)
    roi = depth_frame[y1:y2, x1:x2]
    valid = roi[roi > 0]
    if len(valid) == 0:
        return None
    depth_mm = float(np.median(valid))
    depth_m = depth_mm / 1000.0

    fx, fy = intrinsics["fx"], intrinsics["fy"]
    cx0, cy0 = intrinsics["cx"], intrinsics["cy"]

    x3d = (cx - cx0) * depth_m / fx
    y3d = (cy - cy0) * depth_m / fy
    z3d = depth_m
    return np.array([x3d, y3d, z3d])


def capture_camera(ip, name):
    """Capture RGB + aligned depth from one camera. Returns (rgb, depth, intrinsics)."""
    print(f"  Connecting to {name} ({ip})...", flush=True)
    dev_info = dai.DeviceInfo(ip)
    device = dai.Device(dev_info)
    pipeline = dai.Pipeline(device)

    # RGB
    cam_node = pipeline.create(dai.node.ColorCamera)
    cam_node.setPreviewSize(WIDTH, HEIGHT)
    cam_node.setInterleaved(False)
    cam_node.setFps(FPS)
    cam_node.setBoardSocket(dai.CameraBoardSocket.CAM_A)
    rgb_q = cam_node.preview.createOutputQueue(maxSize=2, blocking=False)

    # Stereo depth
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

    # Get calibration intrinsics
    calib = device.readCalibration()
    intr = calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, WIDTH, HEIGHT)
    intrinsics = {
        "fx": intr[0][0], "fy": intr[1][1],
        "cx": intr[0][2], "cy": intr[1][2],
    }
    print(f"    Intrinsics: fx={intrinsics['fx']:.1f} fy={intrinsics['fy']:.1f} "
          f"cx={intrinsics['cx']:.1f} cy={intrinsics['cy']:.1f}", flush=True)

    # Grab frames (let auto-exposure settle)
    rgb_frame = None
    depth_frame = None
    for attempt in range(40):
        rd = rgb_q.tryGet()
        if rd is not None:
            rgb_frame = rd.getCvFrame()
        dd = depth_q.tryGet()
        if dd is not None:
            depth_frame = dd.getCvFrame()
        if rgb_frame is not None and depth_frame is not None and attempt > 10:
            break
        time.sleep(0.15)

    try:
        device.close()
    except Exception:
        pass
    time.sleep(2)

    if rgb_frame is None or depth_frame is None:
        raise Exception(f"No frames from {name}")

    # Resize depth to match RGB if needed
    rh, rw = rgb_frame.shape[:2]
    dh, dw = depth_frame.shape[:2]
    if (dh, dw) != (rh, rw):
        print(f"    Resizing depth {dw}x{dh} -> {rw}x{rh}", flush=True)
        depth_frame = cv2.resize(depth_frame, (rw, rh), interpolation=cv2.INTER_NEAREST)

    print(f"    RGB: {rgb_frame.shape}, Depth: {depth_frame.shape}", flush=True)
    return rgb_frame, depth_frame, intrinsics


def match_markers_3d(markers_a, markers_b, max_dist=0.5):
    """
    Match markers between two cameras by 3D proximity.
    markers_a, markers_b: lists of {"px": (cx,cy), "pt3d": np.array([x,y,z])}
    Returns list of (idx_a, idx_b, distance).
    """
    matches = []
    used_b = set()
    for i, ma in enumerate(markers_a):
        if ma["pt3d"] is None:
            continue
        best_j, best_dist = -1, max_dist
        for j, mb in enumerate(markers_b):
            if j in used_b or mb["pt3d"] is None:
                continue
            dist = np.linalg.norm(ma["pt3d"] - mb["pt3d"])
            if dist < best_dist:
                best_dist = dist
                best_j = j
        if best_j >= 0:
            matches.append((i, best_j, best_dist))
            used_b.add(best_j)
    return matches


def compute_rigid_transform(pts_a, pts_b):
    """
    Compute rigid transform (R, t) such that pts_b ≈ R @ pts_a + t.
    pts_a, pts_b: Nx3 arrays.
    """
    centroid_a = np.mean(pts_a, axis=0)
    centroid_b = np.mean(pts_b, axis=0)
    aa = pts_a - centroid_a
    bb = pts_b - centroid_b
    H = aa.T @ bb
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = centroid_b - R @ centroid_a
    return R, t


def main():
    print("=" * 60)
    print("Auto-Calibration: 3x OAK-D-POE via Blue Markers + Depth")
    print("=" * 60)

    # Step 1: Capture from all cameras
    print("\n[Step 1] Capturing RGB + Depth from all cameras...\n")
    cam_data = {}
    for cam in CAMERAS:
        try:
            rgb, depth, intr = capture_camera(cam["ip"], cam["name"])
            cam_data[cam["id"]] = {
                "name": cam["name"], "ip": cam["ip"],
                "rgb": rgb, "depth": depth, "intrinsics": intr,
            }
        except Exception as e:
            print(f"  {cam['name']} FAILED: {e}", flush=True)

    if len(cam_data) < 2:
        print("ERROR: Need at least 2 cameras. Exiting.")
        return

    # Step 2: Detect markers and compute 3D positions
    print(f"\n[Step 2] Detecting blue markers and computing 3D positions...\n")
    for cid, cd in cam_data.items():
        markers_2d = detect_blue_markers(cd["rgb"])
        markers_3d = []
        for m in markers_2d:
            pt3d = pixel_to_3d(m["cx"], m["cy"], cd["depth"], cd["intrinsics"])
            markers_3d.append({
                "px": (m["cx"], m["cy"]),
                "area": m["area"],
                "pt3d": pt3d,
            })
            status = f"({pt3d[0]:.3f}, {pt3d[1]:.3f}, {pt3d[2]:.3f})" if pt3d is not None else "NO DEPTH"
            print(f"  {cd['name']} marker @ ({m['cx']},{m['cy']}) -> 3D: {status}", flush=True)
        cd["markers"] = markers_3d
        print(f"  {cd['name']}: {len(markers_3d)} markers detected", flush=True)

    # Step 3: Match markers between adjacent camera pairs
    print(f"\n[Step 3] Matching markers between camera pairs...\n")
    pairs = [("cam1", "cam2"), ("cam2", "cam3")]
    transforms = {}

    for cid_a, cid_b in pairs:
        if cid_a not in cam_data or cid_b not in cam_data:
            print(f"  Skipping {cid_a}-{cid_b}: camera not available")
            continue

        name_a = cam_data[cid_a]["name"]
        name_b = cam_data[cid_b]["name"]
        markers_a = cam_data[cid_a]["markers"]
        markers_b = cam_data[cid_b]["markers"]

        matches = match_markers_3d(markers_a, markers_b, max_dist=1.5)
        print(f"  {name_a} <-> {name_b}: {len(matches)} matches found")
        for ia, ib, dist in matches:
            pa = markers_a[ia]["pt3d"]
            pb = markers_b[ib]["pt3d"]
            print(f"    Match: {markers_a[ia]['px']} <-> {markers_b[ib]['px']}  "
                  f"dist={dist:.3f}m  "
                  f"A=({pa[0]:.3f},{pa[1]:.3f},{pa[2]:.3f})  "
                  f"B=({pb[0]:.3f},{pb[1]:.3f},{pb[2]:.3f})")

        if len(matches) >= 3:
            pts_a = np.array([markers_a[ia]["pt3d"] for ia, ib, d in matches])
            pts_b = np.array([markers_b[ib]["pt3d"] for ia, ib, d in matches])
            R, t = compute_rigid_transform(pts_a, pts_b)
            transforms[f"{cid_a}_to_{cid_b}"] = {"R": R.tolist(), "t": t.tolist()}

            # Compute reprojection error
            transformed = (R @ pts_a.T).T + t
            errors = np.linalg.norm(transformed - pts_b, axis=1)
            print(f"    Transform computed! Mean error: {np.mean(errors):.4f}m, "
                  f"Max error: {np.max(errors):.4f}m")
        elif len(matches) > 0:
            print(f"    WARNING: Only {len(matches)} matches (need >=3 for rigid transform).")
            print(f"    Falling back to translation-only estimate...")
            pts_a = np.array([markers_a[ia]["pt3d"] for ia, ib, d in matches])
            pts_b = np.array([markers_b[ib]["pt3d"] for ia, ib, d in matches])
            t = np.mean(pts_b - pts_a, axis=0)
            transforms[f"{cid_a}_to_{cid_b}"] = {
                "R": np.eye(3).tolist(), "t": t.tolist(), "type": "translation_only"
            }
            print(f"    Translation estimate: ({t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f})")
        else:
            print(f"    ERROR: No matches found between {name_a} and {name_b}!")
            print(f"    Check that cameras have overlapping view with shared markers.")

    # Step 4: Create visualization
    print(f"\n[Step 4] Creating visualization...\n")

    # Draw markers on each camera's image
    vis_images = []
    colors = [(0, 255, 0), (0, 200, 255), (255, 100, 0)]
    for i, cam in enumerate(CAMERAS):
        cid = cam["id"]
        if cid not in cam_data:
            continue
        cd = cam_data[cid]
        vis = cd["rgb"].copy()
        for j, m in enumerate(cd["markers"]):
            cx, cy = m["px"]
            color = colors[i % len(colors)]
            cv2.circle(vis, (cx, cy), 10, color, 2)
            if m["pt3d"] is not None:
                label = f"({m['pt3d'][0]:.2f},{m['pt3d'][1]:.2f},{m['pt3d'][2]:.2f})"
                cv2.putText(vis, label, (cx - 60, cy - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
            cv2.putText(vis, f"M{j}", (cx + 12, cy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        cv2.putText(vis, cd["name"], (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, colors[i % len(colors)], 2)
        vis_images.append(vis)

    if vis_images:
        stitched = np.hstack(vis_images)
        cv2.imwrite("/home/gordon/calibration_result.jpg", stitched,
                     [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"  Visualization saved to /home/gordon/calibration_result.jpg")

    # Step 5: Save calibration
    print(f"\n[Step 5] Saving calibration data...\n")
    calib_data = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cameras": {},
        "transforms": transforms,
    }
    for cid, cd in cam_data.items():
        calib_data["cameras"][cid] = {
            "name": cd["name"], "ip": cd["ip"],
            "intrinsics": cd["intrinsics"],
            "num_markers": len(cd["markers"]),
            "markers_3d": [
                {"px": list(m["px"]), "pt3d": m["pt3d"].tolist() if m["pt3d"] is not None else None}
                for m in cd["markers"]
            ],
        }

    calib_path = "/home/gordon/oak-projects/calibration.json"
    with open(calib_path, "w") as f:
        json.dump(calib_data, f, indent=2)
    print(f"  Calibration saved to {calib_path}")

    # Summary
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    for cid, cd in cam_data.items():
        n = len([m for m in cd["markers"] if m["pt3d"] is not None])
        print(f"  {cd['name']}: {n} markers with 3D coordinates")
    for key, val in transforms.items():
        ttype = val.get("type", "rigid")
        print(f"  Transform {key}: {ttype}")
    if not transforms:
        print("  WARNING: No transforms computed. Need more overlapping markers.")
    print()


if __name__ == "__main__":
    main()

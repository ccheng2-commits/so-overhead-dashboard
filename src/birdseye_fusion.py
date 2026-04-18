#!/usr/bin/env python3
"""
Bird's-eye view fusion for 3x OAK-D-POE cameras.
Uses ORB feature matching + homography to stitch overlapping views.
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

WIDTH, HEIGHT = 640, 400


def capture_rgb(ip, name):
    """Capture RGB frame from one camera."""
    print(f"  Capturing {name} ({ip})...", flush=True)
    dev_info = dai.DeviceInfo(ip)
    device = dai.Device(dev_info)
    pipeline = dai.Pipeline(device)

    cam_node = pipeline.create(dai.node.ColorCamera)
    cam_node.setPreviewSize(WIDTH, HEIGHT)
    cam_node.setInterleaved(False)
    cam_node.setFps(10)
    cam_node.setBoardSocket(dai.CameraBoardSocket.CAM_A)
    q = cam_node.preview.createOutputQueue(maxSize=2, blocking=False)

    pipeline.start()
    time.sleep(2)

    frame = None
    for i in range(25):
        d = q.tryGet()
        if d is not None:
            frame = d.getCvFrame()
        if frame is not None and i > 10:
            break
        time.sleep(0.15)

    try:
        device.close()
    except Exception:
        pass
    time.sleep(2)

    if frame is None:
        raise Exception(f"No frame from {name}")
    print(f"    {name} captured: {frame.shape}", flush=True)
    return frame


def find_homography(img_src, img_dst, name_pair):
    """Find homography from src to dst using ORB feature matching."""
    orb = cv2.ORB_create(nfeatures=2000)
    gray_src = cv2.cvtColor(img_src, cv2.COLOR_BGR2GRAY)
    gray_dst = cv2.cvtColor(img_dst, cv2.COLOR_BGR2GRAY)

    kp_src, des_src = orb.detectAndCompute(gray_src, None)
    kp_dst, des_dst = orb.detectAndCompute(gray_dst, None)

    if des_src is None or des_dst is None:
        print(f"  {name_pair}: No features detected!", flush=True)
        return None, []

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(des_src, des_dst, k=2)

    # Lowe's ratio test
    good = []
    for m_pair in matches:
        if len(m_pair) == 2:
            m, n = m_pair
            if m.distance < 0.75 * n.distance:
                good.append(m)

    print(f"  {name_pair}: {len(kp_src)} / {len(kp_dst)} keypoints, "
          f"{len(good)} good matches", flush=True)

    if len(good) < 10:
        print(f"  {name_pair}: Not enough matches ({len(good)} < 10)", flush=True)
        return None, good

    src_pts = np.float32([kp_src[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_dst[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    inliers = int(mask.sum()) if mask is not None else 0
    print(f"  {name_pair}: Homography found, {inliers}/{len(good)} inliers", flush=True)

    return H, good


def warp_and_blend(images, homographies, canvas_size):
    """Warp images onto a common canvas and blend."""
    canvas_w, canvas_h = canvas_size
    result = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    weight = np.zeros((canvas_h, canvas_w), dtype=np.float32)

    for img, H in zip(images, homographies):
        warped = cv2.warpPerspective(img.astype(np.float32), H,
                                      (canvas_w, canvas_h))
        # Create mask for this warped image
        mask = cv2.warpPerspective(np.ones(img.shape[:2], dtype=np.float32), H,
                                    (canvas_w, canvas_h))

        # Feather blending: use distance from edge as weight
        dist = cv2.distanceTransform((mask > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
        dist = np.clip(dist / 30.0, 0, 1)  # normalize

        for c in range(3):
            result[:, :, c] += warped[:, :, c] * dist
        weight += dist

    # Normalize
    weight_safe = np.maximum(weight, 1e-6)
    for c in range(3):
        result[:, :, c] /= weight_safe

    return np.clip(result, 0, 255).astype(np.uint8)


def main():
    print("=" * 50, flush=True)
    print("Bird's-Eye View Fusion", flush=True)
    print("=" * 50, flush=True)

    # Step 1: Capture
    print("\n[1] Capturing frames...\n", flush=True)
    frames = {}
    for cam in CAMERAS:
        try:
            frames[cam["id"]] = capture_rgb(cam["ip"], cam["name"])
        except Exception as e:
            print(f"  {cam['name']} FAILED: {e}", flush=True)

    if len(frames) < 2:
        print("Need at least 2 cameras.", flush=True)
        return

    # Step 2: Find homographies
    # Use Camera 2 (middle) as the reference frame
    print("\n[2] Computing homographies...\n", flush=True)

    H_1to2 = None
    H_3to2 = None

    if "cam1" in frames and "cam2" in frames:
        H_1to2, _ = find_homography(frames["cam1"], frames["cam2"], "Cam1->Cam2")

    if "cam3" in frames and "cam2" in frames:
        H_3to2, _ = find_homography(frames["cam3"], frames["cam2"], "Cam3->Cam2")

    # Step 3: Stitch
    print("\n[3] Stitching...\n", flush=True)

    # Calculate canvas size - need to accommodate all warped images
    # Start with offset so Camera 2 is centered
    offset_x = WIDTH   # give room on the left for Camera 1
    offset_y = HEIGHT // 2
    canvas_w = WIDTH * 3
    canvas_h = HEIGHT * 2

    # Translation matrix to shift into canvas space
    T = np.array([[1, 0, offset_x],
                  [0, 1, offset_y],
                  [0, 0, 1]], dtype=np.float64)

    # Camera 2 identity (reference) + translation
    H2 = T.copy()

    images_to_blend = []
    homographies_to_use = []

    # Camera 2 (reference)
    if "cam2" in frames:
        images_to_blend.append(frames["cam2"])
        homographies_to_use.append(H2)

    # Camera 1
    if H_1to2 is not None:
        H1 = T @ H_1to2
        images_to_blend.append(frames["cam1"])
        homographies_to_use.append(H1)
        print("  Camera 1 -> warped", flush=True)
    else:
        print("  Camera 1: no homography, skipping", flush=True)

    # Camera 3
    if H_3to2 is not None:
        H3 = T @ H_3to2
        images_to_blend.append(frames["cam3"])
        homographies_to_use.append(H3)
        print("  Camera 3 -> warped", flush=True)
    else:
        print("  Camera 3: no homography, skipping", flush=True)

    if len(images_to_blend) < 2:
        print("Not enough cameras with valid homographies.", flush=True)
        # Save individual frames side-by-side as fallback
        all_frames = [frames[c["id"]] for c in CAMERAS if c["id"] in frames]
        fallback = np.hstack(all_frames)
        cv2.imwrite("/home/gordon/birdseye_fusion.jpg", fallback,
                     [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("Saved fallback side-by-side to /home/gordon/birdseye_fusion.jpg", flush=True)
        return

    result = warp_and_blend(images_to_blend, homographies_to_use,
                            (canvas_w, canvas_h))

    # Crop to content
    gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    coords = cv2.findNonZero(gray)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        margin = 10
        x = max(0, x - margin)
        y = max(0, y - margin)
        w = min(canvas_w - x, w + 2 * margin)
        h = min(canvas_h - y, h + 2 * margin)
        result = result[y:y+h, x:x+w]

    output = "/home/gordon/birdseye_fusion.jpg"
    cv2.imwrite(output, result, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"\nSaved to {output} ({result.shape[1]}x{result.shape[0]})", flush=True)

    # Also save a debug image showing matches
    if "cam1" in frames and "cam2" in frames and H_1to2 is not None:
        debug12 = np.hstack([frames["cam1"], frames["cam2"]])
        cv2.putText(debug12, "Cam1", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(debug12, "Cam2", (WIDTH + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
        cv2.imwrite("/home/gordon/debug_match_12.jpg", debug12, [cv2.IMWRITE_JPEG_QUALITY, 90])

    print("\nDone!", flush=True)


if __name__ == "__main__":
    main()

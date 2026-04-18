#!/usr/bin/env python3
"""
Real-time Bird's-Eye View Person Tracker
=========================================
3x OAK-D-POE cameras detect people, estimate positions from
bounding boxes, project onto 2D floor plan via web UI.

Usage: python3 birdseye_live.py
Open http://100.124.62.120:8090 in browser.
"""

import depthai as dai
import cv2
import numpy as np
import threading
import time
import json
from http.server import HTTPServer, BaseHTTPRequestHandler

CAMERAS = [
    {"ip": "169.254.1.10",  "name": "Cam 1", "id": "cam1", "color": (0, 200, 0)},
    {"ip": "169.254.1.11",  "name": "Cam 2", "id": "cam2", "color": (0, 180, 255)},
    {"ip": "169.254.1.222", "name": "Cam 3", "id": "cam3", "color": (255, 100, 0)},
]

FPS = 8

# Floor plan
FLOOR_W, FLOOR_H = 800, 600
SCALE = 100
ORIGIN_X = FLOOR_W // 2
ORIGIN_Y = FLOOR_H - 80

# Approximate: a person at 3m fills about 40% of frame height
# distance_m ~ K / bbox_height_ratio
PERSON_HEIGHT_M = 1.7
FOCAL_APPROX = 580  # from calibration data

# Shared state
people_lock = threading.Lock()
people_positions = {}
cam_status = {}
cam_frames = {}  # live RGB frames per camera
cam_frames_lock = threading.Lock()
frame_lock = threading.Lock()
bev_frame = np.zeros((FLOOR_H, FLOOR_W, 3), dtype=np.uint8)


def camera_thread(cam_info):
    """Run person detection on one PoE camera (no depth, bbox-based distance)."""
    ip = cam_info["ip"]
    name = cam_info["name"]
    cid = cam_info["id"]
    cam_status[cid] = "connecting"

    while True:
        try:
            print(f"[{name}] Connecting to {ip}...", flush=True)
            dev_info = dai.DeviceInfo(ip)
            device = dai.Device(dev_info)
            pipeline = dai.Pipeline(device)
            platform = device.getPlatformAsString()

            # Load model first to get input size
            model_desc = dai.NNModelDescription(
                "luxonis/yolov6-nano:r2-coco-512x288",
                platform="RVC2"
            )
            archive_path = dai.getModelFromZoo(model_desc)
            nn_archive = dai.NNArchive(archive_path)

            # Color camera
            cam = pipeline.create(dai.node.ColorCamera)
            cam.setPreviewSize(512, 288)
            cam.setInterleaved(False)
            cam.setFps(FPS)
            cam.setBoardSocket(dai.CameraBoardSocket.CAM_A)
            cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)

            # Detection network only (no stereo = all shaves available)
            nn = pipeline.create(dai.node.DetectionNetwork)
            nn.setConfidenceThreshold(0.5)
            nn.input.setBlocking(False)
            nn.setNNArchive(nn_archive)

            cam.preview.link(nn.input)
            det_q = nn.out.createOutputQueue(maxSize=1, blocking=False)
            rgb_q = nn.passthrough.createOutputQueue(maxSize=1, blocking=False)

            # Get intrinsics for distance estimation
            calib = device.readCalibration()
            intr = calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, 512, 288)
            fy = intr[1][1]
            cx_frac = intr[0][2] / 512.0  # normalized center x

            pipeline.start()
            cam_status[cid] = "online"
            print(f"[{name}] Online - detecting (fy={fy:.0f})", flush=True)

            while pipeline.isRunning():
                # Grab RGB frame
                rgb_msg = rgb_q.tryGet()
                if rgb_msg is not None:
                    with cam_frames_lock:
                        cam_frames[cid] = rgb_msg.getCvFrame()

                det_msg = det_q.tryGet()
                if det_msg is not None:
                    persons = []
                    for d in det_msg.detections:
                        if d.label == 0 and d.confidence >= 0.5:
                            # Estimate distance from bbox height
                            bb_h = (d.ymax - d.ymin)  # 0-1 normalized
                            if bb_h < 0.02:
                                continue
                            bb_h_px = bb_h * 288
                            # distance = (real_height * focal_length) / pixel_height
                            dist_m = (PERSON_HEIGHT_M * fy) / bb_h_px
                            dist_m = min(dist_m, 8.0)

                            # Horizontal position from bbox center
                            bb_cx = (d.xmin + d.xmax) / 2.0
                            # x offset in meters
                            x_m = (bb_cx - cx_frac) * dist_m * (512 / fy)

                            persons.append((x_m, 0, dist_m, d.confidence))

                    with people_lock:
                        people_positions[cid] = persons

                time.sleep(0.02)

        except Exception as e:
            print(f"[{name}] Error: {e}", flush=True)
            cam_status[cid] = "error"
            with people_lock:
                people_positions[cid] = []

        try:
            device.close()
        except Exception:
            pass
        print(f"[{name}] Reconnecting in 10s...", flush=True)
        time.sleep(10)


def render_thread():
    """Render bird's-eye view floor plan."""
    global bev_frame

    while True:
        canvas = np.zeros((FLOOR_H, FLOOR_W, 3), dtype=np.uint8)

        # Grid
        for x in range(0, FLOOR_W, SCALE):
            cv2.line(canvas, (x, 0), (x, FLOOR_H), (25, 25, 25), 1)
        for y in range(0, FLOOR_H, SCALE):
            cv2.line(canvas, (0, y), (FLOOR_W, y), (25, 25, 25), 1)

        # Meter labels
        for x_m in range(-4, 5):
            px = ORIGIN_X + x_m * SCALE
            if 0 <= px < FLOOR_W:
                cv2.putText(canvas, f"{x_m}m", (px + 2, FLOOR_H - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (50, 50, 50), 1)
        for y_m in range(1, 6):
            py = ORIGIN_Y - y_m * SCALE
            if 0 <= py < FLOOR_H:
                cv2.putText(canvas, f"{y_m}m", (5, py - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (50, 50, 50), 1)

        # Camera icons
        cam_offsets = [-150, 0, 150]
        for i, cam in enumerate(CAMERAS):
            cx = ORIGIN_X + cam_offsets[i]
            cy = ORIGIN_Y + 20
            status = cam_status.get(cam["id"], "?")
            color = cam["color"] if status == "online" else (60, 60, 60)
            pts = np.array([[cx, cy - 8], [cx - 6, cy + 4], [cx + 6, cy + 4]])
            cv2.fillPoly(canvas, [pts], color)
            cv2.putText(canvas, cam["name"], (cx - 14, cy + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
            # FOV cone
            if status == "online":
                cv2.line(canvas, (cx, cy - 8), (cx - 120, cy - 280), color, 1)
                cv2.line(canvas, (cx, cy - 8), (cx + 120, cy - 280), color, 1)

        # People
        total = 0
        with people_lock:
            for cam in CAMERAS:
                cid = cam["id"]
                color = cam["color"]
                for x_m, _, z_m, conf in people_positions.get(cid, []):
                    px = int(ORIGIN_X + x_m * SCALE)
                    py = int(ORIGIN_Y - z_m * SCALE)
                    if 0 <= px < FLOOR_W and 0 <= py < FLOOR_H:
                        r = int(6 + conf * 8)
                        # Glow effect
                        cv2.circle(canvas, (px, py), r + 4, tuple(c // 3 for c in color), -1)
                        cv2.circle(canvas, (px, py), r, color, -1)
                        cv2.circle(canvas, (px, py), r + 1, (255, 255, 255), 1)
                        # Distance
                        cv2.putText(canvas, f"{z_m:.1f}m", (px + r + 4, py + 4),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (200, 200, 200), 1)
                        total += 1

        # Header
        cv2.rectangle(canvas, (0, 0), (FLOOR_W, 35), (20, 20, 20), -1)
        cv2.putText(canvas, "BIRD'S-EYE VIEW", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(canvas, f"LIVE", (220, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        cv2.putText(canvas, f"People: {total}", (FLOOR_W - 150, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 200), 2)
        cv2.putText(canvas, time.strftime("%H:%M:%S"), (FLOOR_W - 80, FLOOR_H - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (80, 80, 80), 1)

        # Status bar
        y_s = 50
        for cam in CAMERAS:
            cid = cam["id"]
            status = cam_status.get(cid, "?")
            n = len(people_positions.get(cid, []))
            sc = (0, 200, 0) if status == "online" else (0, 0, 200) if status == "error" else (150, 150, 0)
            cv2.circle(canvas, (15, y_s), 4, sc, -1)
            cv2.putText(canvas, f"{cam['name']}: {status} ({n})",
                        (25, y_s + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (160, 160, 160), 1)
            y_s += 16

        # Compose final frame: camera feeds on top + BEV on bottom
        CAM_DISP_W = FLOOR_W // 3  # each camera width
        CAM_DISP_H = int(CAM_DISP_W * 288 / 512)  # keep aspect ratio
        cam_strip = np.zeros((CAM_DISP_H, FLOOR_W, 3), dtype=np.uint8)

        with cam_frames_lock:
            for i, cam_info in enumerate(CAMERAS):
                cid = cam_info["id"]
                if cid in cam_frames and cam_frames[cid] is not None:
                    resized = cv2.resize(cam_frames[cid], (CAM_DISP_W, CAM_DISP_H))
                    # Draw detection boxes on the feed
                    with people_lock:
                        dets = people_positions.get(cid, [])
                    # Camera label
                    cv2.putText(resized, cam_info["name"], (5, 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, cam_info["color"], 1)
                    if dets:
                        cv2.putText(resized, f"{len(dets)} person(s)", (5, CAM_DISP_H - 8),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 200), 1)
                    cam_strip[:, i * CAM_DISP_W:(i + 1) * CAM_DISP_W] = resized
                else:
                    # Offline placeholder
                    x_off = i * CAM_DISP_W
                    cv2.putText(cam_strip, cam_info["name"], (x_off + 5, 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 80), 1)
                    cv2.putText(cam_strip, "connecting...",
                                (x_off + CAM_DISP_W // 4, CAM_DISP_H // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 60, 60), 1)
                # Divider lines
                if i > 0:
                    cv2.line(cam_strip, (i * CAM_DISP_W, 0),
                             (i * CAM_DISP_W, CAM_DISP_H), (80, 80, 80), 1)

        combined = np.vstack([cam_strip, canvas])

        with frame_lock:
            bev_frame = combined.copy()
        time.sleep(0.1)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(b"""<!DOCTYPE html>
<html><head><title>Bird's-Eye View</title>
<style>
body{background:#0a0a0a;color:#eee;font-family:'SF Mono',monospace;
display:flex;flex-direction:column;align-items:center;margin:0;padding:20px}
h1{color:#0f0;margin-bottom:8px;font-size:20px}
img{border:1px solid #333;border-radius:4px}
.info{margin-top:8px;color:#666;font-size:11px}
</style></head><body>
<h1>Real-Time Bird's-Eye View</h1>
<img src="/stream" style="width:800px"/>
<div class="info">3x OAK-D-POE | YOLO Person Detection | Distance from BBox</div>
</body></html>""")
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    with frame_lock:
                        f = bev_frame.copy()
                    _, jpg = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n")
                    self.wfile.write(jpg.tobytes())
                    self.wfile.write(b"\r\n")
                    time.sleep(0.1)
            except (BrokenPipeError, ConnectionResetError):
                pass
        elif self.path == "/api/status":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            with people_lock:
                data = {
                    "cameras": {c["id"]: cam_status.get(c["id"], "?") for c in CAMERAS},
                    "people": {c["id"]: len(people_positions.get(c["id"], [])) for c in CAMERAS},
                    "total": sum(len(people_positions.get(c["id"], [])) for c in CAMERAS),
                }
            self.wfile.write(json.dumps(data).encode())
        else:
            self.send_error(404)

    def log_message(self, *a):
        pass


def main():
    print("=" * 50)
    print("Bird's-Eye View - Real-Time Person Tracker")
    print("=" * 50)
    print(f"Web UI: http://100.124.62.120:8090\n", flush=True)

    for cam in CAMERAS:
        t = threading.Thread(target=camera_thread, args=(cam,), daemon=True)
        t.start()
        time.sleep(2)

    threading.Thread(target=render_thread, daemon=True).start()

    server = HTTPServer(("0.0.0.0", 8090), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDone.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Multi-Camera Spatial Fusion Setup — Real-time streaming dashboard for
3x OAK-D-POE cameras with stereo depth, fiducial marker detection,
and calibration readiness analysis.

Hardware: Luxonis OAK-D-POE (IMX378 RGB + 2x OV9282 stereo) over PoE
Host: Raspberry Pi 5
"""

import depthai as dai
import cv2
import numpy as np
import threading
import time
import json
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse

CAMERAS = [
    {"ip": "169.254.1.10",  "name": "Camera 1", "id": "cam1"},
    {"ip": "169.254.1.11",  "name": "Camera 2", "id": "cam2"},
    {"ip": "169.254.1.222", "name": "Camera 3", "id": "cam3"},
]

WIDTH, HEIGHT, FPS = 640, 400, 10

# Blue tape HSV range
BLUE_LOW = np.array([90, 80, 50])
BLUE_HIGH = np.array([130, 255, 255])
MIN_MARKER_AREA = 100
MAX_MARKER_AREA = 15000

frames = {}
depth_frames = {}
statuses = {}
cam_stats = {}
marker_data = {}
locks = {}

for cam in CAMERAS:
    ip = cam["ip"]
    frames[ip] = None
    depth_frames[ip] = None
    statuses[ip] = "connecting"
    cam_stats[ip] = {}
    marker_data[ip] = []
    locks[ip] = threading.Lock()

overlap_info = {"pairs": [], "suggestions": [], "marker_matrix": {}}
overlap_lock = threading.Lock()

MARKER_LABELS = ["A", "B", "C", "D", "E", "F"]


def detect_blue_markers(frame):
    """Detect blue tape markers (square with X) in frame."""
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

        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        if rw > 0 and rh > 0:
            rect_aspect = min(rw, rh) / max(rw, rh)
            if rect_aspect < 0.4:
                continue

        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0
        if solidity < 0.5:
            continue

        cx, cy = x + w // 2, y + h // 2
        nx = cx / frame.shape[1]
        ny = cy / frame.shape[0]

        # Top edge gets ceiling reflections; other edges stay permissive
        if nx < 0.01 or nx > 0.99 or ny < 0.07 or ny > 0.99:
            continue

        col = "left" if nx < 0.33 else "center" if nx < 0.66 else "right"
        row = "top" if ny < 0.33 else "middle" if ny < 0.66 else "bottom"

        markers.append({
            "cx": cx, "cy": cy, "w": w, "h": h,
            "area": int(area),
            "nx": round(nx, 3), "ny": round(ny, 3),
            "region": f"{row}-{col}",
        })

    markers.sort(key=lambda m: m["cx"])
    for i, m in enumerate(markers):
        m["label"] = MARKER_LABELS[i] if i < len(MARKER_LABELS) else f"M{i}"

    return markers


def draw_markers(frame, markers):
    """Draw marker annotations on frame."""
    for m in markers:
        cx, cy, w, h = m["cx"], m["cy"], m["w"], m["h"]
        x1, y1 = cx - w // 2 - 5, cy - h // 2 - 5
        x2, y2 = cx + w // 2 + 5, cy + h // 2 + 5

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.line(frame, (cx - 12, cy), (cx + 12, cy), (0, 255, 255), 1)
        cv2.line(frame, (cx, cy - 12), (cx, cy + 12), (0, 255, 255), 1)

        label = f"{m['label']} ({m['region']})"
        cv2.putText(frame, label, (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)


def compute_analysis():
    """Analyze camera coverage, markers, and compute suggestions."""
    suggestions = []
    pairs = []
    marker_matrix = {}

    active = [(c, cam_stats[c["ip"]]) for c in CAMERAS
              if statuses[c["ip"]] == "online" and cam_stats[c["ip"]].get("depth_median")]

    all_markers = {}
    for cam in CAMERAS:
        ip = cam["ip"]
        with locks[ip]:
            mlist = list(marker_data[ip])
        all_markers[cam["name"]] = mlist
        marker_matrix[cam["name"]] = len(mlist)

    total_cams = len(active)
    total_markers_seen = sum(len(v) for v in all_markers.values())

    if total_markers_seen == 0 and total_cams > 0:
        suggestions.append({
            "type": "warning",
            "msg": "No blue markers detected by any camera. Ensure markers are blue tape squares with X pattern and lighting is adequate."
        })
    else:
        for cam_name, mlist in all_markers.items():
            n = len(mlist)
            if n == 0:
                suggestions.append({
                    "type": "error",
                    "msg": f"{cam_name}: No markers visible. Adjust angle to see at least 2 markers."
                })
            elif n == 1:
                pos = mlist[0]["region"]
                suggestions.append({
                    "type": "warning",
                    "msg": f"{cam_name}: Only 1 marker detected ({pos}). Calibration requires at least 2. Widen FOV or add markers."
                })
            elif n == 2:
                positions = [m["region"] for m in mlist]
                suggestions.append({
                    "type": "ok",
                    "msg": f"{cam_name}: 2 markers detected ({', '.join(positions)}). Meets minimum calibration requirement."
                })
            else:
                positions = [m["region"] for m in mlist]
                suggestions.append({
                    "type": "ok",
                    "msg": f"{cam_name}: {n} markers detected ({', '.join(positions)}). Good coverage!"
                })

        cam_names = list(all_markers.keys())
        for i in range(len(cam_names)):
            for j in range(i + 1, len(cam_names)):
                c1, c2 = cam_names[i], cam_names[j]
                r1 = set(m["region"] for m in all_markers[c1])
                r2 = set(m["region"] for m in all_markers[c2])
                shared = r1 & r2
                n1, n2 = len(all_markers[c1]), len(all_markers[c2])
                if n1 > 0 and n2 > 0:
                    if len(shared) > 0:
                        suggestions.append({
                            "type": "ok",
                            "msg": f"{c1} + {c2}: Markers overlap in {', '.join(shared)} region(s) — suitable for fusion!"
                        })
                    else:
                        suggestions.append({
                            "type": "warning",
                            "msg": f"{c1} + {c2}: No shared markers visible. Adjust cameras to share at least 1 marker."
                        })

    for cam, st in active:
        med = st.get("depth_median", 0)
        cov = st.get("valid_pct", 0)
        name = cam["name"]

        if med < 500:
            suggestions.append({
                "type": "warning",
                "msg": f"{name}: Too close ({med/1000:.1f}m). Move back or tilt up to widen FOV."
            })
        elif med > 5000:
            suggestions.append({
                "type": "warning",
                "msg": f"{name}: Too far ({med/1000:.1f}m). Depth accuracy degrades beyond 5m."
            })

        if cov < 40:
            suggestions.append({
                "type": "warning",
                "msg": f"{name}: Low depth coverage ({cov:.0f}%). Check for occlusion or reflective surfaces."
            })

    for i in range(len(active)):
        for j in range(i + 1, len(active)):
            c1, s1 = active[i]
            c2, s2 = active[j]
            d1 = s1.get("depth_median", 0)
            d2 = s2.get("depth_median", 0)
            diff = abs(d1 - d2)
            ratio = min(d1, d2) / max(d1, d2) if max(d1, d2) > 0 else 0
            pairs.append({
                "cam1": c1["name"], "cam2": c2["name"],
                "depth1": d1, "depth2": d2,
                "diff_m": diff / 1000, "similarity": ratio
            })

    suggestions.append({"type": "info", "msg": "--- Setup Checklist ---"})
    suggestions.append({"type": "info", "msg": "1. Each camera must see at least 2 markers."})
    suggestions.append({"type": "info", "msg": "2. Each marker must be visible to at least 2 cameras."})
    suggestions.append({"type": "info", "msg": "3. Place markers on the ground in a triangular pattern within shared FOV."})
    suggestions.append({"type": "info", "msg": "4. Mount cameras at 2\u20133m height, tilted down 30\u201345\u00b0."})
    suggestions.append({"type": "info", "msg": "5. Run multi-cam-calibration after adjustments."})

    return pairs, suggestions, marker_matrix


def camera_worker(ip, name):
    while True:
        statuses[ip] = "connecting"
        print(f"[...] {name} ({ip}): connecting...", flush=True)
        try:
            dev_info = dai.DeviceInfo(ip)
            device = dai.Device(dev_info)

            pipeline = dai.Pipeline(device)

            cam_node = pipeline.create(dai.node.ColorCamera)
            cam_node.setPreviewSize(WIDTH, HEIGHT)
            cam_node.setInterleaved(False)
            cam_node.setFps(FPS)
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
            stereo.setSubpixel(False)
            stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)

            left.out.link(stereo.left)
            right.out.link(stereo.right)

            depth_q = stereo.depth.createOutputQueue(maxSize=2, blocking=False)

            pipeline.start()
            statuses[ip] = "online"
            print(f"[OK] {name} ({ip}) streaming RGB + Depth", flush=True)

            while True:
                rgb_data = rgb_q.tryGet()
                if rgb_data is not None:
                    frame = rgb_data.getCvFrame()

                    markers = detect_blue_markers(frame)
                    with locks[ip]:
                        marker_data[ip] = markers

                    draw_markers(frame, markers)

                    n_markers = len(markers)
                    color = (0, 255, 0) if n_markers >= 2 else (0, 165, 255) if n_markers == 1 else (0, 0, 255)
                    cv2.putText(frame, f"{name} | Markers: {n_markers}", (10, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                    _, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    with locks[ip]:
                        frames[ip] = jpeg.tobytes()

                depth_data = depth_q.tryGet()
                if depth_data is not None:
                    depth_map = depth_data.getCvFrame()
                    valid = depth_map[depth_map > 0]
                    stats = {
                        "depth_median": int(np.median(valid)) if len(valid) > 0 else 0,
                        "depth_min": int(np.min(valid)) if len(valid) > 0 else 0,
                        "depth_max": int(np.max(valid)) if len(valid) > 0 else 0,
                        "valid_pct": float(len(valid) / depth_map.size * 100),
                        "timestamp": time.time(),
                    }
                    cam_stats[ip] = stats

                    depth_vis = np.zeros((*depth_map.shape, 3), dtype=np.uint8)
                    if len(valid) > 0:
                        norm = np.clip(depth_map.astype(np.float32) / 6000 * 255, 0, 255).astype(np.uint8)
                        depth_vis = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
                        depth_vis[depth_map == 0] = 0

                    med_m = stats["depth_median"] / 1000
                    cv2.putText(depth_vis, f"{name} Depth: {med_m:.1f}m",
                                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    _, djpeg = cv2.imencode('.jpg', depth_vis, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    with locks[ip]:
                        depth_frames[ip] = djpeg.tobytes()

                if rgb_data is None and depth_data is None:
                    time.sleep(0.01)

        except Exception as e:
            print(f"[ERR] {name} ({ip}): {e}", flush=True)
            statuses[ip] = "offline"
            try:
                device.close()
            except:
                pass
            time.sleep(5)


def analysis_worker():
    while True:
        time.sleep(3)
        pairs, suggestions, marker_matrix = compute_analysis()
        with overlap_lock:
            overlap_info["pairs"] = pairs
            overlap_info["suggestions"] = suggestions
            overlap_info["marker_matrix"] = marker_matrix


HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Multi-Camera Spatial Fusion Dashboard</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:#0a0c10;color:#e0e0e0;font-family:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:13px}

/* Header */
header{background:linear-gradient(135deg,#0f1320 0%,#161b2e 100%);border-bottom:1px solid #1e2740;padding:12px 24px;display:flex;align-items:center;justify-content:space-between}
header .brand{display:flex;align-items:center;gap:12px}
header .logo{width:32px;height:32px;background:linear-gradient(135deg,#3b82f6,#8b5cf6);border-radius:8px;display:flex;align-items:center;justify-content:center;font-weight:800;font-size:14px;color:#fff}
header h1{font-size:15px;font-weight:600;color:#fff;letter-spacing:-0.3px}
header .subtitle{font-size:11px;color:#64748b;font-weight:400}
.status-bar{display:flex;gap:16px;font-size:11px;font-weight:500}
.dot{width:8px;height:8px;border-radius:50%;display:inline-block;margin-right:5px;background:#f59e0b;vertical-align:middle}
.dot.online{background:#22c55e;box-shadow:0 0 8px #22c55e66}
.dot.offline{background:#ef4444;box-shadow:0 0 8px #ef444466}
.dot.connecting{animation:pulse 1.2s ease-in-out infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.2}}

/* Layout */
.main{display:flex;height:calc(100vh - 56px)}
.feeds{flex:1;overflow-y:auto;padding:12px;background:#0a0c10}
.panel{width:400px;background:#0f1218;border-left:1px solid #1e2740;overflow-y:auto;padding:16px}

/* Camera feeds */
.cam-row{display:flex;gap:8px;margin-bottom:10px}
.cam-box{flex:1;background:#111520;border:1px solid #1e2740;border-radius:8px;overflow:hidden;position:relative;transition:border-color .2s}
.cam-box:hover{border-color:#3b82f6}
.cam-box img{width:100%;display:block}
.cam-label{font-size:11px;padding:6px 10px;background:linear-gradient(180deg,#0f1320,#111520);color:#94a3b8;display:flex;justify-content:space-between;font-weight:500}
.cam-label .val{color:#60a5fa}

/* Mode toggle */
.mode-toggle{display:flex;gap:4px;margin-bottom:12px;background:#111520;border-radius:8px;padding:3px;border:1px solid #1e2740}
.mode-toggle button{flex:1;padding:7px 12px;background:transparent;border:none;color:#64748b;border-radius:6px;cursor:pointer;font-size:11px;font-weight:600;transition:all .2s}
.mode-toggle button.active{background:linear-gradient(135deg,#3b82f6,#2563eb);color:#fff;box-shadow:0 2px 8px #3b82f644}
.mode-toggle button:hover:not(.active){color:#94a3b8;background:#1e2740}

/* Panel sections */
h2{font-size:12px;color:#94a3b8;margin:16px 0 8px;padding-bottom:6px;border-bottom:1px solid #1e2740;text-transform:uppercase;letter-spacing:0.8px;font-weight:600}
h2:first-child{margin-top:0}

/* Suggestions */
.suggestion{padding:10px 12px;margin-bottom:6px;border-radius:6px;font-size:12px;line-height:1.6;font-weight:400}
.suggestion.ok{background:linear-gradient(135deg,#052e16,#064e3b);border-left:3px solid #22c55e;color:#86efac}
.suggestion.warning{background:linear-gradient(135deg,#2a1700,#451a03);border-left:3px solid #f59e0b;color:#fcd34d}
.suggestion.error{background:linear-gradient(135deg,#2a0505,#450a0a);border-left:3px solid #ef4444;color:#fca5a5}
.suggestion.info{background:linear-gradient(135deg,#0c1a3d,#172554);border-left:3px solid #3b82f6;color:#93c5fd}

/* Marker grid */
.marker-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:4px;margin-bottom:10px;font-size:11px}
.marker-grid .hdr{background:#1e2740;padding:8px 6px;text-align:center;border-radius:4px;font-weight:700;color:#e2e8f0;text-transform:uppercase;font-size:10px;letter-spacing:0.5px}
.marker-grid .cell{background:#111520;padding:8px 6px;text-align:center;border-radius:4px;border:1px solid #1e2740;font-weight:600}
.marker-grid .cell.good{background:#052e16;color:#4ade80;border-color:#16a34a44}
.marker-grid .cell.bad{background:#2a0505;color:#f87171;border-color:#dc262644}
.marker-grid .cell.warn{background:#2a1700;color:#fbbf24;border-color:#d9770644}

/* Stats */
.stat-grid{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:10px}
.stat{background:#111520;border:1px solid #1e2740;border-radius:6px;padding:10px;text-align:center}
.stat .num{font-size:20px;font-weight:800;background:linear-gradient(135deg,#60a5fa,#818cf8);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text}
.stat .lbl{font-size:10px;color:#64748b;margin-top:3px;text-transform:uppercase;letter-spacing:0.5px}

/* Pairs */
.pair{background:#111520;border:1px solid #1e2740;border-radius:6px;padding:10px;margin-bottom:6px;font-size:12px}
.pair .bar{height:4px;background:#1e2740;border-radius:2px;margin-top:6px;overflow:hidden}
.pair .bar-fill{height:100%;border-radius:2px;transition:width .4s ease}

/* Score */
.score{font-size:56px;font-weight:900;text-align:center;margin:12px 0 4px;letter-spacing:-2px}
.score.good{background:linear-gradient(135deg,#22c55e,#4ade80);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text}
.score.ok{background:linear-gradient(135deg,#f59e0b,#fbbf24);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text}
.score.bad{background:linear-gradient(135deg,#ef4444,#f87171);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text}
.score-lbl{text-align:center;font-size:11px;color:#64748b;margin-bottom:12px;line-height:1.6}

/* Button */
.refresh-btn{width:100%;padding:10px;background:linear-gradient(135deg,#3b82f6,#2563eb);border:none;color:#fff;border-radius:6px;cursor:pointer;font-size:12px;font-weight:600;margin-top:12px;transition:all .2s;letter-spacing:0.3px}
.refresh-btn:hover{background:linear-gradient(135deg,#2563eb,#1d4ed8);box-shadow:0 4px 12px #3b82f644}

/* Hardware badge */
.hw-badge{display:inline-flex;align-items:center;gap:6px;background:#111520;border:1px solid #1e2740;border-radius:6px;padding:4px 10px;font-size:10px;color:#64748b}
.hw-badge .chip{background:linear-gradient(135deg,#8b5cf6,#6366f1);color:#fff;padding:2px 6px;border-radius:3px;font-weight:700;font-size:9px}
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="logo">SF</div>
    <div>
      <h1>Multi-Camera Spatial Fusion</h1>
      <div class="subtitle">OAK-D-POE Stereo Depth &middot; Marker Detection &middot; Calibration Readiness</div>
    </div>
  </div>
  <div style="display:flex;align-items:center;gap:16px">
    <div class="hw-badge"><span class="chip">PoE</span> 3x OAK-D-POE &rarr; Raspberry Pi 5</div>
    <div class="status-bar" id="status-bar"></div>
  </div>
</header>
<div class="main">
  <div class="feeds">
    <div class="mode-toggle">
      <button class="active" onclick="setMode('rgb',this)">RGB + Markers</button>
      <button onclick="setMode('depth',this)">Depth Map</button>
      <button onclick="setMode('both',this)">Side by Side</button>
    </div>
    <div id="feed-container"></div>
  </div>
  <div class="panel">
    <h2>Marker Detection</h2>
    <div id="marker-summary"></div>
    <h2>Calibration Readiness</h2>
    <div id="score-container"></div>
    <h2>Recommendations</h2>
    <div id="suggestions"></div>
    <h2>Depth Statistics</h2>
    <div id="stats-container"></div>
    <h2>Camera Pairs</h2>
    <div id="pairs-container"></div>
    <button class="refresh-btn" onclick="fetchAnalysis()">Refresh Analysis</button>
  </div>
</div>
<script>
const CAMS = [
  {ip:"169.254.1.10", name:"Camera 1", id:"cam1"},
  {ip:"169.254.1.11", name:"Camera 2", id:"cam2"},
  {ip:"169.254.1.222", name:"Camera 3", id:"cam3"}
];
let mode = "rgb";

document.getElementById("status-bar").innerHTML = CAMS.map(c =>
  `<span><span class="dot connecting" id="d-${c.ip}"></span>${c.name}</span>`
).join("");

function setMode(m, btn) {
  mode = m;
  document.querySelectorAll(".mode-toggle button").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  renderFeeds();
}

function renderFeeds() {
  const ct = document.getElementById("feed-container");
  ct.innerHTML = CAMS.map(c => {
    if (mode === "rgb") {
      return `<div class="cam-row"><div class="cam-box">
        <img src="/stream/rgb/${c.ip}" onerror="this.style.opacity=0.3">
        <div class="cam-label"><span>${c.name}</span><span class="val" id="mcount-${c.ip}">--</span></div>
      </div></div>`;
    } else if (mode === "depth") {
      return `<div class="cam-row"><div class="cam-box">
        <img src="/stream/depth/${c.ip}" onerror="this.style.opacity=0.3">
        <div class="cam-label"><span>${c.name} &mdash; Depth</span></div>
      </div></div>`;
    } else {
      return `<div class="cam-row">
        <div class="cam-box"><img src="/stream/rgb/${c.ip}"><div class="cam-label">${c.name} RGB</div></div>
        <div class="cam-box"><img src="/stream/depth/${c.ip}"><div class="cam-label">${c.name} Depth</div></div>
      </div>`;
    }
  }).join("");
}

function renderMarkerSummary(matrix) {
  const ct = document.getElementById("marker-summary");
  if (!matrix || Object.keys(matrix).length === 0) { ct.innerHTML = "<div class='suggestion info'>Awaiting data...</div>"; return; }
  let html = '<div class="marker-grid">';
  html += '<div class="hdr">Camera</div><div class="hdr">Markers</div><div class="hdr">Status</div><div class="hdr">Ready</div>';
  for (const [cam, count] of Object.entries(matrix)) {
    const cls = count >= 2 ? "good" : count === 1 ? "warn" : "bad";
    const status = count >= 2 ? "Ready" : count === 1 ? "Low" : "None";
    const icon = count >= 2 ? "OK" : "!!";
    html += `<div class="cell">${cam}</div><div class="cell ${cls}">${count}</div><div class="cell ${cls}">${status}</div><div class="cell ${cls}">${icon}</div>`;
  }
  html += '</div>';
  ct.innerHTML = html;
}

function renderScore(matrix) {
  const ct = document.getElementById("score-container");
  if (!matrix || Object.keys(matrix).length === 0) { ct.innerHTML = ""; return; }
  const vals = Object.values(matrix);
  const total = vals.length;
  const ready = vals.filter(v => v >= 2).length;
  const pct = Math.round(ready / total * 100);
  const cls = pct === 100 ? "good" : pct >= 50 ? "ok" : "bad";
  const msg = pct === 100 ? "All cameras ready &mdash; proceed to calibration!" : pct >= 50 ? "Some cameras need adjustment" : "Most cameras lack sufficient marker visibility";
  ct.innerHTML = `<div class="score ${cls}">${pct}%</div><div class="score-lbl">${ready}/${total} cameras see 2+ markers<br>${msg}</div>`;
}

function renderSuggestions(analysis) {
  document.getElementById("suggestions").innerHTML = (analysis.suggestions || []).map(s =>
    `<div class="suggestion ${s.type}">${s.msg}</div>`
  ).join("");
}

function renderPairs(pairs) {
  const ct = document.getElementById("pairs-container");
  if (!pairs || pairs.length === 0) { ct.innerHTML = ""; return; }
  ct.innerHTML = pairs.map(p => {
    const sim = (p.similarity * 100).toFixed(0);
    const color = p.similarity > 0.7 ? "#22c55e" : p.similarity > 0.4 ? "#f59e0b" : "#ef4444";
    return `<div class="pair"><strong>${p.cam1}</strong> &harr; <strong>${p.cam2}</strong> &nbsp;|&nbsp; Depth delta: ${p.diff_m.toFixed(1)}m &nbsp;|&nbsp; Match: ${sim}%
      <div class="bar"><div class="bar-fill" style="width:${sim}%;background:${color}"></div></div></div>`;
  }).join("");
}

function renderStats(data) {
  const ct = document.getElementById("stats-container");
  ct.innerHTML = CAMS.map(c => {
    const s = data[c.ip] || {};
    const med = s.depth_median ? (s.depth_median/1000).toFixed(1) : "--";
    const pct = s.valid_pct ? s.valid_pct.toFixed(0) : "--";
    return `<div style="margin-bottom:8px"><div style="font-size:12px;color:#e2e8f0;margin-bottom:4px;font-weight:600">${c.name}</div>
      <div class="stat-grid">
        <div class="stat"><div class="num">${med}m</div><div class="lbl">Median Depth</div></div>
        <div class="stat"><div class="num">${pct}%</div><div class="lbl">Coverage</div></div>
      </div></div>`;
  }).join("");
}

async function fetchAnalysis() {
  try {
    const [statusRes, statsRes, analysisRes] = await Promise.all([
      fetch("/api/status"), fetch("/api/stats"), fetch("/api/analysis")
    ]);
    const status = await statusRes.json();
    const stats = await statsRes.json();
    const analysis = await analysisRes.json();

    for (const [ip, s] of Object.entries(status)) {
      const dot = document.getElementById("d-" + ip);
      if (dot) dot.className = "dot " + s;
    }
    renderStats(stats);
    renderMarkerSummary(analysis.marker_matrix);
    renderScore(analysis.marker_matrix);
    renderSuggestions(analysis);
    renderPairs(analysis.pairs);
  } catch(e) {}
}

renderFeeds();
fetchAnalysis();
setInterval(fetchAnalysis, 3000);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        path = urlparse(self.path).path

        if path == '/':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.end_headers()
            self.wfile.write(HTML.encode())

        elif path.startswith('/stream/rgb/'):
            ip = path[len('/stream/rgb/'):]
            self._stream(ip, frames)

        elif path.startswith('/stream/depth/'):
            ip = path[len('/stream/depth/'):]
            self._stream(ip, depth_frames)

        elif path == '/api/status':
            self._json(statuses)

        elif path == '/api/stats':
            self._json(cam_stats)

        elif path == '/api/analysis':
            with overlap_lock:
                self._json(overlap_info)

        elif path == '/api/markers':
            with locks[list(locks.keys())[0]]:
                pass
            self._json({c["name"]: marker_data[c["ip"]] for c in CAMERAS})

        else:
            self.send_error(404)

    def _json(self, data):
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(json.dumps(data, default=str).encode())

    def _stream(self, ip, source):
        if ip not in source:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
        self.send_header('Cache-Control', 'no-cache')
        self.end_headers()
        try:
            while True:
                with locks[ip]:
                    jpeg = source[ip]
                if jpeg:
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\n\r\n')
                    self.wfile.write(jpeg)
                    self.wfile.write(b'\r\n')
                    self.wfile.flush()
                time.sleep(0.1)
        except (BrokenPipeError, ConnectionResetError):
            pass


class ThreadedHTTPServer(HTTPServer):
    def process_request(self, request, client_address):
        t = threading.Thread(target=self._handle, args=(request, client_address), daemon=True)
        t.start()

    def _handle(self, request, client_address):
        try:
            self.finish_request(request, client_address)
        except Exception:
            pass
        finally:
            self.shutdown_request(request)


if __name__ == '__main__':
    port = 8080

    server = ThreadedHTTPServer(('0.0.0.0', port), Handler)
    st = threading.Thread(target=server.serve_forever, daemon=True)
    st.start()
    print(f"\n=== Multi-Camera Spatial Fusion Dashboard ===", flush=True)
    print(f"http://orbit:{port}", flush=True)
    print(f"=============================================\n", flush=True)

    at = threading.Thread(target=analysis_worker, daemon=True)
    at.start()

    for cam in CAMERAS:
        t = threading.Thread(target=camera_worker,
                             args=(cam["ip"], cam["name"]), daemon=True)
        t.start()
        time.sleep(1)

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutdown.", flush=True)
        server.server_close()

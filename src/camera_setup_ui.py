#!/usr/bin/env python3
"""
Camera Setup Web UI — streams 3 OAK-D-POE cameras with depth analysis,
blue marker detection, and placement suggestions for spatial-detection-fusion.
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

# Blue tape HSV range (adjust if needed)
BLUE_LOW = np.array([90, 80, 50])
BLUE_HIGH = np.array([130, 255, 255])
MIN_MARKER_AREA = 100
MAX_MARKER_AREA = 15000

frames = {}
depth_frames = {}
statuses = {}
cam_stats = {}
marker_data = {}  # Per-camera detected markers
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
    """Detect blue tape markers (square with X) in frame. Returns list of marker dicts."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, BLUE_LOW, BLUE_HIGH)

    # Clean up noise
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    markers = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_MARKER_AREA or area > MAX_MARKER_AREA:
            continue

        # Check squareness — blue tape marker should be roughly square
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / h if h > 0 else 0
        if aspect < 0.5 or aspect > 2.0:
            continue

        # Filter out elongated shapes (not a square marker)
        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        if rw > 0 and rh > 0:
            rect_aspect = min(rw, rh) / max(rw, rh)
            if rect_aspect < 0.4:
                continue

        # Solidity check — marker should be mostly filled
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0
        if solidity < 0.5:
            continue

        cx, cy = x + w // 2, y + h // 2

        # Normalized position (0-1)
        nx = cx / frame.shape[1]
        ny = cy / frame.shape[0]

        # Only reject detections in the outermost 1% pixel border (lens artifacts)
        if nx < 0.01 or nx > 0.99 or ny < 0.01 or ny > 0.99:
            continue

        # Region label
        col = "left" if nx < 0.33 else "center" if nx < 0.66 else "right"
        row = "top" if ny < 0.33 else "middle" if ny < 0.66 else "bottom"

        markers.append({
            "cx": cx, "cy": cy, "w": w, "h": h,
            "area": int(area),
            "nx": round(nx, 3), "ny": round(ny, 3),
            "region": f"{row}-{col}",
        })

    # Sort by x position for consistent labeling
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

        # Bright cyan box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

        # Crosshair
        cv2.line(frame, (cx - 12, cy), (cx + 12, cy), (0, 255, 255), 1)
        cv2.line(frame, (cx, cy - 12), (cx, cy + 12), (0, 255, 255), 1)

        # Label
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

    # --- Marker analysis ---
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
            "msg": "所有相机均未检测到蓝色标记点。请确认标记为蓝色胶带方块+X，且光线充足。"
        })
    else:
        for cam_name, mlist in all_markers.items():
            n = len(mlist)
            if n == 0:
                suggestions.append({
                    "type": "error",
                    "msg": f"{cam_name}：看不到任何标记点。请调整角度，至少要看到 2 个标记。"
                })
            elif n == 1:
                pos = mlist[0]["region"]
                suggestions.append({
                    "type": "warning",
                    "msg": f"{cam_name}：只看到 1 个标记（{pos}）。标定至少需要 2 个，请调宽视角或增加标记。"
                })
            elif n == 2:
                positions = [m["region"] for m in mlist]
                suggestions.append({
                    "type": "ok",
                    "msg": f"{cam_name}：看到 2 个标记（{', '.join(positions)}）。满足标定最低要求。"
                })
            else:
                positions = [m["region"] for m in mlist]
                suggestions.append({
                    "type": "ok",
                    "msg": f"{cam_name}：看到 {n} 个标记（{', '.join(positions)}）。覆盖良好！"
                })

        # Check which markers are shared between cameras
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
                            "msg": f"{c1} + {c2}：标记在 {', '.join(shared)} 区域重叠，适合融合！"
                        })
                    else:
                        suggestions.append({
                            "type": "warning",
                            "msg": f"{c1} + {c2}：没有共同可见的标记。请调整相机让它们至少共享 1 个标记点。"
                        })

    # --- Depth analysis ---
    for cam, st in active:
        med = st.get("depth_median", 0)
        cov = st.get("valid_pct", 0)
        name = cam["name"]

        if med < 500:
            suggestions.append({
                "type": "warning",
                "msg": f"{name}：距离过近（{med/1000:.1f}m），请后移或上仰扩大视野。"
            })
        elif med > 5000:
            suggestions.append({
                "type": "warning",
                "msg": f"{name}：距离过远（{med/1000:.1f}m），超过 5m 深度精度下降。"
            })

        if cov < 40:
            suggestions.append({
                "type": "warning",
                "msg": f"{name}：深度覆盖率低（{cov:.0f}%），请检查是否有遮挡。"
            })

    # --- Camera pairs depth comparison ---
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

    # --- General tips ---
    suggestions.append({"type": "info", "msg": "--- 设置清单 ---"})
    suggestions.append({"type": "info", "msg": "1. 每台相机至少要看到 2 个标记点。"})
    suggestions.append({"type": "info", "msg": "2. 每个标记点至少要被 2 台相机看到。"})
    suggestions.append({"type": "info", "msg": "3. 标记点放在地面上，在共同视野内排成三角形。"})
    suggestions.append({"type": "info", "msg": "4. 相机安装高度 2-3m，向下倾斜 30-45 度。"})
    suggestions.append({"type": "info", "msg": "5. 调整完毕后，重新执行 multi-cam-calibration。"})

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

                    # Detect markers
                    markers = detect_blue_markers(frame)
                    with locks[ip]:
                        marker_data[ip] = markers

                    # Draw markers
                    draw_markers(frame, markers)

                    # Camera name + marker count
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
<title>Camera Setup - Spatial Fusion</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:#0f1117;color:#e0e0e0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}
header{background:#161922;border-bottom:1px solid #2a2d3a;padding:10px 20px;display:flex;align-items:center;justify-content:space-between}
header h1{font-size:16px;font-weight:600;color:#fff}
.status-bar{display:flex;gap:14px;font-size:12px}
.dot{width:8px;height:8px;border-radius:50%;display:inline-block;margin-right:4px;background:#f59e0b}
.dot.online{background:#22c55e;box-shadow:0 0 6px #22c55e88}
.dot.offline{background:#ef4444}
.dot.connecting{animation:pulse 1s infinite}
@keyframes pulse{50%{opacity:.3}}
.main{display:flex;height:calc(100vh - 44px)}
.feeds{flex:1;overflow-y:auto;padding:8px}
.panel{width:380px;background:#161922;border-left:1px solid #2a2d3a;overflow-y:auto;padding:12px}
.cam-row{display:flex;gap:6px;margin-bottom:8px}
.cam-box{flex:1;background:#1a1d28;border:1px solid #2a2d3a;border-radius:6px;overflow:hidden;position:relative}
.cam-box img{width:100%;display:block}
.cam-label{font-size:11px;padding:4px 8px;background:#1e2130;color:#aaa;display:flex;justify-content:space-between}
.cam-label .val{color:#3b82f6}
.mode-toggle{display:flex;gap:4px;margin-bottom:8px}
.mode-toggle button{flex:1;padding:6px;background:#2a2d3a;border:1px solid #3a3d4a;color:#ccc;border-radius:4px;cursor:pointer;font-size:12px}
.mode-toggle button.active{background:#3b82f6;border-color:#3b82f6;color:#fff}
h2{font-size:14px;color:#fff;margin:12px 0 8px;padding-bottom:4px;border-bottom:1px solid #2a2d3a}
.suggestion{padding:8px 10px;margin-bottom:6px;border-radius:5px;font-size:12px;line-height:1.5}
.suggestion.ok{background:#064e3b;border-left:3px solid #22c55e}
.suggestion.warning{background:#451a03;border-left:3px solid #f59e0b}
.suggestion.error{background:#450a0a;border-left:3px solid #ef4444}
.suggestion.info{background:#172554;border-left:3px solid #3b82f6}
.marker-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:4px;margin-bottom:10px;font-size:12px}
.marker-grid .hdr{background:#2a2d3a;padding:6px;text-align:center;border-radius:3px;font-weight:600;color:#fff}
.marker-grid .cell{background:#1a1d28;padding:6px;text-align:center;border-radius:3px;border:1px solid #2a2d3a}
.marker-grid .cell.good{background:#064e3b;color:#22c55e}
.marker-grid .cell.bad{background:#450a0a;color:#ef4444}
.marker-grid .cell.warn{background:#451a03;color:#f59e0b}
.stat-grid{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:10px}
.stat{background:#1a1d28;border:1px solid #2a2d3a;border-radius:5px;padding:8px;text-align:center}
.stat .num{font-size:18px;font-weight:700;color:#3b82f6}
.stat .lbl{font-size:10px;color:#888;margin-top:2px}
.pair{background:#1a1d28;border:1px solid #2a2d3a;border-radius:5px;padding:8px;margin-bottom:6px;font-size:12px}
.pair .bar{height:4px;background:#2a2d3a;border-radius:2px;margin-top:4px}
.pair .bar-fill{height:100%;border-radius:2px;transition:width .3s}
.refresh-btn{width:100%;padding:8px;background:#2563eb;border:none;color:#fff;border-radius:5px;cursor:pointer;font-size:12px;margin-top:8px}
.refresh-btn:hover{background:#1d4ed8}
.score{font-size:48px;font-weight:800;text-align:center;margin:10px 0}
.score.good{color:#22c55e}
.score.ok{color:#f59e0b}
.score.bad{color:#ef4444}
.score-lbl{text-align:center;font-size:11px;color:#888;margin-bottom:10px}
</style>
</head>
<body>
<header>
  <h1>相机设置 - 空间检测融合</h1>
  <div class="status-bar" id="status-bar"></div>
</header>
<div class="main">
  <div class="feeds">
    <div class="mode-toggle">
      <button class="active" onclick="setMode('rgb',this)">RGB + 标记</button>
      <button onclick="setMode('depth',this)">深度图</button>
      <button onclick="setMode('both',this)">并排</button>
    </div>
    <div id="feed-container"></div>
  </div>
  <div class="panel">
    <h2>标记检测</h2>
    <div id="marker-summary"></div>
    <h2>就绪评分</h2>
    <div id="score-container"></div>
    <h2>调整建议</h2>
    <div id="suggestions"></div>
    <h2>深度统计</h2>
    <div id="stats-container"></div>
    <h2>相机配对</h2>
    <div id="pairs-container"></div>
    <button class="refresh-btn" onclick="fetchAnalysis()">刷新分析</button>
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
        <div class="cam-label"><span>${c.name} Depth</span></div>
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
  if (!matrix || Object.keys(matrix).length === 0) { ct.innerHTML = "<div class='suggestion info'>等待数据...</div>"; return; }
  let html = '<div class="marker-grid">';
  html += '<div class="hdr">相机</div><div class="hdr">标记数</div><div class="hdr">状态</div><div class="hdr">OK?</div>';
  for (const [cam, count] of Object.entries(matrix)) {
    const cls = count >= 2 ? "good" : count === 1 ? "warn" : "bad";
    const status = count >= 2 ? "就绪" : count === 1 ? "不足" : "无";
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
  const msg = pct === 100 ? "所有相机已就绪，可以开始标定！" : pct >= 50 ? "部分相机需要调整" : "多数相机看不到足够的标记点";
  ct.innerHTML = `<div class="score ${cls}">${pct}%</div><div class="score-lbl">${ready}/${total} 台相机看到 2+ 个标记<br>${msg}</div>`;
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
    return `<div class="pair"><strong>${p.cam1}</strong> - <strong>${p.cam2}</strong> | 深度差: ${p.diff_m.toFixed(1)}m | 匹配度: ${sim}%
      <div class="bar"><div class="bar-fill" style="width:${sim}%;background:${color}"></div></div></div>`;
  }).join("");
}

function renderStats(data) {
  const ct = document.getElementById("stats-container");
  ct.innerHTML = CAMS.map(c => {
    const s = data[c.ip] || {};
    const med = s.depth_median ? (s.depth_median/1000).toFixed(1) : "--";
    const pct = s.valid_pct ? s.valid_pct.toFixed(0) : "--";
    return `<div style="margin-bottom:6px"><div style="font-size:12px;color:#fff;margin-bottom:4px">${c.name}</div>
      <div class="stat-grid">
        <div class="stat"><div class="num">${med}m</div><div class="lbl">中位深度</div></div>
        <div class="stat"><div class="num">${pct}%</div><div class="lbl">覆盖率</div></div>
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
    print(f"\n=== Camera Setup UI ===", flush=True)
    print(f"http://orbit:{port}", flush=True)
    print(f"=======================\n", flush=True)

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

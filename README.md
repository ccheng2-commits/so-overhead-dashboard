# so-overhead-dashboard — Bird's-Eye Classroom Tracker

Real-time bird's-eye person tracking for an SVA MFA Interaction Design classroom. Three OAK-D-POE ceiling cameras feed YOLO-nano detections into a multi-camera rigid-transform calibration, then a shared overhead view streams to any browser on the network.

**What's Included:**
- 🎯 3-camera blue-marker calibration (`auto_calibrate.py`) producing an SVD-based 3D rigid transform per camera
- 🗺️ Ground-plane RGB+depth fusion (`groundplane_fusion.py`) for a single unified overhead canvas
- 🧭 ORB + homography feature-match fallback (`birdseye_fusion.py`) when depth is unreliable
- 📡 Live person tracker (`birdseye_live.py`) — YOLO6-nano → position projection → MJPEG web UI on port 8090
- 🛠️ Calibration dashboards (`camera_setup_ui.py` / `camera_setup_ui_en.py` / `camera_web_ui.py`) for marker placement and preview on port 8080

---

## 🧩 Relationship to `kandizzy/smart-objects-cameras`

**Classification: Adjacent.**

This project **shares the three ceiling-mounted OAK-D-POE cameras** (IPs `169.254.1.{10, 11, 222}`) that the class template also drives, but it does **not** consume the template's IPC contract:

| Template pattern | This repo |
|---|---|
| Detectors write `~/oak-projects/camera_status.json` + `latest_frame.jpg` | ❌ Not read. Each script opens its own `depthai.Device(ip)` and holds its own frame buffer. |
| `--discord` / `--log` CLI flags | ❌ No CLI flags; dashboards serve over HTTP instead. |
| Temporal smoothing via template's debouncer | ❌ Uses its own inline smoothing. |
| Config polling for dynamic reconfigure | ❌ Config is static (camera IPs + calibration JSON at startup). |

It can run with the template completely absent from the Pi. It only needs the three cameras powered and reachable on the link-local subnet.

The calibration output (`calibration.json`) is written to `~/oak-projects/calibration.json` — that path *name collides* with the template's IPC directory, but the file format is independent (multi-camera intrinsics + 3D marker correspondences, not a camera status message).

---

## 🧰 Hardware & dependencies

- Raspberry Pi 5 (16 GB), Debian 13 "trixie", Python 3.13
- 3 × Luxonis OAK-D-POE on the same link-local segment (`169.254.1.x`)
- Printed blue markers (12 mm square, 6 per camera) for calibration
- Python: `depthai >= 3.x`, `opencv-python`, `numpy`
- Browser on any host that can reach the Pi (HTTP port 8090, calibration UI 8080)

No GPU or cloud service is required. No Discord webhook is required (the `.env.example` is intentionally empty).

---

## 🚀 Setup & usage

```bash
# On the Pi
git clone https://github.com/ccheng2-commits/so-overhead-dashboard.git
cd so-overhead-dashboard
pip install depthai opencv-python numpy

# 1. Calibrate (place 6 blue markers per camera, run once)
python3 src/auto_calibrate.py
# Writes: ~/oak-projects/calibration.json, ~/calibration_result.jpg

# 2. Interactive marker-placement UI (optional, for tricky setups)
python3 src/camera_setup_ui_en.py
# Open http://<pi-host>:8080

# 3. Live overhead tracker
python3 src/birdseye_live.py
# Open http://<pi-host>:8090
```

`birdseye_fusion.py` and `groundplane_fusion.py` are standalone utilities for one-shot composited outputs (`~/birdseye_fusion.jpg`, `~/birdseye_ground.jpg`).

---

## 🧱 How it fits the template's patterns

It **doesn't**, and that's intentional. The template's JSON-status IPC is one process per camera writing to a shared directory; this repo stitches three cameras into a single geometric view that only makes sense when all three are read together. Treating it as a detector in the template's sense would defeat the purpose.

The README calls it out so future students (or the instructor) can see at a glance that the parallel implementation is deliberate, not a misunderstanding.

---

## ⚠️ Known limitations

- **Paths are hardcoded to `/home/gordon/`** for captured outputs (calibration results, fusion snapshots). On a different user account, edit the destination paths in the scripts before running.
- **Camera IPs are hardcoded to `169.254.1.{10, 11, 222}`**. If your classroom wires the cameras differently, edit `CAMERAS = [...]` at the top of each script.
- **Calibration assumes 6 blue square markers per camera** placed on the floor; dim lighting or other blue objects will confuse it. Retry with `camera_setup_ui_en.py` if `auto_calibrate.py` reports fewer than 6 markers detected.
- **No authentication on the web UI.** It binds `0.0.0.0` on ports 8080/8090. Keep it off the open internet — run it on the classroom LAN or behind Tailscale.
- **The live tracker's ground-plane projection assumes flat floor and fixed camera extrinsics.** Moving a camera after calibration = immediate drift.
- `calibration_result.jpg` and similar runtime artifacts are in `.gitignore`; you'll generate them yourself.

---

## 🔗 Links

- Class template: [kandizzy/smart-objects-cameras](https://github.com/kandizzy/smart-objects-cameras)
- Sibling extensions:
  - [so-smart-stage](https://github.com/ccheng2-commits/so-smart-stage) — classroom orchestrator (lecture subtitles + room-phase music + VA)
  - [so-vjepa-probe](https://github.com/ccheng2-commits/so-vjepa-probe) — 4-class V-JEPA classifier feeding so-smart-stage

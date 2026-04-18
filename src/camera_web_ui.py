#!/usr/bin/env python3
"""
Multi-Camera Web UI — streams 3 OAK PoE cameras via MJPEG.
"""

import depthai as dai
import cv2
import threading
import time
import json
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse

CAMERAS = [
    {"ip": "169.254.1.10",  "name": "Camera 1"},
    {"ip": "169.254.1.11",  "name": "Camera 2"},
    {"ip": "169.254.1.222", "name": "Camera 3"},
]

WIDTH, HEIGHT, FPS = 1280, 720, 15

frames = {}
statuses = {}
locks = {}

for cam in CAMERAS:
    ip = cam["ip"]
    frames[ip] = None
    statuses[ip] = "connecting"
    locks[ip] = threading.Lock()


def camera_worker(ip, name):
    while True:
        statuses[ip] = "connecting"
        print(f"[...] {name} ({ip}): connecting...", flush=True)
        try:
            dev_info = dai.DeviceInfo(ip)
            device = dai.Device(dev_info)
            print(f"[...] {name} ({ip}): device opened, building pipeline...", flush=True)

            pipeline = dai.Pipeline(device)
            cam_node = pipeline.create(dai.node.ColorCamera)
            cam_node.setPreviewSize(WIDTH, HEIGHT)
            cam_node.setInterleaved(False)
            cam_node.setFps(FPS)
            q = cam_node.preview.createOutputQueue(maxSize=2, blocking=False)
            pipeline.start()

            statuses[ip] = "online"
            print(f"[OK] {name} ({ip}) streaming", flush=True)

            while True:
                in_frame = q.tryGet()
                if in_frame is None:
                    time.sleep(0.01)
                    continue
                frame = in_frame.getCvFrame()
                cv2.putText(frame, name, (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                _, jpeg = cv2.imencode('.jpg', frame,
                                       [cv2.IMWRITE_JPEG_QUALITY, 70])
                with locks[ip]:
                    frames[ip] = jpeg.tobytes()

        except Exception as e:
            print(f"[ERR] {name} ({ip}): {e}", flush=True)
            statuses[ip] = "offline"
            try:
                device.close()
            except:
                pass
            time.sleep(5)


HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Camera Dashboard</title>
<style>
  *{margin:0;padding:0;box-sizing:border-box}
  body{background:#0f1117;color:#e0e0e0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;height:100vh;overflow:hidden}
  header{background:#161922;border-bottom:1px solid #2a2d3a;padding:12px 20px;display:flex;align-items:center;justify-content:space-between;height:52px}
  header h1{font-size:18px;font-weight:600;color:#fff}
  .sb{display:flex;gap:16px;font-size:13px}
  .dot{width:8px;height:8px;border-radius:50%;display:inline-block;margin-right:5px;background:#f59e0b}
  .dot.online{background:#22c55e;box-shadow:0 0 6px #22c55e88}
  .dot.offline{background:#ef4444}
  .dot.connecting{animation:p 1s infinite}
  @keyframes p{50%{opacity:.3}}
  .tb{display:flex;gap:6px}
  .tb button{background:#2a2d3a;color:#ccc;border:1px solid #3a3d4a;padding:5px 12px;border-radius:5px;cursor:pointer;font-size:12px}
  .tb button:hover{background:#3a3d4a}
  .tb button.a{background:#3b82f6;border-color:#3b82f6;color:#fff}
  .g{display:grid;gap:8px;padding:8px;height:calc(100vh - 52px)}
  .g3{grid-template-columns:1fr 1fr;grid-template-rows:1fr 1fr}
  .g3 .c:nth-child(3){grid-column:1/-1}
  .g1{grid-template-columns:1fr;grid-template-rows:1fr}
  .c{background:#161922;border:1px solid #2a2d3a;border-radius:8px;overflow:hidden;position:relative;display:flex;align-items:center;justify-content:center}
  .c img{width:100%;height:100%;object-fit:contain}
  .c .lb{position:absolute;top:6px;left:6px;background:rgba(0,0,0,.55);padding:3px 8px;border-radius:4px;font-size:11px;backdrop-filter:blur(4px)}
</style>
</head>
<body>
<header>
  <h1>Camera Dashboard</h1>
  <div class="tb">
    <button class="a" onclick="L(3,this)">All</button>
    <button onclick="L(1,this,'169.254.1.10')">Cam 1</button>
    <button onclick="L(1,this,'169.254.1.11')">Cam 2</button>
    <button onclick="L(1,this,'169.254.1.222')">Cam 3</button>
  </div>
  <div class="sb" id="sb"></div>
</header>
<div class="g g3" id="g">
  <div class="c" data-ip="169.254.1.10">
    <span class="lb">Camera 1</span>
    <img src="/stream/169.254.1.10">
  </div>
  <div class="c" data-ip="169.254.1.11">
    <span class="lb">Camera 2</span>
    <img src="/stream/169.254.1.11">
  </div>
  <div class="c" data-ip="169.254.1.222">
    <span class="lb">Camera 3</span>
    <img src="/stream/169.254.1.222">
  </div>
</div>
<script>
const C=[{ip:"169.254.1.10",n:"Cam 1"},{ip:"169.254.1.11",n:"Cam 2"},{ip:"169.254.1.222",n:"Cam 3"}];
document.getElementById("sb").innerHTML=C.map(c=>`<span><span class="dot connecting" id="d-${c.ip}"></span>${c.n}</span>`).join("");
function L(n,b,ip){
  document.querySelectorAll(".tb button").forEach(x=>x.classList.remove("a"));
  b.classList.add("a");
  const g=document.getElementById("g");
  if(n===3){g.className="g g3";document.querySelectorAll(".c").forEach(c=>c.style.display="flex")}
  else{g.className="g g1";document.querySelectorAll(".c").forEach(c=>{c.style.display=c.dataset.ip===ip?"flex":"none"})}
}
setInterval(async()=>{try{const r=await fetch("/api/status");const d=await r.json();for(const[ip,s]of Object.entries(d)){const dot=document.getElementById("d-"+ip);if(dot)dot.className="dot "+s}}catch(e){}},2000);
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
        elif path.startswith('/stream/'):
            ip = path[8:]
            if ip not in frames:
                self.send_error(404); return
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            try:
                while True:
                    with locks[ip]:
                        jpeg = frames[ip]
                    if jpeg:
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\n\r\n')
                        self.wfile.write(jpeg)
                        self.wfile.write(b'\r\n')
                        self.wfile.flush()
                    time.sleep(0.066)
            except (BrokenPipeError, ConnectionResetError):
                pass
        elif path == '/api/status':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(statuses).encode())
        else:
            self.send_error(404)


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

    # Start HTTP server FIRST so UI is immediately accessible
    server = ThreadedHTTPServer(('0.0.0.0', port), Handler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    print(f"\n=== Camera Dashboard ===", flush=True)
    print(f"http://orbit:{port}", flush=True)
    print(f"========================\n", flush=True)

    # Then start camera threads (these may take time to connect)
    for cam in CAMERAS:
        t = threading.Thread(target=camera_worker,
                             args=(cam["ip"], cam["name"]), daemon=True)
        t.start()
        time.sleep(1)  # stagger connections

    # Keep main thread alive
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutdown.", flush=True)
        server.server_close()

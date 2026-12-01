"""Live view of the webcams with the table tags marked, for placing them (12/1), as an MJPEG page (the venv's
OpenCV has no GUI): open http://127.0.0.1:8790/ . Ctrl-C stops it.

    PYTHONPATH=~/Documents/personal/pglpa $PY scripts/live_view.py [--devs 0,2] [--port 8790]
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pglpa import gt                                               # noqa: E402

TABLE_IDS = (0, 1, 2, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--devs", default="0,2")
    ap.add_argument("--port", type=int, default=8790)
    a = ap.parse_args()
    devs = [int(d) for d in a.devs.split(",")]
    caps = {d: gt.open_cam(d) for d in devs}
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11))
    latest = {"jpg": None}

    def grab():
        while True:
            tiles = []
            for d, cap in caps.items():
                ok, f = cap.read()
                if not ok:
                    f = np.zeros((gt.SIZE[1], gt.SIZE[0], 3), np.uint8)
                c, ids, _ = det.detectMarkers(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
                seen = sorted(int(i) for i in (ids.ravel() if ids is not None else []) if i in TABLE_IDS)
                cv2.aruco.drawDetectedMarkers(f, c, ids)
                ok4 = len(seen) == 4
                cv2.rectangle(f, (0, 0), (f.shape[1], 70), (0, 0, 0), -1)
                cv2.putText(f, f"cam {d}: tags {seen}  {'ALL 4 OK' if ok4 else 'need 0,1,2,3'}", (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 220, 0) if ok4 else (0, 0, 255), 3)
                tiles.append(f)
            img = np.vstack(tiles) if len(tiles) > 1 else tiles[0]
            latest["jpg"] = cv2.imencode(".jpg", cv2.resize(img, None, fx=0.6, fy=0.6), [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/":
                body = b"<html><body style='margin:0;background:#111'><img src='/stream' style='width:100%'></body></html>"
                self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers()
                self.wfile.write(body); return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f"); self.end_headers()
            try:
                while True:
                    j = latest["jpg"]
                    if j is not None:
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + j + b"\r\n")
                    time.sleep(0.07)
            except (BrokenPipeError, ConnectionResetError):
                pass

    threading.Thread(target=grab, daemon=True).start()
    print(f"live view on http://127.0.0.1:{a.port}/", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()

"""Small local Mirage observer for Cymagic's existing camera feed.

Run with .venv-mirage/bin/python mirage_vision.py --open. No camera or
audio device is opened here. The finder supplies its latest dish JPEG.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
DEFAULT_PORT = 8776
SAMPLE = ROOT / "runs/snapshots/2026-12-04_022720_30Hz_amp0.1345.png"


def configure_runtime():
    # Only this process uses the isolated runtime and cache.
    os.environ["CACTUS_TELEMETRY"] = "0"
    os.environ["DO_NOT_TRACK"] = "1"
    os.environ["XDG_CACHE_HOME"] = str(ROOT / ".mirage-cache")
    os.environ["HF_HOME"] = str(ROOT / ".mirage-cache/huggingface")
    os.environ["HF_HUB_OFFLINE"] = "1"  # installation pre-fetches the model
    os.environ["OMP_NUM_THREADS"] = "2"


class FinderFeed:
    def __init__(self, control_file):
        self.control_file = Path(control_file).expanduser()

    def read(self):
        try:
            settings = json.loads(self.control_file.read_text())
        except FileNotFoundError:
            raise RuntimeError("Waiting for Cymagic. Start the resonance finder with its camera.") from None
        port = int(settings["port"])
        if not 1 <= port <= 65535:
            raise ValueError("Invalid finder port")
        # The file supplies a port and token, never an arbitrary URL.
        request = Request(f"http://127.0.0.1:{port}/frame.jpg",
                          headers={"X-Cymagic-Token": settings["token"]})
        try:
            with urlopen(request, timeout=2) as response:
                data = response.read(4_000_001)
        except HTTPError as error:
            if error.code == 404:
                raise RuntimeError("Cymagic is connected; waiting for its first camera picture.") from None
            raise RuntimeError(f"Finder connection returned HTTP {error.code}.") from None
        except (URLError, TimeoutError, OSError):
            raise RuntimeError("Waiting for Cymagic. Start the resonance finder with its camera.") from None
        if len(data) > 4_000_000:
            raise ValueError("Finder picture is too large")
        return data


def prepare_image(data):
    from PIL import Image, ImageOps
    with Image.open(io.BytesIO(data)) as source:
        if source.width * source.height > 25_000_000:
            raise ValueError("Use an image smaller than 25 megapixels")
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((640, 640))
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=85)
    return image, base64.b64encode(output.getvalue()).decode("ascii")


class Observer:
    def __init__(self, feed, interval=3.0, model_factory=None):
        self.feed = feed
        self.interval = max(1.0, interval)
        self.model_factory = model_factory
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.wake = threading.Event()
        self.pending = None
        self.generation = 0
        self.last_hash = None
        self.state = {"app": "cymagic-mirage", "model": "Mirage", "model_ready": False,
                      "mode": "live", "status": "Loading Mirage…", "result": None,
                      "image": None, "source": None, "processing": False, "updated": None}
        self.thread = threading.Thread(target=self.run, daemon=True, name="cymagic-mirage")

    def start(self):
        self.thread.start()

    def snapshot(self):
        with self.lock:
            data = dict(self.state)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        data["peak_process_mb"] = round(peak / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)
        data["threads"] = 2
        data["interval"] = self.interval
        return data

    def set_mode(self, mode):
        if mode not in ("live", "paused"):
            raise ValueError("Mode must be live or paused")
        with self.lock:
            self.generation += 1
            self.pending = None
            self.last_hash = None
            self.state.update(mode=mode, processing=False, status=("Connecting to Cymagic…" if mode == "live" else "Paused"),
                              image=None, result=None, source=None, updated=None)
        self.wake.set()

    def submit(self, data, source):
        if not data or len(data) > 10_000_000:
            raise ValueError("Choose an image smaller than 10 MB")
        # Validate before accepting work. The worker holds only the newest image.
        prepare_image(data)
        with self.lock:
            self.generation += 1
            self.pending = (data, source, self.generation)
            self.state.update(mode="image", status="Analyzing image…", processing=True,
                              result=None, image=None, source=source, updated=None)
        self.wake.set()

    def _model(self):
        if self.model_factory:
            return self.model_factory()
        configure_runtime()
        import cactus
        cactus.set_threads(2)
        return cactus.Mirage(buffer_size=2 * 1024 * 1024)

    def run(self):
        try:
            model = self._model()
            with self.lock:
                self.state["model_ready"] = True
        except Exception as error:
            with self.lock:
                self.state.update(status=f"Mirage could not load: {error}", processing=False)
            return
        while not self.stop_event.is_set():
            started = time.monotonic()
            with self.lock:
                task, self.pending = self.pending, None
                mode, generation = self.state["mode"], self.generation
            try:
                if task:
                    data, source, generation = task
                elif mode == "live":
                    data, source = self.feed.read(), "Live Cymagic dish camera"
                    digest = hashlib.sha256(data).digest()
                    if digest == self.last_hash:
                        with self.lock:
                            if generation == self.generation:
                                self.state["status"] = "Waiting for a new camera picture…"
                        self._wait(self.interval)
                        continue
                    self.last_hash = digest
                else:
                    self._wait(1)
                    continue
                with self.lock:
                    if generation != self.generation:
                        continue
                    self.state.update(processing=True, status="Reading camera…" if mode == "live" else "Analyzing image…")
                image, encoded = prepare_image(data)
                infer_start = time.monotonic()
                result = model.describe(image, sections=["objects", "text"], fields=["bbox"],
                                        max_objects=12, max_text_lines=8)
                elapsed = time.monotonic() - infer_start
                with self.lock:
                    if generation == self.generation:
                        self.state.update(result=result, image=encoded, source=source, updated=time.time(),
                                          processing=False, status="Camera observations" if mode == "live" else "Saved image observations",
                                          inference_ms=round(elapsed * 1000), width=image.width, height=image.height)
            except Exception as error:
                with self.lock:
                    if generation == self.generation:
                        # Never present an old picture as a current camera observation.
                        self.state.update(status=str(error), processing=False)
                        if mode == "live":
                            self.state.update(result=None, image=None, source=None, updated=None)
                            self.last_hash = None
            self._wait(max(0.1, self.interval - (time.monotonic() - started)))

    def _wait(self, seconds):
        self.wake.wait(seconds)
        self.wake.clear()

    def close(self):
        self.stop_event.set()
        self.wake.set()
        self.thread.join(timeout=5)


def make_server(observer, port=DEFAULT_PORT):
    session = secrets.token_urlsafe(32)
    page = (ROOT / "mirage_panel.html").read_text().replace("__MIRAGE_SESSION__", session).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def allowed(self, api=False):
            expected = f"127.0.0.1:{self.server.server_port}"
            if self.headers.get("Host") != expected:
                self.reply(403, {"error": "Use the local panel address"})
                return False
            origin = self.headers.get("Origin")
            if origin and origin != f"http://{expected}":
                self.reply(403, {"error": "Cross-origin access refused"})
                return False
            if self.headers.get("Sec-Fetch-Site") == "cross-site":
                self.reply(403, {"error": "Cross-site access refused"})
                return False
            if api and not secrets.compare_digest(self.headers.get("X-Mirage-Session", ""), session):
                self.reply(401, {"error": "Open the Mirage panel first"})
                return False
            return True

        def reply(self, code, data, content_type="application/json"):
            body = json.dumps(data).encode() if content_type == "application/json" else data
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlsplit(self.path).path
            if not self.allowed(api=path.startswith("/api/")):
                return
            if path == "/":
                self.reply(200, page, "text/html; charset=utf-8")
            elif path == "/health":
                self.reply(200, {"app": "cymagic-mirage", "ready": observer.snapshot()["model_ready"]})
            elif path == "/api/state":
                self.reply(200, observer.snapshot())
            else:
                self.reply(404, {"error": "Not found"})

        def do_POST(self):
            if not self.allowed(api=True):
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 10_000_000:
                    raise ValueError("Image or request is too large or empty")
                body = self.rfile.read(length)
                path = urlsplit(self.path).path
                if path == "/api/mode":
                    observer.set_mode(json.loads(body)["mode"])
                elif path == "/api/image":
                    observer.submit(body, "Selected image · live camera paused")
                elif path == "/api/sample":
                    observer.submit(SAMPLE.read_bytes(), "Saved Cymagic dish · 30 Hz · December 4")
                else:
                    self.reply(404, {"error": "Not found"})
                    return
                self.reply(202, {"ok": True})
            except (ValueError, KeyError, OSError) as error:
                self.reply(400, {"error": str(error)})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--control-file", default=str(Path.home() / ".cymagic/control.json"))
    parser.add_argument("--interval", type=float, default=3.0)
    parser.add_argument("--open", action="store_true", help="Open the local browser panel")
    args = parser.parse_args()
    observer = Observer(FinderFeed(args.control_file), args.interval)
    server = make_server(observer, args.port)
    observer.start()
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"Cymagic Mirage: {url}", flush=True)
    if args.open:
        import webbrowser
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        observer.close()
        server.server_close()


if __name__ == "__main__":
    main()

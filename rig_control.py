"""A remote control for the running finder, for programs on this Mac only.

The finder listens on 127.0.0.1 (never the network). Every request must carry
the token written, readable only by this user, to ~/.cymagic/control.json
when the finder starts; a request that comes from a web browser (it carries
an Origin header) is refused, so no web page can drive the speaker.

    GET  /state      what the finder is doing and reading right now (JSON)
    GET  /frame.jpg  the latest camera picture (a few a second; dish_live.py shows it)
    POST /command    {"cmd": "find", "hz": 45}   go to a frequency and find resonance
                     {"cmd": "fractal", "hz": 93, "wave": "..."}  find with a harmonic carrier
                     {"cmd": "stop"}             stop the search, tone off
                     {"cmd": "snapshot"}         save the camera frame (runs/snapshots/)
                     {"cmd": "quit"}             close the finder
                     {"cmd": "sweep", "hz": 30, "start": 0.1}
                                                 the threshold sweep at a frequency (up until
                                                 it moves, down until silent; tone off at the end)
                     {"cmd": "sweep_off"}        end a sweep

Commands are queued and carried out by the finder's own loop, between frames,
exactly as its buttons would: nothing here touches the drive directly, and
the amplitude ceiling set at start cannot be changed from here.

rig.py is the client: it launches the finder, runs experiment plans and
writes what happened.
"""
import base64
import http.server
import math
import struct
import json
import os
import queue
import secrets
import threading
import time

CONTROL_DIR = os.path.expanduser("~/.cymagic")
CONTROL_FILE = os.path.join(CONTROL_DIR, "control.json")
COMMANDS = ("find", "fractal", "stop", "snapshot", "quit", "sweep", "sweep_off")


def decode_wave(encoded):
    """64 little-endian float32 cosine/sine pairs. DC and gain are local."""
    if not isinstance(encoded, str) or len(encoded) != 684:
        raise ValueError("Expected 64 harmonics")
    data = base64.b64decode(encoded, validate=True)
    if len(data) != 512:
        raise ValueError("Invalid harmonic data")
    bins = [complex(cosine, -sine) for cosine, sine in struct.iter_unpack("<ff", data)]
    peak = max(map(abs, bins))
    if not all(math.isfinite(abs(z)) for z in bins) or not peak or abs(bins[0]) < .59 * peak:
        raise ValueError("Invalid harmonic balance")
    return [0j] + [z / peak for z in bins]


class ControlServer:
    def __init__(self, port=8775, control_file=CONTROL_FILE):
        self.port = int(port)
        self.control_file = control_file
        self.token = secrets.token_hex(16)
        self.commands = queue.Queue()
        self._state = {"starting": True}
        self._frame = None
        self._lock = threading.Lock()
        self._n = 0
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _deny(self, code, why):
                body = json.dumps({"ok": False, "error": why}).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _allowed(self):
                if self.headers.get("Origin") is not None:
                    self._deny(403, "requests from a web page are refused")
                    return False
                if not secrets.compare_digest(self.headers.get("X-Cymagic-Token", ""), server.token):
                    self._deny(401, "missing or wrong token (see ~/.cymagic/control.json)")
                    return False
                return True

            def _reply(self, obj):
                body = json.dumps(obj, default=float).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if not self._allowed():
                    return
                if self.path.rstrip("/") == "/state":
                    with server._lock:
                        self._reply(dict(server._state))
                elif self.path.rstrip("/") == "/frame.jpg":
                    with server._lock:
                        jpg = server._frame
                    if jpg is None:
                        self._deny(404, "no camera picture yet")
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.end_headers()
                    self.wfile.write(jpg)
                else:
                    self._deny(404, "GET /state or /frame.jpg")

            def do_POST(self):
                if not self._allowed():
                    return
                if self.path.rstrip("/") != "/command":
                    self._deny(404, "POST /command")
                    return
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                    cmd = json.loads(self.rfile.read(min(n, 4096)) or b"{}")
                except Exception:
                    self._deny(400, "body must be JSON")
                    return
                raw = cmd
                name = cmd.get("cmd")
                if name not in COMMANDS:
                    self._deny(400, f"cmd must be one of {', '.join(COMMANDS)}")
                    return
                if name in ("find", "fractal", "sweep"):
                    try:
                        hz = float(cmd.get("hz"))
                    except (TypeError, ValueError):
                        self._deny(400, f"{name} needs hz")
                        return
                    if not 1.0 <= hz <= 2000.0:
                        self._deny(400, "hz must be 1..2000")
                        return
                    cmd = {"cmd": name, "hz": hz}
                    if name == "fractal":
                        try:
                            decode_wave(raw.get("wave"))
                        except ValueError as error:
                            self._deny(400, str(error))
                            return
                        cmd["wave"] = raw["wave"]
                    if name == "sweep" and raw.get("start") is not None:
                        try:
                            st = float(raw.get("start"))
                        except (TypeError, ValueError):
                            self._deny(400, "start must be a number")
                            return
                        if not 0.0 < st < 1.0:
                            self._deny(400, "start must be between 0 and 1")
                            return
                        cmd["start"] = st
                        if raw.get("low") is not None:
                            try:
                                low = float(raw["low"])
                            except (TypeError, ValueError):
                                low = -1.0
                            if not 0.0 < low < st:
                                self._deny(400, "low must be between 0 and start")
                                return
                            cmd["low"] = low
                else:
                    cmd = {"cmd": name}
                server._n += 1
                cmd["id"] = server._n
                cmd["at"] = time.time()
                server.commands.put(cmd)
                self._reply({"ok": True, "id": cmd["id"], "queued": cmd})

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True, name="cymagic-control").start()
        os.makedirs(os.path.dirname(self.control_file), exist_ok=True)
        fd = os.open(self.control_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            json.dump({"port": self.port, "token": self.token, "pid": os.getpid(),
                       "started": time.time()}, fh)
        os.chmod(self.control_file, 0o600)

    def publish(self, state):
        with self._lock:
            self._state = state

    def publish_frame(self, jpg):
        """The latest camera picture, already JPEG-encoded."""
        with self._lock:
            self._frame = jpg

    def pending(self):
        """Commands waiting, oldest first (the finder's loop takes them)."""
        out = []
        while True:
            try:
                out.append(self.commands.get_nowait())
            except queue.Empty:
                return out

    def close(self):
        try:
            self.httpd.shutdown()
        except Exception:
            pass
        try:
            with open(self.control_file) as fh:
                if json.load(fh).get("pid") == os.getpid():
                    os.remove(self.control_file)
        except Exception:
            pass

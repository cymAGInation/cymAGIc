"""The finder's Knots panel, smooth.

The panel used to weave the pattern from scratch every 3 seconds, so all of it jumped. Now it shows the braid of
the website (braid.py): the same strands over time, carried along with the water, only between the holes that the
persistence barcode calls real, one crossing for each thread. When the pattern changes, new strands weave in from
the ones that are there and lost ones come undone; the rest stays.

Where the strands run, their thickness and their colour (the moment of the water's cycle each spot lights up, from
phase_view.py) are the water's. Over and under is the weaving rule, not a reading.

It runs as a program of its own (this file, started by Panel and spoken to through a pipe), because a look takes
about a tenth of a second and the finder must not wait for it. It ends when the panel is hidden, or the finder does.

THE WINDOW (2026-12-29: "its smoother on the website for some reason"): the finder's own window is drawn once a
round, about 6 times a second, however good the knot is. So this program also opens a window of its own, with the
website's own drawing in it (braid_view.js, knot_window.html, in a bare Mac window, knot_window.swift; it reads the
strands from this program at an address on this Mac only). There each strand has its own colour, as on the website.
It opens when Knots is ticked and goes when it is unticked; closed by hand, it stays closed till Knots is ticked
again. It remembers its place and size. Without Apple's compiler there is no window, and the panel works as before.

Saving phase_view.py makes a running finder take over this file too.
"""
import hashlib
import http.server
import math
import os
import struct
import subprocess
import sys
import threading
import time

import numpy as np

QUESTION = struct.Struct("<diiiddB")  # time, side of the picture (0: none), side of the colours (0: none), size of the answer, Hz, drive, and:
OFF, SHOW, HIDE = 1, 2, 4            # the drive is off; open the window; put it away
ANSWER = struct.Struct("<iii")       # crossings, strands, size of the picture (0: none yet)
ASK_S = .07                          # with no new picture, the finder's side asks this often
AWAY_S = 2.0                         # not looked at for this long: Knots is unticked, the window goes
HIDDEN_S = 8.0                       # and for this long: the program is ended
FADE_S = 1.2                         # the drive off: the knot fades away in this time
HERE = os.path.dirname(os.path.abspath(__file__))


class Panel:
    """The finder's side. feed() and picture() never wait."""

    def __init__(self, log=print, window=True):
        self.log, self.window, self.lock, self.news = log, window, threading.Lock(), threading.Event()
        self.new = self.colours = self.shown = None      # (picture, time); each spot's place in the cycle; (RGB, crossings, strands)
        self.size, self.tone = 0, (0.0, 0.0)             # of the picture; Hz and drive
        self.asked = 0.0
        self.faded = None            # since when the drive is off
        self.thread, self.failed = None, 0

    def feed(self, gray, t, colours=None, hz=0.0, drive=1.0):
        with self.lock:
            self.new, self.tone = (np.ascontiguousarray(gray, np.uint8), float(t)), (float(hz), float(drive))
            if colours is not None:
                self.colours = np.ascontiguousarray(colours, np.complex64)
            self.faded = None
        self.news.set()

    def rest(self):
        """The drive is off."""
        with self.lock:
            self.new = None
            self.faded = self.faded or time.monotonic()
        self.news.set()

    def picture(self, size):
        """(RGB size x size, crossings, strands), or None while there is none."""
        self.asked, self.size = time.monotonic(), int(size)
        if (self.thread is None or not self.thread.is_alive()) and self.new is not None and self.failed < 3:
            self.thread = threading.Thread(target=self._work, daemon=True, name="knot-panel")
            self.thread.start()
        if self.faded is not None and time.monotonic() - self.faded > FADE_S:
            self.shown = None
        return self.shown

    def _work(self):
        child = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__)] + ([] if self.window else ["--no-window"]),
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        began, away = time.monotonic(), True
        try:
            while time.monotonic() - self.asked < HIDDEN_S:
                self.news.clear()
                with self.lock:
                    new, self.new = self.new, None
                    colours, self.colours = self.colours, None
                    off = self.faded is not None
                    say = OFF if off else 0
                was, away = away, time.monotonic() - self.asked > AWAY_S
                say |= HIDE if away else SHOW if was else 0
                gray, t = new if new is not None else (np.zeros((0, 0), np.uint8), 0.0)
                n = 0 if colours is None else len(colours)
                child.stdin.write(QUESTION.pack(t, len(gray), n, self.size, *self.tone, say) + gray.tobytes() + (colours.tobytes() if n else b""))
                child.stdin.flush()
                crossed, strands, size = ANSWER.unpack(_read(child.stdout, ANSWER.size))
                if size:
                    rgb = np.frombuffer(_read(child.stdout, 3 * size * size), np.uint8).reshape(size, size, 3)
                    if self.faded is None or time.monotonic() - self.faded < FADE_S:
                        self.shown = (rgb, crossed, strands)
                self.news.wait(ASK_S)
        except (OSError, EOFError, struct.error) as e:
            self.failed = 1 if time.monotonic() - began > 60 else self.failed + 1
            self.log(f"  [KNOTS] the knot's program stopped ({type(e).__name__}); " + ("trying again" if self.failed < 3 else "left off"))
        finally:
            child.kill()
            child.wait()


def _read(pipe, n):
    got = bytearray()
    while len(got) < n:
        part = pipe.read(n - len(got))
        if not part:
            raise EOFError
        got += part
    return bytes(got)


# ── the program itself ───────────────────────────────────────────────────────
PACE = 90.0        # px a second (of the braid's 480): how fast a new strand weaves in, or a lost one comes undone
LONGEST = 2.5      # s: however long it is
TIP = .15          # s: the end of a strand that is coming thickens in this time
EASE = .30         # s: strands go to where the water has them in about this time
DYE = .8           # s: and take on its colour
LEVELS = 5         # heights the crossings are drawn at, lowest first


class Bands:
    """The braid as it is seen: every point is known by its half strand and step, so it goes on from where it was."""

    def __init__(self, braid):
        self.of, self.braid = braid, None
        self.side = braid.SIDE
        shape = (4 * braid.NAMES, braid.HALF + 1)
        self.at = np.full(shape + (4,), np.nan)              # each point as it is seen: y, x, half width, height
        self.z = np.zeros(shape, complex)                    # and its colour
        self.comes = np.zeros(shape)                         # when it is there
        self.rows, self.gone = [], []                        # the strands: (half strands, steps, aim); the lost pieces: (points, colours, when each goes)
        self.now = None
        self.colours = None
        self.under = self.beneath = None                     # the dish, dimly, as it is seen and as it is
        self.tint = None
        self.crossed = 0
        self.lock = threading.Lock()                         # one thread looks at the water, another draws

    def follow(self, b, mended, now):
        """The braid b has had a look at the water: the strands set off to where they are in it."""
        rows = [self.of.points(way)[:2] + (rope,) for rope, way in zip(*b.strands(ways=True))]
        if b.long is not None:
            lo, hi = np.percentile(b.long[b.inside], [1, 99.7])
            dim = np.clip((b.long - lo) / max(hi - lo, 20.), 0, 1) * 255 * .35
            self.beneath = (np.stack([dim * .62, dim * .72, dim], -1) * b.inside[..., None]).astype(np.float32)
        with self.lock:
            self.ease(now)
            self.tint, self.crossed = b.tint, int(b.crossed.sum()) if b.X is not None else 0
            self.aim(mended, rows, now)

    def aim(self, mended, rows, t):
        if mended:
            kept = np.zeros(self.at.shape[:2], bool)
            for half, step, _ in rows:
                kept[half, step] = True
            for half, step, _ in self.rows:                  # what is no longer there comes undone, from its far end
                lost = ~kept[half, step] & (self.comes[half, step] < t)
                for run in _round_runs(lost):
                    p = self.at[half[run], step[run]].copy()
                    far = np.r_[0, np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]
                    far = np.minimum(far, far[-1] - far) if not lost.all() else far
                    pace = max(PACE, far.max() / LONGEST)
                    self.gone.append((p, self.z[half[run], step[run]].copy(), t + (far.max() - far) / pace))
            was = np.zeros(kept.shape, bool)
            for half, step, _ in self.rows:
                was[half, step] = True
            for half, step, rope in rows:                    # what is new weaves in from what is there
                new = ~was[half, step]
                if new.any():
                    d = np.hypot(*np.diff(np.r_[rope[:, :2], rope[:1, :2]], axis=0).T)
                    far = _from_old(new, d)
                    self.comes[half, step] = np.where(new, t + far / max(PACE, far.max() / LONGEST), self.comes[half, step])
                    self.at[half[new], step[new]] = rope[new]
                    self.z[half[new], step[new]] = self._dye(rope[new], half[new], step[new])
        self.rows = rows

    def _dye(self, rope, half, step):
        """The moment of the water's cycle a spot lights up, as a colour; pale where it hardly changes."""
        if self.colours is None:
            return np.full(len(rope), .55 + 0j) * np.exp(2j * np.pi * np.nan_to_num(self.tint[half, step, 0]))
        c = self.colours
        p = np.clip(rope[:, :2] * len(c) / self.side, 0, len(c) - 1).astype(np.float32)
        z = [self.of._at(part.copy(), p[None])[0] for part in (c.real, c.imag)]
        return z[0] + 1j * z[1]

    def ease(self, t):
        """Everything moves on to time t."""
        dt = 0.0 if self.now is None else max(0., min(t - self.now, 1.))
        self.now = t
        go, dye = 1 - math.exp(-dt / EASE), 1 - math.exp(-dt / DYE)
        for half, step, rope in self.rows:
            p = self.at[half, step]
            self.at[half, step] = p + go * (rope - p)
            z = self.z[half, step]
            self.z[half, step] = z + dye * (self._dye(rope, half, step) - z)
        self.gone = [g for g in self.gone if g[2].max() > t]
        if self.beneath is not None:
            self.under = self.beneath.copy() if self.under is None else self.under + go * (self.beneath - self.under)

    def draw(self, size):
        """RGB, size x size: flat bands with a dark edge, the lower ones first."""
        n = size * max(2, min(4, 1100 // size))              # drawn larger, for smooth edges
        k = n / self.side
        with self.lock:
            now, under, gone = self.now, self.under, list(self.gone)
            seen = [(self.at[half, step], self.z[half, step], np.clip((now - self.comes[half, step]) / TIP, 0, 1)) for half, step, _ in self.rows]
        rows = []
        for p, z, there in seen:
            for _ in range(3):                               # the bands run in round curves
                p[:, :2] = (np.roll(p[:, :2], 1, 0) + 2 * p[:, :2] + np.roll(p[:, :2], -1, 0)) / 4
            rows.append((np.concatenate([p, p[:1]]), np.r_[z, z[:1]], np.r_[there, there[:1]]))
        for p, z, goes in gone:
            rows.append((p, z, np.clip((goes - now) / TIP, 0, 1)))
        im = np.zeros((n, n, 3), np.uint8) if under is None else cv2.resize(under.astype(np.uint8), (n, n), interpolation=cv2.INTER_LINEAR)
        parts = []
        for p, z, there in rows:
            i = np.unique(np.r_[np.arange(0, len(p) - 1, 2), len(p) - 1])
            a, b = i[:-1], i[1:]
            seen = np.minimum(there[a], there[b])
            wide = (p[a, 2] + p[b, 2]) / 2 * k * seen
            level = np.clip(np.rint(((p[a, 3] + p[b, 3]) / 2 + 1) / 2 * (LEVELS - 1)), 0, LEVELS - 1)
            mean = (z[a] + z[b]) / 2
            parts.append(np.c_[p[a, 1], p[a, 0], p[b, 1], p[b, 0], wide, level, np.abs(mean), np.angle(mean) / 2 / np.pi % 1, seen,
                               np.maximum(np.r_[level[1:], level[-1:]], np.r_[level[:1], level[:-1]])])
        if not parts:
            return cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
        S = np.concatenate(parts)
        S = S[S[:, 8] > .15]
        line = np.rint(S[:, :4] * k * 16).astype(np.int32).reshape(-1, 2, 2)
        thick = np.maximum(1, np.rint(2 * S[:, 4])).astype(int)
        shade = np.rint(S[:, 7] * 47).astype(int) % 48 * 8 + np.clip(np.rint(S[:, 6] / .55 * 7), 0, 7).astype(int)
        for level in range(LEVELS):
            at = S[:, 5] == level
            for w in np.unique(thick[at & (S[:, 8] > .5)]):  # (a tip that is still thin has no edge yet)
                cv2.polylines(im, list(line[at & (thick == w) & (S[:, 8] > .5)]), False, (4, 4, 8), int(w + max(2, round(1.7 * k))), cv2.LINE_8, 4)
            on = at | ((S[:, 9] == level) & (S[:, 5] < level))       # and the step below, so its own edge doesn't cut a strand
            key = shade * 1000 + thick * 10 + S[:, 5].astype(int)
            order = np.flatnonzero(on)[np.argsort(key[on], kind="stable")]
            cut = np.flatnonzero(np.diff(key[order])) + 1
            for some in np.split(order, cut):
                if len(some):
                    j = some[0]
                    h, s, v = shade[j] // 8 / 48, .55 * (shade[j] % 8) / 7, .66 + .34 * S[j, 5] / (LEVELS - 1)
                    rgb = np.clip((np.array([abs(h * 6 - 3) - 1, 2 - abs(h * 6 - 2), 2 - abs(h * 6 - 4)])), 0, 1)
                    colour = 255 * v * (1 - s + s * rgb)
                    cv2.polylines(im, list(line[some]), False, tuple(float(x) for x in colour), int(thick[j]), cv2.LINE_8, 4)
        return cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)


def _round_runs(on):
    """The stretches of a closed strand where `on` holds, each as its points in order."""
    if on.all():
        return [np.arange(len(on))]
    if not on.any():
        return []
    start = int(np.flatnonzero(~on)[0])
    i = (np.arange(len(on)) + start) % len(on)
    edge = np.flatnonzero(np.diff(np.r_[0, on[i].astype(int), 0]))
    return [i[a:b] for a, b in zip(edge[::2], edge[1::2])]


def _from_old(new, d):
    """How far along a closed strand each new point is from the nearest one that was there (from its start, if none was)."""
    if new.all():
        return np.r_[0, np.cumsum(d)[:-1]]
    n = len(new)
    out = np.zeros(n)
    for run in _round_runs(new):
        ahead = np.cumsum(d[(run - 1) % n])
        out[run] = np.minimum(ahead, ahead[-1] + d[run[-1]] - ahead)
    return out


DRAW_S = .1            # the finder's little picture is drawn this often


class Fed:
    """The dish as the finder hands it over (the place of live_weaver.Source)."""
    timed = False        # the clock doesn't say when the camera took them

    def __init__(self):
        self.new, self.n, self.pic, self.tone = threading.Condition(), 0, None, (0.0, 0.0)

    def put(self, pic):
        with self.new:
            self.n, self.pic = self.n + 1, pic
            self.new.notify_all()

    def glance(self, after):
        with self.new:
            self.new.wait_for(lambda: self.n != after, .5)
            return self.n, self.pic

    def playing(self):
        return self.tone + (False,) if self.pic is not None else (0.0, 0.0, False)

    def last(self):
        return None


class Window:
    """A bare Mac window with the knot's page in it: knot_window.swift, compiled once and kept."""

    def __init__(self, address):
        self.address, self.app, self.wanted = address, None, False
        self.change = threading.Event()
        threading.Thread(target=self._work, daemon=True).start()

    def show(self, on):
        self.wanted = on
        self.change.set()

    def _work(self):
        while True:
            self.change.wait()
            self.change.clear()
            try:
                if self.wanted and (self.app is None or self.app.poll() is not None):
                    self.app = subprocess.Popen([_window_program(), self.address], stdin=subprocess.PIPE)       # it goes when this pipe closes
                elif not self.wanted and self.app is not None:
                    self.app.kill()
                    self.app.wait()
                    self.app = None
            except (OSError, subprocess.SubprocessError) as e:
                print(f"  [KNOTS] no window of its own ({type(e).__name__}: {e}); the knot is in the finder's panel")
                return


def _window_program():
    source = os.path.join(HERE, "knot_window.swift")
    with open(source, "rb") as fh:
        program = os.path.expanduser("~/.cymagic/knot_window_" + hashlib.sha1(fh.read()).hexdigest()[:10])
    if not os.path.exists(program):
        os.makedirs(os.path.dirname(program), exist_ok=True)
        made = f"{program}.{os.getpid()}"
        subprocess.run(["swiftc", "-O", "-o", made, source], check=True, timeout=180, stdout=sys.stderr)
        os.replace(made, program)
    return program


def _serve(braider):
    """The window's page and the strands, for this Mac only."""
    pages = {"/": ("knot_window.html", "text/html; charset=utf-8"), "/braid_view.js": ("braid_view.js", "text/javascript; charset=utf-8")}

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def do_GET(self):
            path, _, after = self.path.partition("?after=")
            code, kind, n = 200, "application/octet-stream", 0
            if path in pages:
                with open(os.path.join(HERE, pages[path][0]), "rb") as fh:
                    body, kind = fh.read(), pages[path][1]
            elif path == "/braid":
                n, body = braider.after(int(after) if after.isdigit() else 0)
                code, body = (503, b"") if body is None else (200, body)
            else:
                code, body = 404, b""
            try:
                self.send_response(code)
                for name, value in (("Content-Type", kind), ("Content-Length", len(body)), ("Cache-Control", "no-store"), ("X-Weave", n)):
                    self.send_header(name, str(value))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}/"


def program(window):
    import braid
    import live_weaver
    ask, tell = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr          # nothing but answers goes down the pipe
    cv2.setNumThreads(2)
    dish, bands = Fed(), Bands(braid)

    class Braider(live_weaver.Braider):
        followed = None

        def step(self, after):
            after = super().step(after)
            mended, self.followed = self.braid.weaves != self.followed, self.braid.weaves
            bands.follow(self.braid, mended, time.monotonic())
            return after

    braider, stop = Braider(dish), threading.Event()
    shown = {"size": 236, "off": False, "picture": None}
    window = Window(_serve(braider)) if window else None

    def draw():
        light, last = 0.0, time.monotonic()
        while True:
            began = time.monotonic()
            was, off = light, shown["off"]
            light = max(0., was - (began - last) / FADE_S) if off else min(1., was + (began - last) / FADE_S)
            last = began
            if bands.now is not None and (light or was):
                with bands.lock:
                    bands.ease(max(began, bands.now))
                picture = bands.draw(shown["size"])
                shown["picture"] = picture if light == 1 else (picture * light).astype(np.uint8)
            time.sleep(max(.005, DRAW_S - (time.monotonic() - began)))

    for work in (draw, lambda: braider.work(stop), lambda: braider.rocking(stop)):
        threading.Thread(target=work, daemon=True).start()
    while True:
        t, side, n, shown["size"], hz, drive, say = QUESTION.unpack(_read(ask, QUESTION.size))
        gray = np.frombuffer(_read(ask, side * side), np.uint8).reshape(side, side)
        if n:
            c = np.frombuffer(_read(ask, 8 * n * n), np.complex64).reshape(n, n)
            c = cv2.GaussianBlur(np.stack([c.real, c.imag], -1), (0, 0), 2.0 * n / 240)
            c = c[..., 0] + 1j * c[..., 1]
            bands.colours = (.55 * c / np.maximum(np.abs(c), float(np.percentile(np.abs(c), 80)) or 1.0)).astype(np.complex64)
        shown["off"] = bool(say & OFF)
        dish.tone = (hz, 0.0 if say & OFF else max(drive, 2 * live_weaver.QUIET))
        braider.wanted = time.monotonic()
        if side:
            dish.put(gray)
        if window is not None and say & (SHOW | HIDE):
            window.show(bool(say & SHOW))
        picture = shown["picture"]
        if picture is None:
            tell.write(ANSWER.pack(0, 0, 0))
        else:
            tell.write(ANSWER.pack(bands.crossed, len(bands.rows), len(picture)) + picture.tobytes())
        tell.flush()


if __name__ == "__main__":
    import cv2
    try:
        program("--no-window" not in sys.argv)
    except (EOFError, OSError, KeyboardInterrupt):       # the finder has gone
        os._exit(0)

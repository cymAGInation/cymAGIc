"""The live weaver: the dish's pattern woven into knots while it plays, two ways.

    Braid   one simple braid that stays itself: the same ropes, carried along by the water, and
            mended thread by thread where the pattern has changed (braid.py). Several looks a second.
    Lace    every thread of the picture, woven from nothing every second or two (knotwork.py).

    python3 live_weaver.py            opens http://127.0.0.1:8781 in the browser
                                      (if it is already running, it just opens the page)

It watches the dish through Dish Live (dish_live.py must be running). The page draws the
ropes itself (braid_view.js, which the website can use too), so they stay smooth in
between: light runs along every closed loop, a new pattern is laid down strand by strand, a
mended braid grows its new ropes and lets the old ones dwindle, and each new lace melts into
the one before.

The page can also play the dish: a frequency and Play is the finder's own Find, Stop is
its Stop. With the tone off it shows the last pattern, resting (at first the newest photo
of the gallery).

It is a program of its own on purpose: the finder and the camera lose no speed to it,
and it only works while somebody is looking (IDLE_S after the last look it rests).

In the lace, colour is the moment of the cycle each spot lights up, as in the finder's Knots view
(phase_view.py), once it has seen enough pictures of one tone. The over and under is
the weaving rule, not a reading of the water (see knotwork.py); in the braid the water decides it wherever its up and
down can be read (updown.py).

    GET /             the page
    GET /weave?after=N   the weave after number N, as soon as there is one:
                      4 bytes, how long the JSON is; the JSON; then per point x, y
                      (uint16), and half width, height, hue, colour (uint8 each)
    GET /water.jpg    the picture that weave was made from
    GET /braid?after=N   the braid after change N, the same way: x, y (uint16), half width and
                      height (uint8) per point. While `weave` stays the same, point k is always
                      the same place on the same rope; it changes with every mend. `at` and `now` are the camera's and the
                      sender's clock (ms), so a page can show it in step with a delayed video.
                      `frame` is the water's share of Dish Live's picture (its video has the same crop).
                      `sway` is how the threads move and light up while the wave rocks once (sway.py):
                      "new" and 13 more int8 per point follow (sway.py's read(): the way in 1/8 px,
                      the light in 1/100), "some" if just the points of the edges in `fresh` follow, "same" if
                      the visitor has it already, null if there is none.
                      `names`: "new" if last of all follow, for every 11 points, the two half strands they run
                      along (uint16, see knotwork.weave; + 32768 where the strands run side by side; it is how a point is known again after a mend; its
                      edge is the number / 4), and every point's colour (uint8)
    POST /play {"hz"}    and POST /stop. Only from this page: they need its X-Weaver header,
                      which a page of another site can't send here

It listens on 127.0.0.1 only.
"""
import argparse
import errno
import http.server
import json
import os
import sys
import threading
import time
import urllib.parse
import urllib.request
import webbrowser

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import braid
import knotwork
import light_equation
import phase_view
import rig
import sway
import updown

HERE = os.path.dirname(os.path.abspath(__file__))
PAGES = {"/": ("live_weaver.html", "text/html; charset=utf-8"), "/braid_view.js": ("braid_view.js", "text/javascript; charset=utf-8")}
SIDE = 1300          # px the threads are traced at
STEP = 2.6           # px between the points sent
PLACES = 48          # a point is sent to 1/48 px
RIM = 1.17           # Dish Live's photo is this much wider than the water (measured on 896 px photos: 383 of 448)
CROP = 1.08          # Dish Live's small picture and its video are this much wider than the water
LOOKS = 6.0          # pictures a second it asks the camera for
GLANCES = 8.0        # the braid's
SWAY_S = 2.5, 6.0    # how often the rock of the wave is read again: at first, and once it is known well
STIR = .5            # px (of 480) a tenth of the ropes must have moved before the page hears of it
EQUATION_S = 1.0     # how often the pattern's equation is worked out again
IDLE_S = 12.0        # this long after the last visitor it rests
PATTERN = 600        # crossings: a pattern is up; fewer is the wall's rings and the lamp
ENOUGH = 20          # pictures of one tone before the cycle's colours are read
STARTING = "starting"
QUIET = .01          # drive: below this nothing is playing
LOW, HIGH = 20., 120.                 # Hz this dish answers to, as on the website
PHOTOS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "photos")


class Source:
    """The dish through Dish Live: (gray square of the water, Hz, drive, locked)."""
    timed = True         # glance() waits for the next picture, so the clock says when it was taken (to a few hundredths of a second)

    def __init__(self, url="http://127.0.0.1:8780"):
        self.url = url

    def look(self):
        with urllib.request.urlopen(self.url + "/state", timeout=3) as r:
            f = json.load(r).get("finder") or {}
        with urllib.request.urlopen(self.url + "/photo.png", timeout=4) as r:
            img = cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise OSError("no picture")
        return water_of(img), float(f.get("freq") or 0), float(f.get("amp") or 0), bool(f.get("locked"))

    def playing(self):
        """(Hz, drive, locked) now."""
        with urllib.request.urlopen(self.url + "/state", timeout=3) as r:
            f = json.load(r).get("finder") or {}
        return float(f.get("freq") or 0), float(f.get("amp") or 0), bool(f.get("locked"))

    def glance(self, after):
        """The next small live picture after number `after`: (its number, gray square of the water)."""
        with urllib.request.urlopen(f"{self.url}/frame.jpg?after={after}", timeout=4) as r:
            n, img = int(r.headers.get("X-Frame") or 0), cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise OSError("no picture")
        return n, water_of(img, CROP)

    def last(self):
        """The newest photo of the gallery, (gray square of the water, Hz), or None."""
        for folder in sorted((f for f in os.listdir(PHOTOS)) if os.path.isdir(PHOTOS) else (), reverse=True):
            try:
                with open(os.path.join(PHOTOS, folder, "index.json")) as fh:
                    newest = sorted(json.load(fh).items(), key=lambda kv: kv[1]["at"], reverse=True)
            except (OSError, ValueError, KeyError):
                continue
            for name, about in newest:
                img = cv2.imread(os.path.join(PHOTOS, folder, name + ".jpg"), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    return water_of(img), float(about["hz"])
        return None

    def play(self, hz):
        rig.command("find", hz=hz)

    def stop(self):
        rig.command("stop")


def water_of(photo, rim=RIM):
    """The water's own square, from a photo that takes in the rim."""
    r = len(photo) / 2 / rim
    a, b = int(round(len(photo) / 2 - r)), int(round(len(photo) / 2 + r))
    return photo[a:b, a:b]


def steady_moment(view):
    """The dish at one fixed moment of its cycle, so two weaves of a still pattern are the
    same weave: the pictures caught near that moment, averaged. (phase_view turns the
    cycle's colours to match from one reading to the next; the moment is read off them.)"""
    full = list(view.full)
    if view.c is None or len(view.frames) != len(full):
        return np.mean(full[-6:], 0).astype(np.uint8)
    small = np.array([f[0] for f in view.frames], np.float32)
    small -= small.mean(0)
    angle = np.angle(np.tensordot(small, np.conj(view.c) * view.inside, axes=2))
    w = np.exp(3 * (np.cos(angle) - 1))
    near = np.argsort(-w)[:12]
    return (sum(float(w[i]) * full[i].astype(np.float32) for i in near) / w[near].sum()).astype(np.uint8)


def pack(loops, hue, about):
    """One weave for the page (see the top)."""
    ropes = [knotwork.rope(l, STEP) for l in loops if len(l) >= 8]
    ropes = [r for r in ropes if len(r) >= 6]
    A = np.concatenate(ropes) if ropes else np.zeros((0, 4))
    h, s = hue(A[:, 0], A[:, 1], SIDE) if hue is not None and len(A) else (np.zeros(len(A)), np.zeros(len(A)))
    head = json.dumps(dict(about, side=SIDE, step=STEP, places=PLACES, lengths=[len(r) for r in ropes], points=len(A))).encode()
    head += b" " * (-len(head) % 4)
    u8 = lambda v: np.clip(np.rint(v), 0, 255).astype(np.uint8).tobytes()
    place = np.clip(np.rint(A[:, [1, 0]] * PLACES), 0, 65535).astype("<u2").tobytes()
    return (len(head).to_bytes(4, "little") + head + place + u8(A[:, 2] * 40) + u8((A[:, 3] + 1) * 127.5) + u8(h * 255) + u8(s * 255))


class Weaver:
    def __init__(self, source, log=print):
        self.source, self.log = source, log
        self.view = phase_view.PhaseView()
        self.new = threading.Condition()
        self.n, self.data, self.water = 0, None, None
        self.wanted = 0.0            # when somebody last asked
        self.trouble = STARTING      # until the eye has had its first look
        self.state = (0.0, 0.0, False)
        self.took = None
        self.shown = None            # what the page has now: (playing, trouble)
        self.last = None             # the last pattern: (picture, colours, Hz)

    def _awake(self):
        return time.monotonic() - self.wanted < IDLE_S

    def watch(self, stop):
        """The eye: pictures at a steady pace while somebody is looking."""
        while not stop.is_set():
            if not self._awake():
                time.sleep(.2)
                continue
            began = time.monotonic()
            try:
                pic, hz, amp, locked = self.source.look()
                with self.new:
                    self.view.update(pic, hz, amp)
                self.state, self.trouble = (hz, amp, locked), None
            except Exception as e:
                self.trouble = f"can't see the dish ({type(e).__name__}); is Dish Live open?"
                time.sleep(1)
            time.sleep(max(0, 1 / LOOKS - (time.monotonic() - began)))

    def weave_once(self):
        """The hands: one weave of what the eye has now. False if there is nothing to weave."""
        with self.new:
            hz, amp, locked = self.state
            seen = len(self.view.full)
            playing = amp > QUIET and seen >= 3
            if playing:
                if seen >= ENOUGH:
                    self.view._work_out()
                pic, hue = steady_moment(self.view), self.view._hue(self.view.c)
        about = dict(hz=round(hz, 1), amp=round(amp, 4), locked=locked, playing=playing, trouble=self.trouble)
        if not playing:
            if self.shown != (False, about["trouble"]):
                if self.last is None:
                    photo = self.source.last()
                    self.last = photo and (photo[0], None, photo[1])
                loops, crossings, pic = [], 0, None
                if self.last is not None:
                    pic, _, loops, crossings = knotwork.trace(self.last[0], n=SIDE, look=knotwork.LIVE)
                    about["rests"] = round(self.last[2], 1)
                self._out(pack(loops, self.last and self.last[1], dict(about, crossings=crossings, loops=len(loops))), pic)
                self.shown = (False, about["trouble"])
            return False
        began, seen = time.monotonic(), pic
        pic, inside, loops, crossings = knotwork.trace(pic, n=SIDE, look=knotwork.LIVE)
        self.took = time.monotonic() - began
        self._out(pack(loops, hue, dict(about, crossings=crossings, loops=len(loops), took=round(self.took, 2))), pic)
        self.shown = (True, None)
        if crossings > PATTERN:      # what it rests on is a pattern, not the climb to one
            self.last = seen, hue, hz
        return True

    def _out(self, data, pic):
        if pic is not None:
            pic = cv2.imencode(".jpg", pic, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        with self.new:
            self.n, self.data, self.water = self.n + 1, data, pic
            self.new.notify_all()

    def work(self, stop):
        while not stop.is_set():
            try:
                if not self._awake() or self.trouble == STARTING or not self.weave_once():
                    time.sleep(.3)
            except Exception as e:               # one bad picture must not end the weaving
                self.log(f"  [weaver] {type(e).__name__}: {e}")
                time.sleep(1)

    def after(self, n, timeout=8.0):
        self.wanted = time.monotonic()
        with self.new:
            self.new.wait_for(lambda: self.n != n and self.data is not None, timeout)
            self.wanted = time.monotonic()
            return self.n, self.data


class Braider:
    """The braid's own eye and hands: several looks a second, and a word to the page only when
    the ropes have moved."""

    def __init__(self, source, log=print):
        self.source, self.log = source, log
        self.braid, self.sway, self.updown = braid.Braid(), sway.Sway(), updown.UpDown()
        self.over = None                         # over and under, as last read from the water
        self.equation, self.eq, self.eq_at = light_equation.LightEquation(), None, 0.0       # the same look as one equation
        self.eye, self.seen = threading.Condition(), None        # the newest picture: its number, itself, and when it came
        self.new = threading.Condition()
        self.n, self.data = 0, None
        self.rock, self.rocked = None, 0         # the ropes' sway, int8 per point, and the change it came with
        self.told_rock, self.readings = None, 0
        self.names, self.wove = b"", 0           # who is who, and the colours; and the change they came with
        self.edge, self.born = np.zeros(0, int), {}      # each point's edge; the change each edge came with
        self.wanted, self.sent, self.told, self.woven = 0.0, None, None, None
        self.state, self.trouble = (0.0, 0.0, False), None

    def _pack(self, at, playing):
        b = self.braid
        ropes, ways = b.strands(ways=True)
        hz, amp, locked = self.state
        A = np.concatenate(ropes) if ropes else np.zeros((0, 4))
        self.sent = A[:, :2]
        head = dict(kind="braid", hz=round(hz, 1), amp=round(amp, 4), locked=locked, playing=playing, trouble=self.trouble,
                    weave=b.weaves, crossings=0 if b.X is None else int(b.crossed.sum()), loops=len(ropes), side=b.side, frame=round(1 / CROP, 5),
                    read=len(b.flips), eq=self.eq, lengths=[len(r) for r in ropes], hues=[round(h, 4) for h in b.hues], points=len(A), at=int(at * 1000))
        body = (np.clip(np.rint(A[:, [1, 0]] * 65535 / b.side), 0, 65535).astype("<u2").tobytes()
                + np.clip(np.rint(A[:, 2] * 40), 0, 255).astype(np.uint8).tobytes() + np.clip(np.rint((A[:, 3] + 1) * 127.5), 0, 255).astype(np.uint8).tobytes())
        rocks, mended = self.sway.version if playing else -1, b.weaves != self.woven
        rock, names, edge = self.rock, self.names, self.edge
        if rocks != self.told_rock or mended:
            waves = self.sway.read(A[:, :2]) if playing and len(A) else None
            far = 4 * sway.HARMONICS
            rock = None if waves is None else np.clip(np.rint(waves * np.r_[[8.] * far, [100.] * (waves.shape[1] - far)]), -127, 127).astype(np.int8)
        if mended:
            names = b"" if not ropes else np.concatenate(ways).astype("<u2").tobytes() + np.rint(b.hue * 255).astype(np.uint8).tobytes()
            edge = np.concatenate([braid.points(w)[0] for w in ways]) // 4 if ropes else np.zeros(0, int)
        with self.new:
            self.n, self.data = self.n + 1, (head, body)
            if mended:
                self.names, self.edge, self.wove, self.woven = names, edge, self.n, b.weaves
                self.born = {i: self.born.get(i, self.n) for i in np.unique(edge).tolist()}
            if rocks != self.told_rock or (rock is None) != (self.rock is None):
                self.rocked, self.told_rock = self.n, rocks
            self.rock = rock
            self.new.notify_all()

    def rocking(self, stop):
        """Its other hand: reads the rock of the wave now and then, without holding up the looks."""
        while not stop.is_set():
            began = time.monotonic()
            try:
                X = self.braid.X
                if began - self.wanted < IDLE_S and self.state[1] > QUIET and X is not None:
                    self.readings = self.readings + 1 if self.sway.work_out(X.copy()) else 0
                    if getattr(self.source, "timed", False) and self.updown.read(self.braid, self.state[0]):
                        self.over = self.updown.over()
            except Exception as e:
                self.log(f"  [sway] {type(e).__name__}: {e}")
            stop.wait(max(.2, SWAY_S[self.readings > 4] - (time.monotonic() - began)))

    def watching(self, stop):
        """Its eye: takes every picture the moment it comes, for the reader of up and down must know when it was taken."""
        n = 0
        while not stop.is_set():
            if time.monotonic() - self.wanted > IDLE_S or self.state[1] <= QUIET:
                time.sleep(.2)
                continue
            try:
                n, pic = self.source.glance(n)
            except OSError:
                time.sleep(.5)
                continue
            now = time.monotonic()
            with self.eye:
                self.seen = n, pic, now
                self.eye.notify_all()
            self.updown.add(pic, now)

    def _glance(self, after):
        if not getattr(self.source, "timed", False):
            return self.source.glance(after) + (time.monotonic(),)
        with self.eye:
            if not self.eye.wait_for(lambda: self.seen is not None and self.seen[0] != after, 4):
                raise OSError("no new picture")
            return self.seen

    def step(self, after):
        """One look. Returns the picture's number."""
        after, pic, now = self._glance(after)
        at = time.time() - .05 - (time.monotonic() - now)
        anew = self.braid.look_at(pic, now)
        self.sway.add(pic, now)
        if anew and self.braid.weaves > 1 and self.braid.changed > .5:
            self.sway.forget(before=now - 4)             # another pattern: the old pictures say nothing about it
            self.updown.forget()
            self.over = None
        if self.over is not None:
            anew |= self.braid.lift(self.over)
        self._equation(now)
        stirred = anew or self.sent is None
        if not stirred and self.braid.X is not None:
            here = np.concatenate(self.braid.strands())[:, :2]
            stirred = len(here) != len(self.sent) or np.percentile(np.hypot(*(here - self.sent).T), 90) > STIR * self.braid.side / 480
        told = (True, None, self.state[0], self.state[2], self.sway.version, self.eq and self.eq["n"])
        if stirred or told != self.told:
            self.told = told
            self._pack(at, True)
        return after

    def _equation(self, now):
        look = self.braid.long
        if look is not None and now - self.eq_at >= EQUATION_S:
            self.eq_at = now
            self.equation.tune(self.state[0] or 40.0)
            self.eq = self.equation.read(look)

    def work(self, stop):
        after, asked = 0, 0.0
        if getattr(self.source, "timed", False):
            threading.Thread(target=self.watching, args=(stop,), daemon=True).start()
        while not stop.is_set():
            if time.monotonic() - self.wanted > IDLE_S:
                time.sleep(.2)
                continue
            began = time.monotonic()
            try:
                if began - asked > 1:
                    asked, was = began, self.state[1] > QUIET
                    before = self.state[0]
                    self.state, self.trouble = self.source.playing(), None
                    if self.state[1] > QUIET and not was:
                        self.braid.rest()
                    if (self.state[1] > QUIET) != was or abs(self.state[0] - before) > .05:
                        self.sway.forget()
                        self.updown.forget()
                        self.over = None
                if self.state[1] > QUIET:
                    after = self.step(after)
                else:
                    self._rest()
                    time.sleep(.3)
            except Exception as e:
                if not isinstance(e, OSError):
                    self.log(f"  [braid] {type(e).__name__}: {e}")
                self.trouble, asked = "can't see the dish; is Dish Live open?", 0.0
                self.state = (self.state[0], 0.0, False)
                self._rest()
                time.sleep(1)
            time.sleep(max(0, 1 / GLANCES - (time.monotonic() - began)))

    def _rest(self):
        """The tone is off: the braid stays as it was (at first, a braid of the newest photo)."""
        if self.braid.X is None:
            photo = self.source.last()
            if photo:
                self.braid.look_at(photo[0], time.monotonic())
                self._equation(time.monotonic())
        told = (False, self.trouble, None, None)
        if told != self.told:
            self.told = told
            self._pack(time.time(), False)

    def after(self, n, timeout=8.0):
        self.wanted = time.monotonic()
        with self.new:
            self.new.wait_for(lambda: self.n != n and self.data is not None, timeout)
            self.wanted = time.monotonic()
            rocked, wove = 0 < self.rocked <= n, 0 < self.wove <= n
            new = [] if wove else [i for i, born in self.born.items() if born > n]
            n, data, rock, names, edge = self.n, self.data, self.rock, self.names, self.edge
        if data is None:
            return n, None
        head = dict(data[0], now=int(time.time() * 1000), names="same" if wove else "new")
        head["sway"] = how = None if rock is None else "new" if not rocked else "same" if wove else "some"
        if how == "some":
            head["fresh"] = new
            rock = rock[np.isin(edge, new)]
        head = json.dumps(head).encode()
        head += b" " * (-len(head) % 4)
        return n, (len(head).to_bytes(4, "little") + head + data[1] + (rock.tobytes() if how in ("new", "some") else b"") + (b"" if wove else names))


def serve(weaver, port, braider=None):
    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, body, kind, code=200, **more):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in more.items():
                self.send_header(k.replace("_", "-"), v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            try:
                if u.path in PAGES:
                    name, kind = PAGES[u.path]
                    with open(os.path.join(HERE, name), "rb") as fh:
                        return self._send(fh.read(), kind)
                if u.path == "/weave" or (u.path == "/braid" and braider is not None):
                    q = urllib.parse.parse_qs(u.query).get("after", ["0"])[0]
                    n, data = (weaver if u.path == "/weave" else braider).after(int(q) if q.isdigit() else 0)
                    if data is None:
                        return self._send(b"", "text/plain", 503)
                    return self._send(data, "application/octet-stream", X_Weave=str(n))
                if u.path == "/water.jpg":
                    pic = weaver.water
                    return self._send(pic or b"", "image/jpeg", 200 if pic else 404)
                self._send(b"not found", "text/plain", 404)
            except (BrokenPipeError, ConnectionResetError):
                pass
        def do_POST(self):
            size = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(size) if 0 < size < 2000 else b"{}"
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            if self.headers.get("X-Weaver") != "1" or host not in ("127.0.0.1", "localhost"):
                return self._send(b"only the weaver's own page may do this", "text/plain", 403)
            try:
                if self.path == "/play":
                    hz = float(json.loads(body)["hz"])
                    if not LOW <= hz <= HIGH:
                        return self._send(f"Pick a frequency from {LOW:g} to {HIGH:g} Hz.".encode(), "text/plain", 400)
                    weaver.source.play(round(hz, 1))
                elif self.path == "/stop":
                    weaver.source.stop()
                else:
                    return self._send(b"not found", "text/plain", 404)
            except (ValueError, KeyError, TypeError):
                return self._send(f"Pick a frequency from {LOW:g} to {HIGH:g} Hz.".encode(), "text/plain", 400)
            except BaseException as e:       # rig.command ends the program when the finder is closed
                return self._send(f"The finder isn't answering ({type(e).__name__}). Is it open?".encode(), "text/plain", 503)
            self._send(b"ok", "text/plain")
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), H)
    server.daemon_threads = True
    return server


def already_there(port):
    """Is it a live weaver that holds this port?"""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as r:
            return b"<title>Live weaver</title>" in r.read(4000)
    except OSError:
        return False


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8781)
    p.add_argument("--dish", default="http://127.0.0.1:8780")
    p.add_argument("--no-open", action="store_true", help="don't open the page in the browser")
    a = p.parse_args()
    page = f"http://127.0.0.1:{a.port}"
    phase_view.SAY_S = 1e20              # its own log lines belong to the finder
    try:
        os.nice(5)
    except OSError:
        pass
    weaver, braider, stop = Weaver(Source(a.dish)), Braider(Source(a.dish)), threading.Event()
    try:
        server = serve(weaver, a.port, braider)
    except OSError as e:
        if e.errno != errno.EADDRINUSE:
            raise
        if not already_there(a.port):
            raise SystemExit(f"Another program is using port {a.port}. Try: python3 live_weaver.py --port {a.port + 1}")
        print(f"The live weaver is already running: {page}")
        if not a.no_open:
            webbrowser.open(page)
        return
    for job in (weaver.watch, weaver.work, braider.work, braider.rocking):
        threading.Thread(target=job, args=(stop,), daemon=True).start()
    print(f"Live weaver: {page}   (Control-C stops it)", flush=True)
    if not a.no_open:
        webbrowser.open(page)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        stop.set()


if __name__ == "__main__":
    main()

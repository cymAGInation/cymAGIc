"""The dish coloured by its own cycle.

A few seconds of pictures at one drive go round a loop: the water passes
through its cycle again and again, and the camera catches it at scattered
moments of it. The two strongest ways the pictures change (their principal
components) go round that loop like cos and sin, so each picture's angle on
the loop is the moment of the cycle it caught. Nothing is timed by the clock:
the frames' read times don't say when the water was caught, the pictures do.

Then every spot of the dish gets the colour of the moment in the cycle when
it lights up (its first harmonic over the loop), and the brightness of how
much it lights up. Threads that light up together share a colour; arms that
light up half a cycle apart get opposite colours. The colour wheel is the
cycle: the circle in Jeff's Hopf picture, shown on every thread.

Colours are kept steady from one update to the next (the loop has no start
of its own and could be read either way round; each new picture is turned to
match the last). With no loop in the pictures (flat water, or the drive just
changed) nothing is drawn.

save() writes the picture at the camera's own size (the full-size frames of
the same few seconds, worked out the same way and turned to match the panel's
colours), beside the dish itself: the finder's Screenshot button.

HALF SPEED (2026-12-14): Faraday waves move at half the drive frequency, the
wall's edge waves at the drive itself. Between two frames in a row the camera
moves round the pictures' loop by frac(f_answer x frame gap): at 42.1 Hz and
~8 frames a second, about half-way round for half the drive, hardly at all
for the drive. So the loop's step per frame, against those two, says which
the water is doing. On Jeff's frames of 12-14 at 42.1 Hz it read the rings
(0.146) and the blobby rings (0.18) as the drive, and the full 12-arm pattern
(0.20) as half the drive. It can't tell when the two predictions coincide at
the camera's frame rate, and says so.

KNOT POINTS AND THE BRAID (2026-12-26, Jeff's 2.5D braid): the colour is the
moment of the cycle, so the picture is the dish with the cycle as a third
direction. Where every colour of the wheel meets at one point, the crest goes
once round that point each cycle: going round a little circle there, the
colour runs once all the way round the wheel. Those are the knot points (the
threads twist round them), ringed white on the picture: a plain ring where the
crest goes round one way, a ring with a dot the other. A point counts only where the loop stays well
clear, all round its little circle, of the same pictures taken in scrambled
order (their moments shuffled), and the scrambled pictures are searched the
same way: the status says how many the shuffle alone gives.
Second by second the knot points move a little; followed from one picture
to the next, two that go round each other (half a turn or more) are one
crossing over seconds (in the log).
Within one cycle (the 2.5D braid): the pictures sorted by their moment of the
cycle make a little volume, the dish with the cycle as its third direction.
Each spot's brightness round the cycle is written as a wave, and that wave's
knot points are followed moment to moment through the volume: the knot
lines. A line that comes back to its start after one cycle goes once round;
two neighbouring ones are linked when one winds round the other as the cycle
goes round (Jeff's Hopf picture: every two fibres link once). Lines can also
swap places, or be born and gone in the cycle. Closed lines are drawn on the
picture squashed flat, white when linked. (Bright spots themselves can't be
followed: in a standing wave a crest blinks on and off in place.) A point
counts only where the wave stands well clear of the camera's grain all round
it, and the same is read from the pictures in scrambled order, which make no
lasting lines. Watch-only.

WOVEN (2026-12-28: "they don't really look like knots, those are just dots"): the panel
draws the pattern itself as knotwork, the bright threads as strands that go over and
under each other, coloured by the moment of the cycle each spot lights up (pale where
it hardly changes). Since 2026-12-29 it is the website's braid (knot_panel.py, braid.py):
the same strands over time, carried along with the water, only between the holes the
persistence barcode calls real; before, it was woven afresh every 3 s and all of it
jumped. The same knot has a window of its own, as smooth as the website (this panel is
only drawn once a round of the finder's loop). Where the threads run, their thickness and their colour are the water's; the
over and under is the weaving rule, not a reading. The knot points above stay in the
words beside it. save() also writes a full-size weave, every thread of the lace
(knotwork.py), next to the cycle colours.

The confirmed speed steers the two-edge learner. Saving this file updates a running finder.
"""
import collections
import importlib.util
import math
import os
import threading
import time

import numpy as np

import knotwork

# knot_panel.py, the one beside this file, read afresh: saving this file makes a running finder take over that one too.
_beside = importlib.util.spec_from_file_location("knot_panel", os.path.join(os.path.dirname(os.path.abspath(__file__)), "knot_panel.py"))
knot_panel = importlib.util.module_from_spec(_beside)
_beside.loader.exec_module(knot_panel)

try:
    import cv2
except Exception:
    cv2 = None

RES = 240         # the dish square kept per frame (the panel is about this size)
SMALL = 72        # the size the loop is found at
WINDOW = 40       # frames looked at together (about 5 s at the rig's 8 fps)
EVERY_S = 1.0     # how often the picture is worked out again, while it is shown
LACE_MAX = 1800   # px: the biggest full-size weave
JUDGE_S = 2.0     # how often the half-speed reading is taken
SAY_S = 10.0      # how often it is written to the log
KNOT_R = 3.0      # px (at RES): the little circle a knot point's turn is read round
KNOT_NOISE = 2.0  # round that circle the loop must stay this many times the scrambled pictures' strength
KNOT_BLUR = 1.5   # px: the picture is smoothed this much before the knot points are looked for
KNOT_MATCH = 6.0  # px: how far a knot point may move between two pictures and still be the same one
KNOT_NEIGHBOURS = 6   # each knot point's braid is read against this many nearest others
PANEL_W, PANEL_H = 420, 236   # the finder's Masked panel (px) and the square picture in its middle
MARGIN_CHARS = 12     # Menlo 11 letters (7 px) that fit in each margin beside the picture
CYCLE_SLICES = 12     # moments of the cycle the pictures are sorted into (the volume's third direction)
CYCLE_KAPPA = 4.0     # how sharply a picture belongs to the moments near its own (von Mises)
SPOT_STEP = 4.0       # px at RES/2: how far a knot point may move from one moment to the next
SPOT_SEP = 3.0        # px at RES/2: knot lines closer than this can't be told going round each other


def _disc(n, frac=0.95):
    yy, xx = np.mgrid[:n, :n]
    c = (n - 1) / 2.0
    return np.hypot(xx - c, yy - c) <= frac * n / 2.0


class PhaseView:
    def __init__(self, res=RES):
        self.res = int(res)
        self.frames = collections.deque(maxlen=WINDOW)    # (panel-size uint8, small float32)
        self.full = collections.deque(maxlen=WINDOW)      # the same frames at the camera's size (uint8)
        self.key = None              # the drive the frames belong to
        self.inside = _disc(self.res)
        self.inside_small = _disc(SMALL)
        self.c = None                # each spot's first harmonic over the cycle (complex)
        self.share = None            # how much of the pictures' change the loop carries
        self.rgb = None
        self.made = 0.0
        self.times = collections.deque(maxlen=WINDOW)     # when each frame came in (s)
        self.amps = collections.deque(maxlen=WINDOW)      # the drive amplitude each frame was taken at
        self.tally = None            # (last raw verdict, consecutive count)
        # The last half-speed reading: (step, half, drive, verdict, amp, frames,
        # code, tally, frequency, monotonic receipt time). It is taken only from frames at one unchanged drive
        # (amp), so the learner can tell whether it belongs to the drive it is
        # at now; code is the confirmed answer at this drive: "faraday", "drive"
        # or "unclear"; verdict is this one reading's.
        self.speed = None
        self._judged = 0.0
        self._said = 0.0
        self.amp = None
        # The pattern woven into knots (see the top).
        self.phi = None              # each picture's moment of the cycle, as last worked out
        self.woven = None            # (picture, crossings, strands)
        self.knot = knot_panel.Panel()      # draws it, in a program and a window of its own while it is shown
        self._dyed = None            # the cycle's colours it was last given
        # Knot points and the braid (see the top).
        self.knot_pts = None         # this picture's knot points: rows (x, y, turn) at RES
        self.knot_twin = 0           # how many the scrambled pictures gave
        self._knot_key = None        # the drive the braid belongs to
        self._kp = None              # the last picture's points: rows (id, x, y, turn)
        self._turns = {}             # (id, id) -> how far the pair has turned round each other (radians)
        self._done = [0, 0, 0]       # pairs no longer followed: [pairs, went round, net way]
        self._next_id = 0
        self._knots_said = 0.0
        self.cyc = None              # the braid in one cycle (see _cycle_braid)
        self.cyc_twin = None         # the same read from the pictures in scrambled order
        self._strands = []           # closed knot lines to draw: (moments x 2 at RES/2, linked?)

    def after_reload(self):
        # Old live objects have no amplitude history; gather a fresh window.
        self.__init__(self.res)

    def update(self, crop, drive_hz, amplitude, mixed=False, t=None):
        """crop: the dish square (uint8, any size; resized here). t: when the
        frame came in (default now)."""
        key = None if (mixed or amplitude <= 0 or not drive_hz) else round(float(drive_hz), 1)
        if (key != self.key or crop is None
                or (self.full and self.full[-1].shape != crop.shape)):
            self.frames.clear()      # a new frequency, the drive off, music, or a moved mask: a new cycle
            self.full.clear()
            self.times.clear()
            self.amps.clear()
            self.key = key
            self.c = None
            self.speed = None
            self.tally = None
            self.rgb = self.share = None
            self.phi = None
            if key is None:
                self.knot.rest()     # (at another frequency the knot goes on from the one that is there)
            self._judged = 0.0
        elif self.amp is not None and self.amp != float(amplitude):
            # A nudge of the amplitude: the colour picture keeps its pictures
            # (one step hardly changes the pattern, and wiping them left the
            # panel "gathering pictures" after every step, 12-14). Only the
            # half-speed check starts over: it judges just the frames taken
            # since this nudge (the trailing run below), so it stays per drive.
            self.speed = None
            self.tally = None
            self._judged = 0.0
        if key is None or crop is None:
            return
        now = time.monotonic() if t is None else float(t)
        self.times.append(now)
        self.amps.append(float(amplitude))
        self.amp = float(amplitude)
        self.full.append(np.asarray(crop, np.uint8))
        if time.monotonic() - self.knot.asked < knot_panel.HIDDEN_S:
            self.knot.feed(self.full[-1], now, None if self.c is self._dyed else self.c, key, self.amp)
            self._dyed = self.c
        g = crop if crop.shape[0] == self.res else cv2.resize(crop, (self.res, self.res),
                                                                 interpolation=cv2.INTER_AREA)
        s = cv2.resize(g, (SMALL, SMALL), interpolation=cv2.INTER_AREA).astype(np.float32)
        self.frames.append((g.astype(np.uint8), s[self.inside_small]))
        # The frames at this drive: the trailing run at the same amplitude.
        run = 0
        for a in reversed(self.amps):
            if abs(a - self.amp) > 1e-9:
                break
            run += 1
        if now - self._judged >= JUDGE_S and run >= WINDOW // 2 \
                and len(self.times) == len(self.frames) == len(self.amps):
            self._judged = now
            sp = self._half_speed(run)
            # Require two consecutive clear readings. An uncertain reading
            # clears confirmation, so old votes cannot turn uncertainty true.
            raw = sp[6] if sp is not None else "unclear"
            previous, count = self.tally or (None, 0)
            count = count + 1 if raw == previous else 1
            self.tally = (raw, count)
            code = raw if raw != "unclear" and count >= 2 else "unclear"
            self.speed = (None if sp is None else sp[:6] +
                          (code, {raw: count}, self.key, time.monotonic(), self._shape_signature(run)))
            if self.speed is not None and now - self._said >= SAY_S:
                self._said = now
                step, half, drive, verdict = self.speed[:4]
                print(f"  [CYCLE] {self.key:g}Hz amp={self.amp:.4f}  the loop moves {step:.2f} a frame "
                      f"(half the drive would be {half:.2f}, the drive {drive:.2f}): {verdict}; confirmed {self.speed[6]}")

    def _shape_signature(self, last=None):
        """Normalized angular image spectrum: record geometry, not a lock gate.
        last: only the most recent frames (those at the current drive)."""
        fr = list(self.frames)[-last:] if last else list(self.frames)
        g = np.mean([f[0] for f in fr], axis=0)
        yy, xx = np.mgrid[:self.res, :self.res]
        x, y = xx - (self.res-1)/2, yy - (self.res-1)/2
        radius = np.hypot(x, y)
        angle = np.arctan2(y, x)
        mask = (radius > .15*self.res) & (radius < .45*self.res)
        weights = g[mask] - np.mean(g[mask])
        power = np.array([abs(np.sum(weights*np.exp(-1j*k*angle[mask])))**2 for k in range(1,25)])
        total = float(power.sum())
        return {"angular_power": (power / total).round(4).tolist() if total > 0 else [0.0]*24,
                "contrast": round(float(np.std(g[mask])), 3)}

    def _half_speed(self, last):
        """(step, half, drive, verdict, amp, frames, code) from the last
        `last` frames (all at the current drive): the loop's median step per
        frame (0..0.5 of a turn) against what half the drive and the drive
        predict at the median frame gap. None with no loop."""
        phi, share = self._loop(last)
        if phi is None:
            return None
        step = float(np.median(np.abs(((np.diff(phi) / (2 * np.pi) + 0.5) % 1.0) - 0.5)))
        gaps = np.diff(np.array(self.times)[-last:])
        if not np.all(np.isfinite(gaps)) or np.any(gaps <= 0):
            return None
        gap = float(np.median(gaps))
        turn = lambda hz: abs(((hz * gap + 0.5) % 1.0) - 0.5)
        half, drive = turn(self.key / 2.0), turn(self.key)
        near, far = sorted((abs(step - half), abs(step - drive)))
        if abs(half - drive) < 0.1:
            verdict, code = "can't tell at this frame rate", "unclear"
        elif near > 0.08 or near > 0.5 * far:
            verdict, code = "can't tell: it fits neither clearly", "unclear"   # the nearer must fit twice as well
        elif abs(step - half) < abs(step - drive):
            verdict, code = "half the drive: Faraday waves", "faraday"
        else:
            verdict, code = "the drive: edge waves, not Faraday", "drive"
        return step, half, drive, verdict, self.amp, last, code

    def _loop(self, last=None):
        """Each frame's moment in the cycle (its angle on the pictures' loop)
        and the loop's share of the change, or (None, share) with no loop.
        last: only the most recent frames."""
        fr = list(self.frames)[-last:] if last else list(self.frames)
        n = len(fr)
        X = np.array([f[1] for f in fr])
        X -= X.mean(0)
        U, S, _ = np.linalg.svd(X, full_matrices=False)
        tot = float((S ** 2).sum())
        share = float((S[:2] ** 2).sum() / tot) if tot > 0 else 0.0
        if share < 3 * 2.0 / (n - 1):
            return None, share
        return np.arctan2(U[:, 1] * S[1], U[:, 0] * S[0]), share

    @staticmethod
    def _harmonic(frames, phi):
        A = np.array(frames, np.float32)
        return np.tensordot(np.exp(-1j * phi).astype(np.complex64), A - A.mean(0), axes=1) / len(A)

    @staticmethod
    def _colour(c, inside):
        a = np.abs(c)
        top = float(np.percentile(a[inside], 99.5)) or 1.0
        hsv = np.zeros(c.shape + (3,), np.uint8)
        hsv[..., 0] = ((np.angle(c) + np.pi) / (2 * np.pi) * 179).astype(np.uint8)
        hsv[..., 1] = 220
        hsv[..., 2] = (np.clip(a / top, 0, 1) ** 0.7 * 255 * inside).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    def save(self, dish_rgb, folder, label=""):
        """Write the dish (RGB, any size) beside its cycle colours at the
        camera's size. Returns the file's path, or why it couldn't."""
        if self.key is None:
            return "no picture: the drive is off"
        if len(self.full) < WINDOW // 2 or len(self.full) != len(self.frames):
            return f"no picture yet: gathering pictures ({len(self.frames)} of {WINDOW})"
        phi, share = self._loop()
        if phi is None:
            return f"no picture: no loop in the pictures (it carries {share:.0%} of the change)"
        pic, hue = self._moment(phi), self._hue(self.c)
        c = self._harmonic(list(self.full), phi)
        if self.c is not None:      # the panel's colours
            small = cv2.resize(c.real, self.c.shape[::-1], interpolation=cv2.INTER_AREA) + \
                1j * cv2.resize(c.imag, self.c.shape[::-1], interpolation=cv2.INTER_AREA)
            m = self.inside
            z, z2 = np.vdot(self.c[m], small[m]), np.vdot(self.c[m], np.conj(small[m]))
            if abs(z2) > abs(z):
                c, z = np.conj(c), z2
            c = c * np.exp(-1j * np.angle(z))
        n = c.shape[0]
        colour = self._colour(c, _disc(n))
        dish = cv2.resize(np.asarray(dish_rgb, np.uint8), (n, n), interpolation=cv2.INTER_AREA)
        sheet = np.hstack([dish, np.zeros((n, max(4, n // 60), 3), np.uint8), colour])
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, time.strftime("%Y-%m-%d_%H%M%S") + f"_{self.key:g}Hz{label}.png")
        cv2.imwrite(path, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        threading.Thread(target=self._save_weave, args=(pic, hue, path[:-4] + "_knots.png"), daemon=True).start()
        return path

    @staticmethod
    def _save_weave(pic, hue, path):
        """The full-size weave, every thread of the lace: some 15 s of work, so on its own thread."""
        out, crossings, loops = knotwork.weave_picture(pic, n=min(2 * len(pic), LACE_MAX), hue=hue, back=.25, look=knotwork.LACE)
        cv2.imwrite(path, cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
        print(f"  [KNOTS] woven: {crossings} crossings, {loops} closed loops -> {path}")

    def _moment(self, phi):
        """The dish at the moment of the cycle the last picture caught, at the camera's
        size: the pictures caught near that moment, averaged, so the lace stays sharp."""
        full = list(self.full)
        if phi is None or len(phi) != len(full):
            return full[-1]
        w = np.exp(CYCLE_KAPPA * (np.cos(phi - phi[-1]) - 1))
        near = np.argsort(-w)[:12]
        return (sum(float(w[i]) * full[i].astype(np.float32) for i in near) / w[near].sum()).astype(np.uint8)

    @staticmethod
    def _hue(c):
        """Colour for knotwork: the moment of the cycle a spot lights up, pale where it hardly does."""
        if c is None:
            return None
        c = _smooth(c, 2.0)
        full = float(np.percentile(np.abs(c), 80)) or 1.0

        def hue(y, x, n):
            z = _sample(c, np.clip(x * len(c) / n, 0, len(c) - 1.001), np.clip(y * len(c) / n, 0, len(c) - 1.001))
            return (np.angle(z) + np.pi) / (2 * np.pi), .55 * np.clip(np.abs(z) / full, 0, 1)
        return hue

    def _work_out(self):
        n = len(self.frames)
        if n < WINDOW // 2:
            self.rgb, self.share, self.phi = None, None, None
            return
        X = np.array([f[1] for f in self.frames])
        X -= X.mean(0)
        U, S, _ = np.linalg.svd(X, full_matrices=False)
        tot = float((S ** 2).sum())
        self.share = float((S[:2] ** 2).sum() / tot) if tot > 0 else 0.0
        # Camera noise alone spreads the change evenly over the components:
        # two of n-1 carry about 2/(n-1). A loop carries far more.
        if self.share < 3 * 2.0 / (n - 1):
            self.rgb, self.c, self.phi = None, None, None
            self.knot_pts, self._kp = None, None     # no loop: the strands break here
            return
        phi = self.phi = np.arctan2(U[:, 1] * S[1], U[:, 0] * S[0])
        A = np.array([f[0] for f in self.frames], np.float32)
        c = np.tensordot(np.exp(-1j * phi).astype(np.complex64), A - A.mean(0), axes=1) / n
        if self.c is not None and self.c.shape == c.shape:
            m = self.inside
            z = np.vdot(self.c[m], c[m])
            z2 = np.vdot(self.c[m], np.conj(c[m]))
            if abs(z2) > abs(z):
                c, z = np.conj(c), z2
            c = c * np.exp(-1j * np.angle(z))
        self.c = c
        a = np.abs(c)
        top = float(np.percentile(a[self.inside], 99.5)) or 1.0
        hsv = np.zeros((self.res, self.res, 3), np.uint8)
        hsv[..., 0] = ((np.angle(c) + np.pi) / (2 * np.pi) * 179).astype(np.uint8)
        hsv[..., 1] = 220
        hsv[..., 2] = (np.clip(a / top, 0, 1) ** 0.7 * 255 * self.inside).astype(np.uint8)
        self.rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        self._knots(A, phi, c)

    def _knots(self, A, phi, c):
        """This picture's knot points, against the same pictures in scrambled
        order; followed on from the last picture's (the braid); ringed."""
        if self._knot_key != self.key:
            self._knot_key, self._kp, self._turns, self._done = self.key, None, {}, [0, 0, 0]
        rng = np.random.default_rng(len(A))
        A0 = A - A.mean(0)
        scr = [_smooth(np.tensordot(np.exp(-1j * rng.permutation(phi)).astype(np.complex64), A0, axes=1)
                       / len(A)) for _ in range(3)]
        mag = [np.abs(s) for s in scr]
        pts = _knot_points(_smooth(c), (mag[0] + mag[1] + mag[2]) / 3.0, self.inside)
        self.knot_twin = len(_knot_points(scr[0], (mag[1] + mag[2]) / 2.0, self.inside))
        self.knot_pts = pts
        self._follow(pts)
        self._cycle_braid(A, phi)
        f = self.res / (2 * (self.res // 2))
        for pos, lk in self._strands:  # each closed knot line squashed flat: white if it links a neighbour
            poly = np.round((pos * 2 + 0.5) * f).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(self.rgb, [poly], True, (255, 255, 255) if lk else (120, 120, 120), 1, cv2.LINE_AA)
        for x, y, q in pts:          # a knot point is dark (it lights up at every moment equally): ring it white
            xy = (int(round(x)), int(round(y)))
            cv2.circle(self.rgb, xy, 3 + int(abs(q)), (255, 255, 255), 1, cv2.LINE_AA)
            if q < 0:
                cv2.circle(self.rgb, xy, 1, (255, 255, 255), -1)
        now = time.monotonic()
        if now - self._knots_said >= SAY_S:
            self._knots_said = now
            pairs, rnd, _ = self.braid()
            print(f"  [KNOTS] {self.key:g}Hz: " + self.knot_words().replace("\n", "; ")
                  + f"; knot points over seconds: {rnd} of {pairs} pairs went round each other")

    def _cycle_braid(self, A, phi):
        """The 2.5D braid. The pictures sorted by their moment of the cycle make
        a little volume: the dish, with the cycle as its third direction. The
        bright spots of the moving water are followed through it, moment to
        moment, as strands; a strand that comes back to where it started after
        one cycle is closed. Two closed neighbours link when one goes round
        the other as the cycle goes round (how many times: the linking
        number). A knot point counts only where the wave stands
        well clear of the camera's own grain all round it; the same is read
        from the pictures in scrambled order, which make no lasting lines."""
        self.cyc = self.cyc_twin = None
        self._strands = []
        h = A.shape[1] // 2
        a = A[:, :2 * h, :2 * h].reshape(len(A), h, 2, h, 2).mean((2, 4))
        inside = _disc(h)
        s = np.sort(np.mod(phi, 2 * np.pi))
        if np.diff(np.append(s, s[0] + 2 * np.pi)).max() > 2 * (2 * np.pi / CYCLE_SLICES):
            self.cyc = {"why": "the pictures don't cover the whole cycle yet"}
            return
        rng = np.random.default_rng(len(A) + 1)
        V = _cycle_volume(a, phi)
        Vs = _cycle_volume(a, rng.permutation(phi))
        W, Ws = _wave(V), _wave(Vs)
        floor = _noise_floor(a, phi, inside)
        self.cyc, self._strands = _braid_read(_moment_knots(W, floor, inside))
        self.cyc_twin, _ = _braid_read(_moment_knots(Ws, floor, inside))

    def cycle_words(self):
        c = self.cyc
        if not c:
            return ""
        if "why" in c:
            return "knot lines through the cycle: " + c["why"]
        t = self.cyc_twin or {}
        s = (f"knot lines through the cycle: {c['closed']} go once round (white = linked), "
             f"{c['more']} swap places, {c['open']} born and gone\n"
             f"linked {c['linked']} of {c['pairs']} neighbour pairs")
        if c["linked"]:
            s += (f" ({c['plus']} one way, {c['minus']} the other"
                  + (f", {c['big']} more than once" if c["big"] else "") + ")")
        return s + f"  |  scrambled: {t.get('closed', 0)} lines, {t.get('linked', 0)} linked"

    def _follow(self, pts):
        """Match this picture's knot points to the last one's (the same way
        round, close by); each pair followed adds how far it turned round the
        other since the last picture."""
        prev = self._kp
        ids = np.full(len(pts), -1, int)
        if prev is not None and len(prev) and len(pts):
            d = np.hypot(pts[:, None, 0] - prev[None, :, 1], pts[:, None, 1] - prev[None, :, 2])
            d[np.sign(pts[:, None, 2]) != np.sign(prev[None, :, 3])] = np.inf
            used = set()
            for k in np.argsort(d, axis=None):
                i, j = divmod(int(k), d.shape[1])
                if d[i, j] > KNOT_MATCH:
                    break
                if ids[i] < 0 and j not in used:
                    ids[i] = int(prev[j, 0])
                    used.add(j)
        for i in np.nonzero(ids < 0)[0]:
            ids[i] = self._next_id
            self._next_id += 1
        cur = np.column_stack([ids, pts]) if len(pts) else np.zeros((0, 4))
        alive = set(int(i) for i in ids)
        if prev is not None and len(prev) and len(cur):
            was = {int(r[0]): r[1:3] for r in prev}
            both = [k for k in range(len(cur)) if int(cur[k, 0]) in was]
            I = cur[both, 0].astype(int)
            P1 = cur[both, 1:3]
            P0 = np.array([was[i] for i in I]).reshape(-1, 2)
            V0 = P0[None, :, :] - P0[:, None, :]
            V1 = P1[None, :, :] - P1[:, None, :]
            step = np.arctan2(V0[..., 0] * V1[..., 1] - V0[..., 1] * V1[..., 0],
                              (V0 * V1).sum(-1))
            D0 = np.hypot(V0[..., 0], V0[..., 1])
            far = np.minimum(D0, np.hypot(V1[..., 0], V1[..., 1])) > 2 * KNOT_R
            # Each point's KNOT_NEIGHBOURS nearest: strands far apart can't
            # cross in one step (and all pairs of a lattice would be slow).
            near = np.zeros_like(far)
            if len(I) > 1:
                np.fill_diagonal(D0, np.inf)
                nb = np.argsort(D0, axis=1)[:, :KNOT_NEIGHBOURS]
                near[np.repeat(np.arange(len(I)), nb.shape[1]), nb.ravel()] = True
            far &= near | near.T
            for a, b in zip(*np.nonzero(np.triu(far, 1))):
                key = (min(I[a], I[b]), max(I[a], I[b]))
                self._turns[key] = self._turns.get(key, 0.0) + float(step[a, b])
        for key in [k for k in self._turns if k[0] not in alive or k[1] not in alive]:
            v = self._turns.pop(key)
            self._done[0] += 1
            if abs(v) >= math.pi:
                self._done[1] += 1
                self._done[2] += 1 if v > 0 else -1
        self._kp = cur

    def braid(self):
        """(pairs followed, pairs that went round each other, net way) at this drive."""
        v = list(self._turns.values())
        rnd = [x for x in v if abs(x) >= math.pi]
        return (self._done[0] + len(v), self._done[1] + len(rnd),
                self._done[2] + sum(1 if x > 0 else -1 for x in rnd))

    def knot_words(self):
        if self.knot_pts is None:
            return ""
        q = self.knot_pts[:, 2]
        cw = self.cycle_words()
        return (f"knot points {len(q)} ({int((q > 0).sum())} one way: ring, {int((q < 0).sum())} the other: dotted ring)"
                f"  |  scrambled pictures give {self.knot_twin}" + ("\n" + cw if cw else ""))

    def render(self, size):
        """The pattern woven into a knot, coloured by its cycle, RGB uint8 size x size
        (the cycle's colours alone until the knot is there; dark with nothing to show)."""
        now = time.monotonic()
        if now - self.made >= EVERY_S:
            self._work_out()
            self.made = time.monotonic()
        self.woven = self.knot.picture(size)
        img = (self.woven[0] if self.woven is not None else self.rgb if self.rgb is not None
               else np.zeros((self.res, self.res, 3), np.uint8))
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)

    def status(self):
        """The panel's words, kept off the picture: the finder writes them from
        the panel's top left in Menlo 11 (7 px a letter) and the picture fills
        the middle PANEL_H px of the PANEL_W px panel, so the cycle goes in the
        left margin and the knots in the right one, MARGIN_CHARS letters each."""
        left, right = ["Cycle"], []
        if self.key is None:
            left += ["waiting for", "the drive"]
        else:
            left.append(f"{self.key:g} Hz")
            if self.share is None:
                left += ["gathering", f"{len(self.frames)} of {WINDOW}"]
            elif self.rgb is None:
                left += ["no loop", f"({self.share:.0%})"]
            else:
                left += ["colour =", "moment it", "lights up", f"loop {self.share:.0%}"]
                if self.speed is not None and len(self.speed) > 7:
                    v = str(self.speed[3])
                    left += ["", "moving at", "half drive" if "Faraday w" in v else
                             "the drive" if "edge waves" in v else "can't tell",
                             f"(F{self.speed[7].get('faraday', 0)} D{self.speed[7].get('drive', 0)})"]
            right = self._knot_column()
        return _two_columns(left, right)

    def _knot_column(self):
        made = [f"{self.woven[1]} crossed", f"{self.woven[2]} strands", ""] if self.woven is not None else []
        return made + self._point_column()

    def _point_column(self):
        if self.knot_pts is None:
            return []
        q = self.knot_pts[:, 2]
        out = ["knot points", f"{len(q)}: {int((q > 0).sum())} ring", f"   {int((q < 0).sum())} dotted",
               f"shuffle {self.knot_twin}", "", "knot lines"]
        c, t = self.cyc, self.cyc_twin or {}
        if not c:
            return out
        if "why" in c:
            return out + ["(need the", "whole cycle)"]
        out += [f"{c['closed']} go round", f"{c['open']} born+gone", f"{c['more']} swap",
                f"linked {c['linked']}/{c['pairs']}"]
        if c["linked"]:
            out.append(f"({c['plus']}+ {c['minus']}-)")
        return out + [f"shuffle {t.get('closed', 0)}/{t.get('linked', 0)}"]


def _two_columns(left, right):
    """Lines with left[i] from the panel's left edge and right[i] starting
    just right of the picture (fixed-width letters, 7 px each, from x = 6)."""
    col = -(-((PANEL_W + PANEL_H) // 2 + 4 - 6) // 7)       # first letter right of the picture
    rows = []
    for i in range(max(len(left), len(right))):
        l = left[i][:MARGIN_CHARS] if i < len(left) else ""
        r = right[i][:MARGIN_CHARS] if i < len(right) else ""
        rows.append((l.ljust(col) + r).rstrip() if r else l)
    return "\n".join(rows)


def _wrap(d):
    return (d + np.pi) % (2 * np.pi) - np.pi


def _smooth(c, s=KNOT_BLUR):
    return (cv2.GaussianBlur(np.ascontiguousarray(c.real, np.float32), (0, 0), s)
            + 1j * cv2.GaussianBlur(np.ascontiguousarray(c.imag, np.float32), (0, 0), s))


def _sample(f, x, y):
    """f at the points (x, y), bilinear; the points lie inside f."""
    x0 = np.clip(np.floor(x).astype(int), 0, f.shape[1] - 2)
    y0 = np.clip(np.floor(y).astype(int), 0, f.shape[0] - 2)
    fx, fy = x - x0, y - y0
    return (f[y0, x0] * (1 - fx) * (1 - fy) + f[y0, x0 + 1] * fx * (1 - fy)
            + f[y0 + 1, x0] * (1 - fx) * fy + f[y0 + 1, x0 + 1] * fx * fy)


def _knot_points(c, floor, inside, r=None):
    """Points the whole cycle turns round: rows (x, y, turn). turn is how many
    times the moment of the cycle goes round the clock on a little circle
    there (+ one way, - the other). Kept only where the loop all round that
    circle stays KNOT_NOISE times above floor (the scrambled pictures' own)."""
    ang = np.angle(c)
    a, b, d, e = ang[:-1, :-1], ang[:-1, 1:], ang[1:, 1:], ang[1:, :-1]
    q = np.rint((_wrap(b - a) + _wrap(d - b) + _wrap(e - d) + _wrap(a - e)) / (2 * np.pi)).astype(int)
    ys, xs = np.nonzero(q)
    if not len(xs):
        return np.zeros((0, 3))
    cx, cy, q0 = xs + 0.5, ys + 0.5, q[ys, xs]
    r = KNOT_R if r is None else r
    t = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    px = cx[:, None] + r * np.cos(t)[None, :]
    py = cy[:, None] + r * np.sin(t)[None, :]
    n = c.shape[0]
    ok = (px.min(1) >= 0) & (py.min(1) >= 0) & (px.max(1) < n - 1) & (py.max(1) < n - 1)
    cx, cy, q0, px, py = cx[ok], cy[ok], q0[ok], px[ok], py[ok]
    ok = inside[np.rint(py).astype(int), np.rint(px).astype(int)].all(1)
    cx, cy, q0, px, py = cx[ok], cy[ok], q0[ok], px[ok], py[ok]
    if not len(cx):
        return np.zeros((0, 3))
    ring = _sample(c, px, py)
    strong = np.abs(ring).min(1) > KNOT_NOISE * _sample(floor, px, py).mean(1)
    ra = np.angle(ring)
    steps = _wrap(np.roll(ra, -1, axis=1) - ra)
    turn = np.rint(steps.sum(1) / (2 * np.pi)).astype(int)
    # The colour must run round the circle smoothly: a jump of half a cycle
    # between two neighbouring spots is a still line (one side in step, the
    # other out of step) that the circle crosses, not a turn.
    smooth = np.abs(steps).max(1) < np.pi / 2
    keep = strong & smooth & (turn != 0) & (np.sign(turn) == np.sign(q0))
    out = []
    for p in np.column_stack([cx[keep], cy[keep], turn[keep]]):
        if all(math.hypot(p[0] - o[0], p[1] - o[1]) > r for o in out):
            out.append(p)                # cells side by side reading one point: one point
    return np.array(out, float).reshape(-1, 3)


def _cycle_volume(a, phi, k=CYCLE_SLICES):
    """The pictures a (n x h x w) sorted into k moments of the cycle: each
    moment is the pictures caught near it (von Mises weights on their angle
    phi on the loop), lightly smoothed. k x h x w."""
    th = 2 * np.pi * np.arange(k) / k
    w = np.exp(CYCLE_KAPPA * np.cos(th[:, None] - np.asarray(phi)[None, :]))
    w /= w.sum(1, keepdims=True)
    V = np.tensordot(w.astype(np.float32), np.asarray(a, np.float32), axes=1)
    return np.stack([cv2.GaussianBlur(v, (0, 0), 1.0) for v in V])


def _noise_floor(a, phi, inside, k=CYCLE_SLICES):
    """How much of a spot's wave at one moment is only the camera's noise:
    the pictures' own pixel-to-pixel grain (the spread of a 3x3 Laplacian,
    robustly, 6x the noise for pure grain), shrunk by how many pictures make
    a moment. An h x w array (the same everywhere)."""
    L = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    grain = float(np.median([1.4826 * np.median(np.abs(cv2.filter2D(f, -1, L)[inside])) / 6.0
                             for f in a[::4]]))
    phi = np.asarray(phi)
    th = 2 * np.pi * np.arange(k) / k
    ws = np.exp(CYCLE_KAPPA * np.cos(th[:, None] - phi[None, :]))
    ws /= ws.sum(1, keepdims=True)
    neff = float(np.mean(1.0 / (ws ** 2).sum(1)))
    return np.full(a.shape[1:], grain * math.sqrt(2.0 / neff), np.float32)


def _wave(V):
    """Each spot's brightness round the cycle (V: moments x h x w) as a wave:
    its analytic signal over the moments (the steady part dropped). Complex,
    moments x h x w."""
    K = len(V)
    F = np.fft.fft(V, axis=0)
    g = np.zeros(K)
    g[1:(K + 1) // 2] = 2.0
    if K % 2 == 0:
        g[K // 2] = 1.0
    return np.fft.ifft(F * g[:, None, None], axis=0).astype(np.complex64)


def _moment_knots(W, floor, inside):
    """The knot points of the wave picture at each moment. Rows (x, y, turn)
    per moment, read round a circle of KNOT_R / 2 (the volume is at half size)."""
    return [_knot_points(w, floor, inside, r=KNOT_R / 2) for w in W]


def _braid_read(P):
    """Strands through the moments: P is each moment's knot points, rows
    (x, y, turn). A point joins the point nearest it at the next moment that
    turns the same way, when each is the other's nearest and it is within
    SPOT_STEP. Returns (counts, [(closed
    strand as moments x 2, linked?)]): closed strands go once round the
    cycle and come back to their start; neighbouring closed strands are
    checked for how many times one goes round the other."""
    K = len(P)
    nxt = []
    for j in range(K):
        a, b = P[j], P[(j + 1) % K]
        f = np.full(len(a), -1)
        if len(a) and len(b):
            d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
            d[np.sign(a[:, None, 2]) != np.sign(b[None, :, 2])] = np.inf
            ab, ba = d.argmin(1), d.argmin(0)
            for i in range(len(a)):
                if ba[ab[i]] == i and d[i, ab[i]] <= SPOT_STEP:
                    f[i] = ab[i]
        nxt.append(f)
    has_in = [np.zeros(len(p), bool) for p in P]
    for j in range(K):
        for t in nxt[j]:
            if t >= 0:
                has_in[(j + 1) % K][t] = True
    seen = [np.zeros(len(p), bool) for p in P]
    opened = 0
    for j in range(K):                   # strands with a start: they come and go within the cycle
        for i in range(len(P[j])):
            if has_in[j][i] or seen[j][i]:
                continue
            jj, ii, n = j, i, 0
            while ii >= 0 and not seen[jj][ii]:
                seen[jj][ii] = True
                ii, jj, n = nxt[jj][ii], (jj + 1) % K, n + 1
            opened += n >= 2             # a point seen at one moment only is a flicker
    closed, more = [], 0
    for j in range(K):                   # what is left goes round and round
        for i in range(len(P[j])):
            if seen[j][i]:
                continue
            path, jj, ii = [], j, i
            while not seen[jj][ii]:
                seen[jj][ii] = True
                path.append((jj, P[jj][ii][:2]))
                ii, jj = nxt[jj][ii], (jj + 1) % K
            if len(path) == K:
                pos = np.zeros((K, 2))
                for jj, p in path:
                    pos[jj] = p
                closed.append(pos)
            else:
                more += 1                # round more than once before it closes: points swapping places
    n = len(closed)
    links, linked = [], np.zeros(n, bool)
    if n > 1:
        C = np.array([c.mean(0) for c in closed])
        dc = np.hypot(C[:, None, 0] - C[None, :, 0], C[:, None, 1] - C[None, :, 1])
        np.fill_diagonal(dc, np.inf)
        nb = np.argsort(dc, 1)[:, :KNOT_NEIGHBOURS]
        pairs = {(min(i, int(j)), max(i, int(j))) for i in range(n) for j in nb[i] if np.isfinite(dc[i, j])}
        for i, j in sorted(pairs):
            v = closed[j] - closed[i]
            if np.hypot(v[:, 0], v[:, 1]).min() < SPOT_SEP:
                continue
            ang = np.arctan2(v[:, 1], v[:, 0])
            L = int(np.rint(_wrap(np.roll(ang, -1) - ang).sum() / (2 * np.pi)))
            links.append(L)
            if L:
                linked[i] = linked[j] = True
    return ({"closed": n, "more": more, "open": opened, "pairs": len(links),
             "linked": sum(1 for L in links if L), "plus": sum(1 for L in links if L > 0),
             "minus": sum(1 for L in links if L < 0), "big": sum(1 for L in links if abs(L) > 1)},
            list(zip(closed, linked)))

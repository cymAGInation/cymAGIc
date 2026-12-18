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

The confirmed speed steers the two-edge learner. Saving this file updates a running finder.
"""
import collections
import os
import time

import numpy as np

try:
    import cv2
except Exception:
    cv2 = None

RES = 240         # the dish square kept per frame (the panel is about this size)
SMALL = 72        # the size the loop is found at
WINDOW = 40       # frames looked at together (about 5 s at the rig's 8 fps)
EVERY_S = 1.0     # how often the picture is worked out again, while it is shown
JUDGE_S = 2.0     # how often the half-speed reading is taken
SAY_S = 10.0      # how often it is written to the log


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
        return path

    def _work_out(self):
        n = len(self.frames)
        if n < WINDOW // 2:
            self.rgb, self.share = None, None
            return
        X = np.array([f[1] for f in self.frames])
        X -= X.mean(0)
        U, S, _ = np.linalg.svd(X, full_matrices=False)
        tot = float((S ** 2).sum())
        self.share = float((S[:2] ** 2).sum() / tot) if tot > 0 else 0.0
        # Camera noise alone spreads the change evenly over the components:
        # two of n-1 carry about 2/(n-1). A loop carries far more.
        if self.share < 3 * 2.0 / (n - 1):
            self.rgb, self.c = None, None
            return
        phi = np.arctan2(U[:, 1] * S[1], U[:, 0] * S[0])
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

    def render(self, size):
        """The dish coloured by its cycle, RGB uint8 size x size (dark if no loop yet)."""
        if time.monotonic() - self.made >= EVERY_S:
            self._work_out()
            self.made = time.monotonic()
        img = self.rgb if self.rgb is not None else np.zeros((self.res, self.res, 3), np.uint8)
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)

    def status(self):
        if self.key is None:
            return "Cycle: waiting for the drive"
        if self.share is None:
            return f"Cycle {self.key:g} Hz: gathering pictures ({len(self.frames)} of {WINDOW})"
        if self.rgb is None:
            return f"Cycle {self.key:g} Hz: no loop in the pictures (it carries {self.share:.0%} of the change)"
        sp = (f"\nmoving at {self.speed[3]}  (this drive: {self.speed[6]}, "
              f"{self.speed[7].get('faraday', 0)} half / {self.speed[7].get('drive', 0)} drive)"
              if self.speed is not None and len(self.speed) > 7 else "")
        return f"Cycle {self.key:g} Hz: colour = when it lights up; the loop carries {self.share:.0%} of the change" + sp

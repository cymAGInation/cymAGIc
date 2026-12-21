"""A slow sweep up and back down at one frequency, to measure the threshold.

The question it answers: where does the flat water first give way to a
pattern at this frequency, how does the pattern grow above that point, how
long does the water take to answer at each level, where does it start to
move, and does the pattern survive below its onset on the way back down
(hysteresis)?

It never learns or steers anything else. It owns the drive amplitude while
it runs (the learner is paused through the same path as Manual Hold), and
writes one CSV row per held level plus a [SWEEP] line in the console.

How long it holds is the dish's business, not a timer's. A level counts as
answered when the readings have stopped trending: the last third of the
time since the step agrees with the middle third, within their own noise.
Near the threshold the water is slow, and that shows as a trend that keeps
going, so those holds run long by themselves. The weak spot: just above the
threshold a pattern can sit invisible for a while before it grows, and the
trend test passes it as flat. The way back down covers that, since a formed
pattern decays visibly. A level that never settles is held to MAX_HOLD and
marked unsettled, not judged.

Steps: COARSE while the water reads like the silent dish, FINE once it
responds. Up until the pattern moves (two answered levels with frame motion
above still), then down by FINE steps until two levels read silent again.
"""
import csv
import math
import os
import time

import numpy as np

# "definition": faraday.py's physics reading (the Faraday pattern's share of
# the wave energy against the wall's edge rings), fed by the finder.
READINGS = ("line", "contrast", "web", "motion", "morph", "score", "definition")


class ThresholdSweep:
    MIN_HOLD = 8.0       # s; the shortest hold, so a fast answer is still seen whole
    MAX_HOLD = 180.0     # s; past this a level is marked unsettled and left
    COARSE = 1.05        # x per step while there is no pattern (2% crept up flat water for minutes on 12-04)
    FINE = 1.01          # x per step once it responds
    SILENT_Z = 3.0       # "responds": the line reading this many silent SDs above silent
    STILL_X = 0.08       # frame motion (fraction of contrast) at or below this is still

    def __init__(self, freq, start=0.06, low=None, top=0.6, fine=None, still_x=None,
                 out_dir=None, clock=time.monotonic, verbose=True):
        self.freq = float(freq)
        self.start, self.top = float(start), float(top)
        # low: jump to `start` so the pattern grows at once, then ease down in 2%
        # steps all the way to `low`, whatever the pattern does on the way
        # (2026-12-19: 45.5 Hz on 12-15 was at its best far below where it grew).
        self.low = None if low is None else float(low)
        if self.low is not None and not fine:
            self.FINE = 1.02
        if fine:
            self.FINE = 1.0 + float(fine)
        if still_x:
            self.STILL_X = float(still_x)
        self.clock = clock
        self.verbose = verbose
        self.phase = "SILENT"
        self.amp = 0.0
        self.rows = []
        self.silent = None             # {reading: (mean, sd)}
        self.slowest = 0.0             # longest settle time seen so far, s
        self.moved = 0                 # answered levels in a row that moved
        self.gone = 0                  # answered levels in a row that read silent
        self.onset_up = None
        self._begin_hold(clock())
        self.path = None
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            self.path = os.path.join(out_dir, f"sweep-{self.freq:g}hz-{stamp}.csv")
            with open(self.path, "w", newline="") as f:
                csv.writer(f).writerow(self._header())
        if verbose:
            print(f"  [SWEEP] {self.freq:g} Hz: reading the silent dish, then up from "
                  f"{self.start:.4f} until it moves, then back down"
                  + (f"; rows to {self.path}" if self.path else ""))

    # ── per frame ──
    def feed(self, readings, now=None):
        """One frame of readings (any may be None). Returns the amplitude to
        drive, or None once the sweep is over."""
        if self.phase == "DONE":
            return None
        now = self.clock() if now is None else now
        self._samples.append((now, [readings.get(k) for k in READINGS]))
        held = now - self._t0
        if held >= self.MAX_HOLD:
            self._answer(now, settled=False)
        elif held >= self.MIN_HOLD and self._settled():
            self._answer(now, settled=True)
        return None if self.phase == "DONE" else self.amp

    def stop(self, why="stopped"):
        if self.phase != "DONE":
            self.phase = "DONE"
            if self.verbose:
                print(f"  [SWEEP] {why}")
                self.summary()

    # ── internals ──
    def _begin_hold(self, now):
        self._t0 = now
        self._samples = []

    def _series(self, name):
        i = READINGS.index(name)
        t = np.array([s[0] for s in self._samples], float)
        v = np.array([np.nan if s[1][i] is None else float(s[1][i]) for s in self._samples], float)
        ok = np.isfinite(v)
        return t[ok], v[ok]

    def _settled(self):
        """The pattern reading's last third agrees with its middle third, and
        frame motion's does too: the water has finished answering. The
        pattern reading is the physics definition when there is one: the
        line reading also follows the wall's rings, which build slowly at any
        drive (on 12-04 at 0.060, far below the pattern, it trended for the
        whole 180 s)."""
        lead = "definition" if self._series("definition")[1].size >= 9 else "line"
        for name in (lead, "motion"):
            t, v = self._series(name)
            if v.size < 9:
                return False
            n = v.size // 3
            mid, last = v[n:2 * n], v[2 * n:]
            sem = math.sqrt(mid.var() / mid.size + last.var() / last.size) + 1e-9
            if abs(last.mean() - mid.mean()) / sem > 2.0:
                return False
        return True

    def _tail(self):
        out = {}
        for name in READINGS:
            t, v = self._series(name)
            if v.size:
                tail = v[(2 * v.size) // 3:] if v.size >= 3 else v
                out[name] = (float(tail.mean()), float(tail.std()))
            else:
                out[name] = (None, None)
        return out

    def _responds(self, tail):
        """A pattern is there: with the physics reading, the Faraday pattern
        carries more of the wave energy than the wall's edge rings (one half,
        where the two are equal: not a tuned number, the learner's own mark).
        The line reading alone also rises for the rings, which come at any
        drive: on 12-04 it called the rings at 0.060 a pattern, far below the
        real one (~0.13 at 30 Hz)."""
        d = tail.get("definition", (None, None))[0]
        if d is not None:
            return d >= 0.5
        if self.silent is None:
            return False
        m, sd = self.silent.get("line", (None, None))
        v = tail["line"][0]
        if m is None or v is None:
            return False
        return (v - m) / max(sd or 0.0, 1e-6) >= self.SILENT_Z

    def _answer(self, now, settled):
        held = now - self._t0
        tail = self._tail()
        if settled and self.phase != "SILENT":
            self.slowest = max(self.slowest, held)
        responds = self._responds(tail) if self.phase != "SILENT" else False
        moving = tail["motion"][0] is not None and tail["motion"][0] > self.STILL_X
        self._log(now, held, settled, tail, responds, moving)

        if self.phase == "SILENT":
            # The silent dish: per-frame spread of each reading, the noise
            # every later level is compared against. From the last third of
            # the hold: the Web view is still learning the silent dish at
            # the start of it.
            self.silent = {}
            for name in READINGS:
                t, v = self._series(name)
                v = v[(2 * v.size) // 3:]
                self.silent[name] = (float(v.mean()), float(v.std())) if v.size else (None, None)
            self.phase, self.amp = "UP", self.start
        elif self.phase == "UP":
            if responds and self.onset_up is None:
                self.onset_up = self.amp
            self.moved = self.moved + 1 if (settled and moving) else 0
            if self.moved >= 2 or self.amp * self.FINE > self.top:
                self.phase = "DOWN"
                self.gone = 0
                self.amp = self.amp / self.FINE
            else:
                self.amp *= self.FINE if (responds or self.onset_up is not None) else self.COARSE
        elif self.phase == "DOWN":
            # Gone means flat: no pattern AND not moving. A churning pattern
            # also reads under the physics mark; on 12-04 two moving levels
            # counted as silent and ended the sweep before the way down.
            self.gone = self.gone + 1 if (settled and not responds and not moving) else 0
            if (self.amp / self.FINE < self.low if self.low is not None
                    else self.gone >= 2 or self.amp / self.FINE < self.start):
                self.phase = "DONE"
                self.amp = 0.0
                if self.verbose:
                    print("  [SWEEP] done; tone off")
                    self.summary()
                return
            self.amp /= self.FINE
        self.amp = round(self.amp, 6)
        self._begin_hold(now)

    def _header(self):
        cols = ["phase", "freq", "amp", "held_s", "settled", "responds", "moving", "frames"]
        for name in READINGS:
            cols += [name, f"{name}_sd"]
        return cols

    def _log(self, now, held, settled, tail, responds, moving):
        row = [self.phase, self.freq, self.amp, round(held, 2), settled, responds, moving,
               len(self._samples)]
        for name in READINGS:
            m, sd = tail[name]
            row += [None if m is None else round(m, 6), None if sd is None else round(sd, 6)]
        self.rows.append(row)
        if self.path:
            with open(self.path, "a", newline="") as f:
                csv.writer(f).writerow(row)
        if self.verbose:
            def f(name, pct=False):
                m = tail[name][0]
                return "-" if m is None else (f"{100 * m:.1f}%" if pct else f"{m:.3f}")
            print(f"  [SWEEP] {self.phase:<6} amp={self.amp:.4f}  held {held:5.1f}s"
                  f"{'' if settled else ' UNSETTLED'}  line {f('line')}  contrast {f('contrast')}"
                  f"  web {f('web', True)}  motion {f('motion', True)}  change4s {f('morph', True)}"
                  f"  score {f('score')}" + ("  RESPONDS" if responds else "")
                  + ("  MOVING" if moving else ""))

    def summary_dict(self):
        """The sweep so far as data (rig.py reads it through the remote control)."""
        up = [r for r in self.rows if r[0] == "UP"]
        down = [r for r in self.rows if r[0] == "DOWN"]
        return {"freq": self.freq, "phase": self.phase, "amp": self.amp, "levels": len(self.rows),
                "responds_up": next((r[2] for r in up if r[5]), None),
                "responds_down_to": next((r[2] for r in reversed(down) if r[5]), None),
                "first_moving": next((r[2] for r in up if r[6] and r[4]), None),
                "slowest_s": round(self.slowest, 1), "path": self.path}

    def summary(self):
        up = [r for r in self.rows if r[0] == "UP"]
        down = [r for r in self.rows if r[0] == "DOWN"]
        first_up = next((r[2] for r in up if r[5]), None)
        last_down = next((r[2] for r in reversed(down) if r[5]), None)
        first_move = next((r[2] for r in up if r[6] and r[4]), None)
        print(f"  [SWEEP] {self.freq:g} Hz summary: responds from {first_up} going up, "
              f"still responding down to {last_down}; first moving level {first_move}; "
              f"slowest answer {self.slowest:.0f}s; {len(self.rows)} levels"
              + (f"; {self.path}" if self.path else ""))

"""The 36.9 Hz loop of 2026-12-18, as a pretend dish, for the carrier.

The water: rings until GROWS; there a pattern grows over ~6 answers; it lives
on coming down until DIES; every change of drive stirs it, and the stir calms
over ~3 answers if the drive is left alone. The standing reading is noise
around its mark, as it was on the real lock. This is made up to match one
log, so passing it shows the loop is gone here, not that the dish agrees.

    python3 harness/window_test.py [path/to/nudge_controller.py]
"""
import math, random, runpy, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
ot = runpy.run_path(str(ROOT / "harness" / "overshoot_test.py"), run_name="lib")
VERBOSE = "-v" in sys.argv


class Water:
    def __init__(self, grows, dies, seed, calm=0.045):
        self.grows, self.dies, self.calm = grows, dies, calm
        self.r, self.up, self.size, self.stir, self.amp = random.Random(seed), False, 0.0, 0.0, None

    def answer(self, amp):
        if self.amp is not None and abs(amp - self.amp) > 1e-6:
            self.stir = min(0.35, self.stir + (4.0 * abs(amp - self.amp) / self.amp if self.up else 0.0) + (0.03 if self.up else 0))
        self.amp = amp
        loud = amp >= 1.12 * self.grows            # 0.2786 thrashed at 45%
        if loud:
            self.up, self.size, self.stir = False, 0.0, 0.2
        elif not self.up and amp >= self.grows:
            self.up, self.stir = True, 0.28
        # Below the edge it fades over about three answers, not at once.
        self.low = getattr(self, "low", 0) + 1 if (self.up and amp < self.dies) else 0
        if self.low >= 3:
            self.up, self.size, self.stir = False, 0.0, 0.0
        if self.up:
            self.size += 0.3 * (1.0 - self.size)
        d = (0.24 + 0.50 * self.size if self.up else 0.22) + self.r.uniform(-.03, .03)
        # Restless toward the bottom edge: 36.9 Hz moved more as it was lowered.
        near = max(0.0, 1.0 - max(0.0, amp - self.dies) / (0.5 * (self.grows - self.dies))) if self.up else 0.0
        m = (0.42 if loud else self.calm if self.up else 0.025) + 0.12 * near + self.stir + self.r.uniform(-.01, .01)
        self.stir *= 0.65
        return d, (1.0 if m <= .08 else max(0., 1 - 2.5 * (m - .08))), m


def run(grows, dies, seed, answers=240, calm=0.045):
    c = ot["Carrier"]()
    c.current_amp, c.freq = 0.18, 36.9
    c.amp_min, c.amp_max, c.step_min = 0.06, 0.85, 0.004
    c._fixed_lock, c.verbose, c._nudges, c.faraday = None, VERBOSE, 0, object()
    c._full_at = None; c._low_since, c._low_count = None, 0
    c._stand_base, c._flow_base, c._stand_n = 0.5, 0.004, 2
    c.dishmap = SimpleNamespace(value=lambda: np.ones(1), idx=lambda amp: 0)
    c._apply = lambda amp, now: setattr(c, "target", amp)
    c._count("visit")
    w = Water(grows, dies, seed, calm); deaths, locked, was = 0, 0, False
    for i in range(answers):
        d, s, m = w.answer(c.current_amp)
        deaths += was and not w.up; was = w.up
        c._last_motion_x, c._last_div_flow = m, 0.07 if w.up else 0.007
        c._last_standing = 0.49 + w.r.uniform(-.1, .1)
        c.morph = 0.1 if m < .08 else 0.4
        c._local_carrier_step(i * 5.0, (d, s))
        locked += bool(c._fixed_lock and c._fixed_lock["locked"])
        c.current_amp = c.target
    return deaths, locked / answers, c.current_amp, w.up


ok = True
for name, grows, dies, calm in (("36.9 Hz", .235, .203, .045), ("narrow", .1225, .1188, .045), ("restless", .235, .203, .11)):
    for seed in range(5):
        deaths, locked, amp, up = run(grows, dies, seed, calm=calm)
        good = up and deaths <= 1 and (locked > .6 or calm > .08)
        ok &= good
        print(f"  {name:8s} seed {seed}: died {deaths}x, locked {locked:.0%} of the time, ends at {amp:.4f} pattern {'up' if up else 'GONE'}  {'ok' if good else 'BAD'}")


# 45.6 Hz, 2026-12-19: full but restless at 0.165 (definition 0.9, motion ~18%);
# at 0.1556 it sank over several answers to calm rings (0.5, 6%), which were
# locked. Rings fill in again only near where the pattern first grew.
class Sinks(Water):
    def answer(self, amp):
        if self.amp is not None and abs(amp - self.amp) > 1e-6 and self.up:
            self.stir = min(0.2, self.stir + 0.05)
        self.amp = amp
        if not self.up and amp >= self.grows:
            self.up, self.stir, self.full = True, 0.15, 0.95 if self.bursts else 0.5     # bursts: comes up full, then sinks
        if self.up and amp < self.dies:
            self.up = False
        if self.up:
            aim = 0.5 if amp < self.thins else 0.9 if (amp >= self.fills or self.full > 0.7) else self.full
            self.full += 0.3 * (aim - self.full)
        d = (self.full if self.up else 0.02) + self.r.uniform(-.05, .05)
        m = (0.05 + 0.13 * max(0.0, (self.full - 0.5) / 0.4) if self.up else 0.015) + self.stir + self.r.uniform(-.02, .02)
        self.stir *= 0.7
        return max(d, 0.0), (1.0 if m <= .08 else max(0., 1 - 2.5 * (m - .08))), m


_plain = Water
for thins, fills, bursts in ((.158, .164, 0), (.162, .165, 0), (.150, .163, 0), (.162, .165, 1), (.1668, .168, 1)):
    for seed in range(5):
        class Water(Sinks):
            pass
        Water.thins, Water.fills, Water.bursts, kept = thins, fills, bursts, []
        _a = Water.answer
        def seen(self, amp, _a=_a, kept=kept):
            out = _a(self, amp); kept.append(self.full if self.up else 0.0); return out
        Water.answer = seen
        deaths, locked, amp, up = run(.165, .140, seed)
        tail = sum(kept[-100:]) / 100
        good = tail > 0.75 and deaths <= 1
        ok &= good
        print(f"  sinks below {thins}{' (bursts)' * bursts} seed {seed}: ends at {amp:.4f}, pattern {tail:.2f} full over the last 100 answers  {'ok' if good else 'RINGS'}")
print("WINDOW TEST:", "passed" if ok else "FAILED")
sys.exit(0 if ok else 1)

"""ThresholdSweep against a synthetic Faraday dish; no devices, simulated clock.

The dish: threshold 0.140 going up, the pattern survives down to 0.134
(hysteresis), height ~ sqrt(eps) above it, growth time ~ 1.5 s / eps (slow near
onset), frame motion past 0.165. Checks: it finds the onset within a fine
step, holds longer near onset than far from it, sees the hysteresis on the way
down, stops climbing once it moves, and ends with the tone off.
"""
import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from threshold_sweep import ThresholdSweep

UP, DOWN, MOVES = 0.140, 0.134, 0.165
rng = np.random.default_rng(3)


class Dish:
    def __init__(self):
        self.h = 0.0            # pattern height, 0..
        self.on = False         # pattern established (hysteresis)

    def step(self, amp, dt):
        if amp >= UP:
            self.on = True
        if amp < DOWN:
            self.on = False
        a_c = DOWN if self.on else UP
        eps = (amp - a_c) / a_c
        target = math.sqrt(eps) if eps > 0 else 0.0
        tau = 1.5 / max(abs(eps), 0.02)
        self.h += (target - self.h) * (1 - math.exp(-dt / tau))
        line = 0.8 + 0.05 * rng.normal() + 12.0 * self.h
        motion = (0.02 + (0.10 if amp > MOVES else 0.0)) * (1 + 0.1 * rng.normal())
        return {"line": line, "contrast": 20 + 30 * self.h, "web": 0.1 * self.h,
                "motion": motion, "morph": None, "score": self.h}


t = [0.0]
out = tempfile.mkdtemp()
s = ThresholdSweep(45.0, start=0.10, top=0.5, out_dir=out, clock=lambda: t[0], verbose=False)
dish = Dish()
amp, dt = 0.0, 0.1
while True:
    r = dish.step(amp, dt)
    t[0] += dt
    a = s.feed(r)
    if a is None:
        break
    amp = a
    assert t[0] < 6 * 3600, "sweep never finished"

rows = s.rows
up = [r for r in rows if r[0] == "UP"]
down = [r for r in rows if r[0] == "DOWN"]
first_up = next(r[2] for r in up if r[5])
last_down = next(r[2] for r in reversed(down) if r[5])
top = max(r[2] for r in rows)
print(f"responds from {first_up:.4f} up, down to {last_down:.4f}; top {top:.4f}; "
      f"{len(rows)} levels, {t[0] / 60:.0f} min")
assert UP <= first_up <= UP * 1.02 * 1.01, "onset found within a step"
assert last_down < first_up and last_down >= DOWN, "hysteresis seen on the way down"
assert MOVES < top <= MOVES * 1.01 ** 3, "stops climbing once it moves"
near = max(r[3] for r in up if r[2] >= UP and r[2] < UP * 1.03)
far = min(r[3] for r in up if r[2] < UP * 0.9)
assert near > 2 * far, f"near onset the water is slow; holds {near:.0f}s vs {far:.0f}s"
assert s.phase == "DONE" and s.amp == 0.0
assert os.path.exists(s.path) and sum(1 for _ in open(s.path)) == len(rows) + 1
print("Threshold sweep checks passed")

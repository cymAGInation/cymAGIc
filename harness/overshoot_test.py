"""The carrier against water that remembers being shaken too hard.

The 30 Hz run of 2026-11-24 (memory: overshoot-loses-pattern-hysteresis):
a still, formed pattern at 0.230; motion from 0.246; on the way down the
water kept moving (12 -> 28%) and the carrier slid to the floor, parking on
a travelling pattern. Two waters reproduce the two ways that can happen:

  streaming  the good pattern is still there after the overshoot, but the
             flow the big drive set going takes h^2/nu ~ 25 s to die away
             (5 mm of water), so it reads as moving for a while wherever
             the drive goes.
  switched   a moving pattern took over (as in law_finder's sweep: once
             the 12-lobe took over it held on all the way down) and stays
             down to where the water dies; the good one comes back only if
             the water goes flat and it grows again from below.

The real _local_carrier_step / _keep_fixed_pattern run on each answer (one
answer = 5 s of water), exactly as the finder calls them.

    python3 harness/overshoot_test.py [path/to/nudge_controller.py]
"""
import ast
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "nudge_controller.py"
tree = ast.parse(SRC.read_text())
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "NeuralNudger")
WANT = ("_window_step", "_sunk", "_faded", "_unclear", "_ease_due", "_most_even", "_mandala_step", "_edges_step", "_local_carrier_step", "_keep_fixed_pattern", "_churn", "_churn_steady", "_churn_now", "_formed_mark", "_at_edge",
        "_return_to_still", "_note_still", "_count", "tally_text")
methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in WANT]
consts = [n for n in cls.body if isinstance(n, ast.Assign)]
ns = {"np": np, "math": math}
exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(
    name="Carrier", bases=[], keywords=[], body=consts + methods, decorator_list=[])], type_ignores=[])),
    "<carrier>", "exec"), ns)
Carrier = ns["Carrier"]

ONSET, DIES, MOVES = 0.200, 0.190, 0.246      # 11-24, 30 Hz
TAU = 25.0                                     # the flow's decay, s
DT = 5.0                                       # one answer


class Water:
    def __init__(self, kind):
        self.kind, self.state, self.stream = kind, "flat", 0.0

    def answer(self, amp):
        """Advance one answer at `amp`; return (definition, stillness, motion)."""
        self.stream *= math.exp(-DT / TAU)
        if amp >= MOVES:
            self.state = "moving"
            self.stream = 0.30
        elif self.state == "flat" and amp >= ONSET:
            self.state = "good"
        elif amp < DIES:
            self.state, self.stream = "flat", 0.0
        elif self.state == "moving" and self.kind == "streaming":
            self.state = "good"            # the pattern is the good one; only the flow lingers
        if self.state == "flat":
            return 0.25, 1.0, 0.01 + self.stream
        if self.state == "good":
            m = 0.02 + self.stream
            return 0.52 + 0.4 * (amp - ONSET), (1.0 if m <= 0.08 else 0.3), m
        m = 0.12 + self.stream              # travelling: never still, def reads higher
        return 0.60, 0.3, m


def run(kind, answers=80, start=0.17):
    c = Carrier()
    c.current_amp = start
    c.freq = 30.0
    c.amp_min, c.amp_max, c.step_min = 0.06, 0.85, 0.004
    c._fixed_lock = None
    c.verbose = False
    c._nudges = 0
    c.faraday = object()                    # the physics definition is wired in
    c._lowered_from = c._floor_at = c._full_at = None
    c._low_since, c._low_count = None, 0
    c.dishmap = SimpleNamespace(value=lambda: np.ones(1), idx=lambda amp: 0)
    c._apply = lambda amp, now: setattr(c, "target", amp)
    water = Water(kind)
    if hasattr(c, "_count"):
        c._count("visit")                   # as the finder does after the silent look
    trail, locked_at, overshoots = [], None, 0
    for i in range(answers):
        d, s, m = water.answer(c.current_amp)
        c._last_motion_x = m
        if c.current_amp >= MOVES:
            overshoots += 1
        c._local_carrier_step(i * DT, (d, s))
        trail.append((round(c.current_amp, 4), water.state[0], round(m, 2)))
        if c._fixed_lock and c._fixed_lock.get("locked") and locked_at is None:
            locked_at = (i, c.current_amp)
        c.current_amp = c.target
    return trail, locked_at, water.state, overshoots, (c.tally_text() if hasattr(c, "tally_text") else None)


if __name__ == "__main__":
    ok = True
    for kind in ("streaming", "switched"):
        trail, locked_at, state, over, tally = run(kind)
        print(f"\n{kind}: amp, water state (f flat, g good, m moving), motion, one per answer:")
        for i in range(0, len(trail), 8):
            print("   " + "  ".join(f"{a:.3f}{st}{mo:.2f}" for a, st, mo in trail[i:i + 8]))
        held = locked_at is not None and state == "good" and trail[-1][0] < MOVES
        print(f"   -> {'LOCKED on the good pattern at %.4f (answer %d)' % (locked_at[1], locked_at[0]) if held else 'NO LOCK on the good pattern'}"
              f"; ends {state} at {trail[-1][0]:.4f}; answers spent at or above the motion point: {over}")
        if tally is not None:
            print("   " + tally)
            want = "locked 1 of 1 visits, formed 1, overshot 1 (back 1)"
            # Since 2026-12-18 it may also lock where the pattern grew and
            # never overshoot at all, which is better.
            if want not in tally and "locked 1 of 1 visits, formed 1  " not in tally:
                print(f"   TALLY WRONG: expected '{want}'")
                ok = False
        ok &= held
    print("\nOVERSHOOT TEST:", "passed" if ok else "FAILED")
    sys.exit(0 if ok else 1)

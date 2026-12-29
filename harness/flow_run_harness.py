import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
"""The flow check through the build's REAL run(): Tk Display (withdrawn),
TDA, scorer, the motion reading, DishFlow, NeuralNudger's teacher.

  python3 harness/flow_run_harness.py [secs] [standing|precess|breakup] [on|off] [past amp]

The fake dish is real_run_harness's lattice (a resonance hump at amp 0.30),
strobed between its half-cycles like a standing wave filmed off-rate.
`precess`: past the amp (default 0.36) the lattice also turns at 0.12
rad/s -- slow enough that the frame-to-frame change stays small.
`breakup`: past the amp its cells flare and die at random, a little off
their sites -- the dotted line. `off` unticks the Flow check box, to compare.
"""
import math
import os
import sys
import threading
import time

import numpy as np
import tkinter as tk

RUN_SECS = float(sys.argv[1]) if len(sys.argv) > 1 else 150.0
MODE = sys.argv[2] if len(sys.argv) > 2 else "standing"
CHECK = (sys.argv[3] if len(sys.argv) > 3 else "on") == "on"
A_RES = 0.30
A_TRAVEL = float(sys.argv[4]) if len(sys.argv) > 4 else 0.36   # precess past this amp

_orig_init = tk.Tk.__init__
def _init(self, *a, **k):
    _orig_init(self, *a, **k); self.withdraw()
tk.Tk.__init__ = _init

sys.path.insert(0, (ROOT + "/build"))
sys.path.insert(0, (ROOT + ""))
import cv2
import cymatic_resonance_finder_hypergraph as hg


class FakeDriver:
    amp = 0.0; freq = 60.0; log = []
    def __init__(self, freq=120.0, amp=0.0, **k): FakeDriver.freq = freq; FakeDriver.amp = amp
    def start(self): pass
    def stop(self): pass
    def set_amp(self, a): FakeDriver.amp = float(a); FakeDriver.log.append((time.time(), float(a)))
    def set_freq(self, f): FakeDriver.freq = float(f)
    def set_partials(self, p): pass
    @property
    def partial_freqs(self): return [FakeDriver.freq]
hg.SineDriver = FakeDriver


class FakeCapture:
    def __init__(self, *a, **k):
        self.r = 0.05; self.t0 = time.time(); self.last = time.time()
        self.theta = 0.0
        self.rng = np.random.default_rng(0)
        H, W = 480, 640
        yy, xx = np.mgrid[0:H, 0:W]
        pts = [(cx, cy) for cy in range(80, 420, 48) for cx in range(120, 540, 52)]
        lat = np.zeros((H, W))
        for cx, cy in pts:
            lat += np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 9.0 ** 2)))
        self.lattice = (lat / lat.max()).astype(np.float32)
        self.dish = ((xx - W / 2) ** 2 + (yy - H / 2) ** 2) < 200 ** 2
        # the dotted line: half the cells flaring, a little off their sites,
        # a different half every frame
        self.dotted = []
        if MODE == "breakup":
            rng = np.random.default_rng(7)
            for _ in range(8):
                d = np.zeros((H, W))
                for cx, cy in pts:
                    if rng.random() < 0.5:
                        jx, jy = rng.normal(0, 6, 2)
                        d += rng.uniform(0.5, 1.0) * np.exp(
                            -(((xx - cx - jx) ** 2 + (yy - cy - jy) ** 2) / (2 * 7.0 ** 2)))
                self.dotted.append((d / d.max()).astype(np.float32))
    def isOpened(self): return True
    def set(self, *a): pass
    def release(self): pass
    def level(self, amp):
        if amp < 0.15: return 0.05 + 0.15 * amp / 0.15
        if amp > A_RES + 0.16: return 0.10
        return 0.15 + 0.85 * math.exp(-((amp - A_RES) / 0.06) ** 2)
    def read(self):
        now = time.time(); dt = now - self.last; self.last = now
        broken = MODE == "breakup" and FakeDriver.amp > A_TRAVEL
        # past its edge the break-up stays bright: plenty for the topology
        tgt = max(self.level(FakeDriver.amp), 0.7) if broken else self.level(FakeDriver.amp)
        self.r += (tgt - self.r) * min(1.0, dt / 1.5)
        if MODE == "precess" and FakeDriver.amp > A_TRAVEL:
            self.theta += 0.12 * dt
        lat = self.dotted[self.rng.integers(len(self.dotted))] if broken else self.lattice
        if self.theta:
            m = cv2.getRotationMatrix2D((320, 240), math.degrees(self.theta), 1.0)
            lat = cv2.warpAffine(lat, m, (640, 480), borderMode=cv2.BORDER_REFLECT)
        # the standing wave's two half-cycles, caught at a slowly beating phase
        s = math.cos(2 * math.pi * 1.3 * (now - self.t0))
        img = 90 + 120 * self.r * (0.35 + 0.65 * abs(s)) * (lat if s >= 0 else (lat.mean() * 2 - lat))
        img = img + self.rng.normal(0, 6 + 25 * (1 - self.r), img.shape)
        img = np.where(self.dish, img, 40)
        return True, cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
cv2.VideoCapture = FakeCapture


def stopper():
    time.sleep(RUN_SECS)
    try: hg._display_ref._alive = False
    except Exception: pass
threading.Thread(target=stopper, daemon=True).start()

_orig_display = hg.Display
class DisplayHook(_orig_display):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); hg._display_ref = self
        if not CHECK:
            self.root.after(500, lambda: self.flow_check.set(False))
hg.Display = DisplayHook

T = (ROOT + f"/harness/tmp/flow_{MODE}_{'on' if CHECK else 'off'}")
# The finder defaults these to the rig's own files in ~/Downloads (the learned
# policy, prefs, geometry log, morph codex, note dials): throwaway ones here,
# gone before and after the run, so a harness never reads or trains the rig's.
POLICY, PREFS = T + "_policy.npz", T + "_prefs.json"
GEOMETRY, MORPH = T + "_geometry.csv", T + "_morph_codex.json"
DIALS = T + "_dials.json"
THROWAWAY = (POLICY, PREFS, GEOMETRY, MORPH, DIALS)
def clear_throwaway():
    for p in THROWAWAY:
        try: os.remove(p)
        except FileNotFoundError: pass
hg.PREFS_PATH = PREFS
sys.argv = ["x", "--nudge", "--freq", "60", "--cam", "0", "--control-port", "0",
            "--body", T + "_body.json", "--amp-codex", T + "_codex.json",
            "--dish-map", T + "_map.json", "--midi-log", T + "_notes.csv",
            "--midi-mode", "harmony", "--map", T + "_map.jsonl",
            "--locks", T + "_locks.csv", "--profile", T + "_profile.json",
            "--log-curve", T + "_curve.csv",
            "--policy", POLICY, "--geometry-log", GEOMETRY, "--codex-file", MORPH,
            "--note-dials", DIALS]
clear_throwaway()
try:
    sys.argv.extend(["--barcode-log", ""])  # synthetic runs must not enter real history
    hg.main()
finally:
    clear_throwaway()
amps = [a for _, a in FakeDriver.log]
tail = amps[len(amps) * 2 // 3:] or amps
print(f"\nHARNESS {MODE} check={'on' if CHECK else 'off'}: {len(amps)} set_amp calls; "
      f"final amp {amps[-1]:.4f}; last third mean {np.mean(tail):.4f} "
      f"(peak {A_RES}{', travels past ' + str(A_TRAVEL) if MODE == 'precess' else ''})")

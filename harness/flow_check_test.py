#!/usr/bin/env python3
"""The flow check through the real classes: the build's DishFlow on 96-px
dish crops, NeuralNudger._flow_verdict on what it sends.

  standing    a lattice strobing between its two half-cycles, plus noise
              -> standing (the wave oscillating in place must never be vetoed)
  travelling  the same lattice precessing at 0.15 rad/s -> TRAVEL
  precess     a steady lattice precessing at 0.15 rad/s, no strobe
              -> TRAVEL, while the frame-to-frame change stays at a few
                 percent: the false positive the motion reading cannot see
  creep       a frozen lattice under slowly brightening light, drifting
              0.01 px a frame -> standing (too little travel to veto)
  churn       a lattice whose cells jump at random every frame
              -> breaking up (incoherent, but the skeleton itself moves)
  breakup     dots flaring and dying on the lattice's sites
              -> breaking up: the "dotted line" past the good range, which
                 the frame change reads under its 40% moving mark
"""
import math
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "build"))
sys.path.insert(0, ROOT)
import cv2  # noqa: E402
import cymatic_resonance_finder_hypergraph as hg  # noqa: E402
from nudge_controller import NeuralNudger  # noqa: E402

N = 96
FPS = 30.0
FRAMES = 60          # about one answer's tail at 30 fps
rng = np.random.default_rng(3)
yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
C = (N - 1) / 2


def lattice(theta=0.0, dx=0.0, jitter=None, amps=None):
    img = np.zeros((N, N), np.float32)
    k = 0
    for gy in range(-5, 6):
        for gx in range(-5, 6):
            px = gx * 9.0 + (gy % 2) * 4.5
            py = gy * 7.8
            if jitter is not None:
                px += jitter[k, 0]; py += jitter[k, 1]
            a = 1.0 if amps is None else amps[k]
            k += 1
            x = C + px * math.cos(theta) - py * math.sin(theta) + dx
            y = C + px * math.sin(theta) + py * math.cos(theta)
            img += a * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 2.2 ** 2))
    return img / max(img.max(), 1e-6)


def crop(img):
    g = np.clip(img, 0, 255).astype(np.uint8)
    m = hg.make_mask(N, N, int(N / 2), int(N / 2), int(N / 2))
    g[~m] = int(g[m].mean())
    return g


def frames(kind):
    for t in range(FRAMES + 1):
        if kind == "standing":
            base = lattice()
            s = rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.0)     # strobed half-cycle
            img = 128 + 70 * s * (base - base.mean())
        elif kind == "travelling":
            base = lattice(theta=0.15 * t / FPS)
            s = rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.0)
            img = 128 + 70 * s * (base - base.mean())
        elif kind == "precess":
            img = 100 + 80 * lattice(theta=0.15 * t / FPS)
        elif kind == "creep":
            img = 100 + 0.3 * t + 80 * lattice(dx=0.01 * t)
        elif kind == "breakup":
            # dots flaring and dying at random on the lattice's sites, a
            # little off them: the "dotted line" past the good range
            img = 100 + 80 * lattice(jitter=rng.normal(0, 0.8, (121, 2)),
                                     amps=(rng.random(121) < 0.5) * rng.uniform(0.5, 1.0, 121))
        else:  # churn
            img = 100 + 80 * lattice(jitter=rng.normal(0, 1.5, (121, 2)))
        yield crop(img + rng.normal(0, 4, img.shape))


def motion_fraction(prev, cur):
    a = cv2.GaussianBlur(prev.astype(np.float32), (0, 0), 2.0)
    b = cv2.GaussianBlur(cur.astype(np.float32), (0, 0), 2.0)
    return float(np.mean(np.abs((b - b.mean()) - (a - a.mean()))) / max(b.std(), 4.0))


def verdict(kind, motion_x):
    df = hg.DishFlow()
    nn = NeuralNudger.__new__(NeuralNudger)     # only the flow parts are used
    nn._flow = []
    nn.FLOW_BREAKUP_JUDGES = True               # the detector itself, on clean fakes
    prev, mots = None, []
    for c in frames(kind):
        out = df.step(c)
        if out is not None:
            nn.sense_flow(*out)
        if prev is not None:
            mots.append(motion_fraction(prev, c))
        prev = c
    return nn._flow_verdict(FRAMES, motion_x), float(np.median(mots))


def main():
    fails = 0
    # (what the flow should call it, the finder's motion reading to judge
    # with). The standing wave gets 30% -- shimmer the frame change might
    # well report -- so the break-up reading is switched on and must still
    # call it standing. Precess and creep get 5%: the frame change calls
    # both still.
    want = {"standing": ("standing", 0.30), "travelling": ("travelling", 0.30),
            "precess": ("travelling", 0.05), "creep": ("standing", 0.05),
            "churn": ("breaking up", 0.60), "breakup": ("breaking up", 0.30)}
    for kind, (expect, mx) in want.items():
        (coh, px, still, stand, why), mot = verdict(kind, mx)
        ok = why == expect
        fails += 0 if ok else 1
        print(f"  {'ok  ' if ok else 'FAIL'} {kind:<10} coherence {coh:.2f}  travel {px:4.1f}px  "
              f"skeleton {stand:.2f}px/f  "
              f"flow stillness {still:.2f}  -> {why}"
              f"   (frame change {mot * 100:.0f}%, judged at {mx * 100:.0f}%)")
    print("all ok" if fails == 0 else f"{fails} failed")
    return fails


if __name__ == "__main__":
    sys.exit(1 if main() else 0)

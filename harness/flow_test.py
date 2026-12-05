#!/usr/bin/env python3
"""Synthetic dishes with known motion, run through flow_view.FlowReader.

  turn        texture rotating at a known rate      → spin matches, coherence high
  swell       texture slowly scaling up             → breathe > 0, spin ≈ 0
  shimmer     two caustic phases strobing at random → coherence low, spin ≈ 0
  turn+shim   rotation under the strobe             → spin still found
  vortex      inner disc ccw, outer ring cw         → curl sign flips with radius
"""

import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from flow_view import FlowReader  # noqa: E402

S = 256
FPS = 30.0
rng = np.random.default_rng(0)


def texture(seed):
    r = np.random.default_rng(seed)
    t = r.random((S, S)).astype(np.float32)
    t = cv2.GaussianBlur(t, (0, 0), 3)
    t = (t - t.min()) / (t.max() - t.min())
    return t


A, B = texture(1), texture(2)


def rotate(img, deg, scale=1.0):
    m = cv2.getRotationMatrix2D(((S - 1) / 2, (S - 1) / 2), deg, scale)  # +deg = ccw on screen
    return cv2.warpAffine(img, m, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def u8(img):
    return np.clip(img * 255, 0, 255).astype(np.uint8)


def run(frames, window=1.0):
    fr = FlowReader(size=S, window_s=window)
    out = None
    for f in frames:
        s = fr.update(f, 1 / FPS)
        out = s or out
    return out, fr


def turn(omega, shimmer=0.0, n=90):
    for k in range(n):
        deg = math.degrees(omega * k / FPS)
        base = rotate(A, deg)
        if shimmer:
            mix = rng.random()
            other = rotate(B, deg)
            base = (1 - shimmer) * base + shimmer * (mix * base + (1 - mix) * other)
        yield u8(base)


def swell(rate, n=60):
    for k in range(n):
        yield u8(rotate(A, 0, math.exp(rate * k / FPS)))


def shimmer(n=90):
    for _ in range(n):
        m = rng.random()
        yield u8(m * A + (1 - m) * B)


def vortex(w_in, w_out, n=90):
    yy, xx = np.mgrid[0:S, 0:S]
    rr = np.hypot(xx - (S - 1) / 2, yy - (S - 1) / 2) / (S / 2)
    inner = rr < 0.5
    for k in range(n):
        a = rotate(A, math.degrees(w_in * k / FPS))
        b = rotate(A, math.degrees(w_out * k / FPS))
        yield u8(np.where(inner, a, b))


def main():
    fails = 0

    def check(name, cond, detail):
        nonlocal fails
        print(f"  {'ok  ' if cond else 'FAIL'} {name}: {detail}")
        fails += 0 if cond else 1

    w = 0.6  # rad/s, about 5.7 rpm
    s, _ = run(turn(w))
    print("turn ccw 0.6 rad/s")
    check("spin", abs(s["spin"] - w) < 0.1 * w, f"{s['spin']:+.3f}")
    check("coherence high", s["coherence"] > 0.8, f"{s['coherence']:.2f}")

    s, _ = run(turn(-w))
    print("turn cw 0.6 rad/s")
    check("spin sign", abs(s["spin"] + w) < 0.1 * w, f"{s['spin']:+.3f}")

    k = 0.15
    s, _ = run(swell(k))
    print("swell 0.15 /s")
    check("breathe", abs(s["breathe"] - k) < 0.25 * k, f"{s['breathe']:+.3f}")
    check("no spin", abs(s["spin"]) < 0.03, f"{s['spin']:+.3f}")

    s, _ = run(shimmer())
    print("pure shimmer")
    check("coherence low", s["coherence"] < 0.4, f"{s['coherence']:.2f}  (speed {s['speed']:.3f})")
    check("no spin", abs(s["spin"]) < 0.1, f"{s['spin']:+.3f}")

    s, _ = run(turn(w, shimmer=0.5))
    print("turn 0.6 rad/s under shimmer")
    check("spin survives", abs(s["spin"] - w) < 0.25 * w, f"{s['spin']:+.3f} (instant {s['spin_now']:+.3f})")
    print(f"       coherence {s['coherence']:.2f}")

    s, fr = run(vortex(0.8, -0.8))
    print("inner ccw / outer cw")
    inner = fr.mask & (fr.r > 0.1) & (fr.r < 0.4)
    outer = fr.mask & (fr.r > 0.6) & (fr.r < 0.9)
    ci, co = float(np.median(fr.curl[inner])), float(np.median(fr.curl[outer]))
    check("curl inner > 0", ci > 0, f"{ci:+.3f}  (rigid ccw 0.8 → 1.6)")
    check("curl outer < 0", co < 0, f"{co:+.3f}")

    print("all ok" if fails == 0 else f"{fails} failed")
    return fails


if __name__ == "__main__":
    sys.exit(1 if main() else 0)

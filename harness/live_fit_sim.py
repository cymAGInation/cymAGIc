"""The live fitter on simulated water, where the true water is known.

cymatic_sim grows a pattern from flat water (silent first, then the drive
at a multiple of its onset); every camera frame goes to live_fit.LiveFit as
the finder would hand it over. Prints, as it goes, what the fitter holds
against what the physics made.

    python3 harness/live_fit_sim.py [--hz 30] [--drive 1.3] [--seconds 60] [--save out.png]
"""
import argparse
import math
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import cymatic_sim as sim  # noqa: E402
import live_fit  # noqa: E402


def truth(dish):
    """Each Faraday shape's swing (top) and angle, strongest first."""
    env = np.sqrt(dish.q ** 2 + (dish.v / dish.w) ** 2)
    by = {}
    for i, (m, n, k, o, kind) in enumerate(dish.modes):
        if kind == "faraday":
            by.setdefault((m, n), [0.0, 0.0, 0.0, 0.0])
            by[(m, n)][o] = env[i]
            by[(m, n)][2 + o] = dish.q[i]
    out = []
    for (m, n), (ec, es, qc, qs) in by.items():
        A = math.hypot(ec, es)
        big = (qc, qs) if math.hypot(qc, qs) > 0.5 * A else (ec * np.sign(qc or 1), es * np.sign(qs or 1))
        ang = math.degrees(math.atan2(big[1], big[0]) / m) % (180.0 / m) if m else 0.0
        out.append((m, n, A, ang))
    return sorted(out, key=lambda s: -s[2])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--hz", type=float, default=30.0)
    ap.add_argument("--drive", type=float, default=1.3)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--fps", type=float, default=29.97)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", default=None)
    a = ap.parse_args(argv)

    lamp = sim.Lamp()
    dish = sim.Dish(a.hz, seed=a.seed)
    cam = sim.Camera(lamp)
    fit = live_fit.LiveFit(dish_mm=2 * dish.radius, depth_mm=dish.depth)
    fit.WATER = dish.radius / dish.extent          # the sim's picture covers 1.12 x the radius
    t = 0.0
    flat = cam.flat(dish)
    while fit.lamp is None and t < 10.0:           # the silent dish
        fit.update(flat, a.hz, 0.0, t)
        t += 1.0 / a.fps
    print("lamp:", fit.status())
    dish.drive_g = a.drive * dish.onset_g()
    dt = 1.0 / a.fps
    next_print, spent, frames = 0.0, 0.0, 0
    while dish.t < a.seconds:
        pic = cam.expose(dish)
        dish.advance(max(0.0, dt - cam.exposure_ms / 1000.0))
        t0 = time.perf_counter()
        L = fit.update(cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY), a.hz, 0.2, t + dish.t)
        spent += time.perf_counter() - t0
        frames += 1
        if dish.t >= next_print and L is not None:
            next_print += 2.0
            tr = truth(dish)
            true_txt = ", ".join(f"({m},{n}) {A * 1000:.0f}um {ang:.0f}°" for m, n, A, ang in tr[:2])
            held = ", ".join(f"({m},{n}) {A * 1000:.0f}um {ang:.0f}°" for m, n, A, ang, k, sh in L["held"][:2])
            print(f"{dish.t:5.1f}s  {'LOCK' if L['locked'] else 'look'}  match {L['match']:.2f} flat {L['flat']:.2f}"
                  f"  | true {true_txt}  | held {held or '-'}  ({1000 * spent / max(frames, 1):.0f} ms/frame)")
    L = fit.latest
    print("equation:", fit.equation())
    if a.save and L is not None:
        S = fit.SHOW
        both = np.hstack([L["camera"], L["redraw"]])
        cv2.imwrite(a.save, cv2.resize(both, (4 * S, 2 * S), interpolation=cv2.INTER_NEAREST))
        print("saved", a.save)


if __name__ == "__main__":
    main()

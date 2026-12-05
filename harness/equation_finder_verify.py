"""Verify equation_finder.py on cymatics whose true equation is known.

cymatic_sim.py makes the water from the physics and photographs it with the
rig's lamp; the finder sees only the pictures (a burst of six frames) and
writes an equation. Here the written equation is compared with the true one.
Same settings at every frequency, so nothing passes by being tuned to one.

  right shape     it names the shape (m, n) the water is really in
  right angle     turned within a twelfth of the shape's own repeat
  right height    the water it describes, instant by instant through every
                  exposure, within 35% of the true water (RMS)
  stands out      it beats the same pictures scrambled, and flat water
  lamp swap       a different lamp (the LED ring turned 7°, every third LED
                  dark) on the same water gives the same equation
  flat water      below the onset it says no shape stands out

Run:  python3 harness/equation_finder_verify.py [frequencies...]
"""
import copy
import math
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cymatic_sim as sim  # noqa: E402
import equation_finder as ef  # noqa: E402


def other_lamp(lamp, turn_deg=7.0):
    """The same rig with a different lamp: the LED ring turned and every
    third LED switched off."""
    L = copy.copy(lamp)
    c = (float(lamp.lamp_centre[0]), float(lamp.lamp_centre[1]))
    M = cv2.getRotationMatrix2D(c, turn_deg, 1.0)
    size = (lamp.light.shape[1], lamp.light.shape[0])
    light = cv2.warpAffine(lamp.light, M, size)
    clipped = cv2.warpAffine(lamp.clipped, M, size)
    # Switch off every third LED (by angle around the ring).
    yy, xx = np.mgrid[:light.shape[0], :light.shape[1]]
    ang = (np.degrees(np.arctan2(yy - c[1], xx - c[0])) + 360) % 360
    off = ((ang // (360 / 27.0)).astype(int) % 3) == 0
    light[off] = 0
    clipped[off] = 0
    L.light, L.clipped = light, clipped
    return L


def angle_gap(m, a, b):
    if not m:
        return 0.0
    period = 2 * math.pi / m
    d = (a - b) % (period / 2)          # a shape upside down = turned half a repeat
    return math.degrees(min(d, period / 2 - d))


def check(hz, rows, drive=1.5, seed=0):
    row = lambda name, ok, text: rows.append((hz, name, ok, text))
    lamp = sim.Lamp()
    t0 = time.time()
    dish = sim.Dish(hz, seed=seed)
    dish.drive_g = drive * dish.onset_g()
    dish.advance(40.0)
    twin = copy.deepcopy(dish)                  # the same water, for the other lamp
    pics, tr = ef.burst_with_truth(dish, sim.Camera(lamp))
    eq, rep = ef.Finder(lamp, hz).find(pics, ef.SPREAD)
    err, ang = ef.water_error(eq, tr)
    m = tr["m"]
    tol = 360.0 / max(m, 1) / 12.0
    found = eq.faraday[0][:2] if eq.faraday else None
    row("right shape", found == (m, tr["n"]),
        f"true ({m},{tr['n']}), found {found if found else 'nothing'}")
    row("right angle", bool(eq.faraday) and ang <= tol,
        f"off by {ang:.1f}° (allowed {tol:.1f}°)")
    row("right height", bool(eq.faraday) and err <= 0.35,
        f"water off by {err:.0%} RMS through the exposures (true swing {tr['swing'] * 1000:.0f} µm, "
        f"found {eq.faraday[0][3] * 1000 if eq.faraday else 0:.0f} µm)")
    row("stands out", rep["stands_out"] >= 0.15,
        f"redraw {eq.score:.2f}; scrambled {rep['scrambled']:.2f}, flat water {rep['flat']:.2f}")

    lamp2 = other_lamp(lamp)
    pics2, _ = ef.burst_with_truth(twin, sim.Camera(lamp2))
    eq2, _ = ef.Finder(lamp2, hz).find(pics2, ef.SPREAD)
    same_shape = bool(eq.faraday and eq2.faraday) and eq.faraday[0][:2] == eq2.faraday[0][:2]
    gap = angle_gap(m, eq.faraday[0][4], eq2.faraday[0][4]) if same_shape else 180.0
    h1 = eq.faraday_height(tr["times"]) if eq.faraday else 0
    h2 = eq2.faraday_height(tr["times"]) if eq2.faraday else 0
    scale = max(float(np.sqrt(np.mean(np.square(h1)))), 1e-9)
    hdiff = min(float(np.sqrt(np.mean((h1 - s * h2) ** 2))) for s in (1, -1)) / scale
    row("lamp swap", same_shape and gap <= tol and hdiff <= 0.35,
        f"other lamp found {eq2.plain()}; angle gap {gap:.1f}°, water differs {hdiff:.0%}")

    flat = sim.Dish(hz, seed=seed + 1)
    flat.drive_g = 0.85 * flat.onset_g()
    flat.advance(20.0)
    pics3, _ = ef.burst_with_truth(flat, sim.Camera(lamp))
    eq3, rep3 = ef.Finder(lamp, hz).find(pics3, ef.SPREAD)
    row("flat water", not eq3.faraday,
        f"0.85 x onset: '{eq3.plain()}' (stands out by {rep3['stands_out']:.2f})")
    print(f"  {hz:g} Hz checked in {time.time() - t0:.0f} s", flush=True)


def main(argv):
    freqs = [float(x) for x in argv] or [30.0, 45.0, 60.0, 75.0]
    rows = []
    for hz in freqs:
        check(hz, rows)
    width = max(len(r[1]) for r in rows)
    print()
    for hz, name, ok, text in rows:
        print(f"{'PASS' if ok else 'FAIL'}  {hz:>4.0f} Hz  {name:<{width}}  {text}")
    failed = sum(not r[2] for r in rows)
    print(f"\n{len(rows) - failed} of {len(rows)} checks pass")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

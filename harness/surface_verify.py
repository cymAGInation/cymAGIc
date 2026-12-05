"""surface.py against the sim, where the water's true height is known.

Sim pictures of a 73 mm dish lit by Jeff's measured lamp, floor from his
silent photo (cymatic_sim draws the floor shifted by h (1 - 1/n) slope, the
law surface.py inverts). For each picture: the height map surface.py reads
against the sim's own, and the shapes it names against the sim's.

    python3 harness/surface_verify.py [hz ...]      (default 30 45)
Writes harness/tmp/surface_verify.png (truth | read | the camera's picture).
"""
import math
import os
import sys
import time

import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import cymatic_sim as sim
import surface

R_MM, DEPTH, GRID = 36.5, 5.0, 640
DRIVE = float(os.environ.get("DRIVE", "1.6"))
HZ = [float(a) for a in sys.argv[1:]] or [30.0, 45.0]
OUT = os.path.join(ROOT, "harness", "tmp")
os.makedirs(OUT, exist_ok=True)


def crop_of(pic):
    """The camera picture as the finder hands it over: grey, square, centred
    on the mask (the water is 0.9 of the mask)."""
    g = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)
    n = g.shape[0]
    half = int(round((n / 2.0) * (1.0 / 0.9) / 1.12))     # the sim's picture spans 1.12 R
    c = n // 2
    return g[c - half:c + half, c - half:c + half]


def truth_shapes(dish):
    by = {}
    for i, (m, nn, k, o, kind) in enumerate(dish.modes):
        if kind == "faraday":
            by.setdefault((m, nn), [0.0, 0.0])[o] = float(dish.q[i])
    out = []
    for (m, nn), (c, s) in by.items():
        out.append((m, nn, math.hypot(c, s), math.degrees(math.atan2(s, c) / m) if m else 0.0))
    return sorted(out, key=lambda x: -x[2])


def main():
    # PHOTO: a picture of the silent dish to take the lamp and floor from
    # (default the 11-24 photo, printed lines; a snapshot of the 73 mm dish
    # has its real flecks)
    lamp = sim.Lamp(os.environ.get("PHOTO", sim.SILENT_PHOTO), R_MM)
    rows, ok_all = [], True
    for hz in HZ:
        t0 = time.time()
        dish = sim.Dish(hz, radius=R_MM, depth=DEPTH, grid=GRID)
        cam = sim.Camera(lamp, exposure_ms=float(os.environ.get("EXPOSURE", "1.0")), samples=(2 if os.environ.get("EXPOSURE", "1.0") == "1.0" else None))
        surf = surface.Surface(dish_mm=2 * R_MM, depth_mm=DEPTH)
        flat = crop_of(cam.flat(dish))
        rng = np.random.default_rng(0)
        for i in range(surface.Surface.SILENT_LOOKS):
            surf.update(np.clip(flat + rng.normal(0, 1.0, flat.shape), 0, 255), hz, 0.0, i * 0.1)
        ref = surf.ref
        print(f"\n{hz:g} Hz: floor texture {ref['texture']:.0f}, camera noise {ref['noise']:.1f} grey levels")
        dish.drive_g = DRIVE * dish.onset_g()
        dish.advance(20.0)
        corrs, named = [], []
        for j in range(6):
            dish.advance(float(rng.uniform(0.02, 0.2)))
            # the exposure, as cymatic_sim.Camera.expose does it, with the true
            # height averaged over the same instants (the camera averages)
            cam._prepare(dish)
            ns_ = cam.samples or max(12, math.ceil(cam.exposure_ms / 1000.0 * dish.hz * 24))
            st_ = cam.exposure_ms / 1000.0 / ns_
            gx_ = np.linspace(-1, 1, 160) * R_MM / 0.9
            X_, Y_ = np.meshgrid(gx_, gx_)
            acc_, tacc_ = None, 0.0
            for _ in range(ns_):
                dish.advance(st_)
                lk_ = cam._look(dish)
                acc_ = lk_ if acc_ is None else acc_ + lk_
                tacc_ = tacc_ + dish.heights_at(X_, Y_)
            pic = np.clip(acc_ / ns_, 0, 255).astype(np.uint8)
            tru_avg = tacc_ / ns_
            L = surf.update(np.clip(crop_of(pic) + rng.normal(0, 1.0, crop_of(pic).shape), 0, 255),
                            hz, 0.15, 10.0 + j)
            eta = surf.height_map(160)
            gx = np.linspace(-1, 1, 160) * R_MM / 0.9
            X, Y = np.meshgrid(gx, gx)
            tru = tru_avg                      # the height the camera saw: averaged over the exposure
            # compared over the water the reader reads (to 0.97 of the radius): wall
            # shapes live in a thin band at the wall, where the middle is ~flat
            inner = np.hypot(X, Y) < 0.97 * R_MM
            if eta is None or L.get("explained") is None:
                print(f"   picture {j}: no reading (readable {L.get('cover', 0):.0%})")
                corrs.append(0.0)
                continue
            a, b = eta[inner], tru[inner]
            corr = float(np.corrcoef(a, b)[0, 1])
            ratio = float(np.std(a) / (np.std(b) + 1e-12))
            ts = truth_shapes(dish)
            if not L.get("faint"):
                corrs.append(corr)
                (m0, n0, s0, a0), (m1, n1, s1, a1, _) = ts[0], L["shapes"][0]
                lobe = 360.0 / max(2 * m0, 1)
                da = abs((a1 - a0 + lobe / 2) % lobe - lobe / 2) if m0 else 0.0
                named.append((m0, n0) == (m1, n1) and da <= lobe / 4 and abs(s1 / s0 - 1) <= 0.35)
            print(f"   picture {j}{' (faint: passing through flat)' if L.get('faint') else ''}: read vs true height: correlation {corr:+.2f}, size x{ratio:.2f}; "
                  f"slope explained {L['explained']:.0%} (luck {L['luck']:.0%}), readable {L['cover']:.0%}")
            print("      read:  " + ", ".join(f"({m},{nn}) {s * 1000:.0f} um {ang:+.0f} deg" for m, nn, s, ang, _ in L["shapes"][:3]))
            print("      true:  " + ", ".join(f"({m},{nn}) {s * 1000:.0f} um {ang:+.0f} deg" for m, nn, s, ang in ts[:3]))
            if j == 5:
                rows.append((hz, b, a, tru, eta, crop_of(pic)))
        good = np.mean(corrs) > 0.8 and np.mean(named) >= 0.8
        ok_all &= good
        print(f"   -> {'RIGHT' if good else 'WRONG'}: mean correlation {np.mean(corrs):+.2f}; main shape named right "
              f"(name, angle within a quarter lobe, size within 35%) in {sum(named)} of {len(named)}  ({time.time() - t0:.0f} s)")
    # picture: truth | read | camera
    tiles = []
    for hz, _b, _a, tru, eta, cam_pic in rows:
        v = np.nanmax(np.abs(tru)) + 1e-12
        def col(z):
            z = np.nan_to_num(z / v, nan=0.0)
            rgb = np.stack([np.clip(1 + z, 0, 1) * (z > 0) + (z <= 0) * (1 + z),
                            1 - np.abs(z), np.clip(1 - z, 0, 1) * (z < 0) + (z >= 0) * (1 - z)], axis=-1)
            return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)[..., ::-1]
        t = cv2.resize(col(tru), (240, 240), interpolation=cv2.INTER_NEAREST)
        r = cv2.resize(col(eta), (240, 240), interpolation=cv2.INTER_NEAREST)
        c = cv2.cvtColor(cv2.resize(cam_pic, (240, 240)), cv2.COLOR_GRAY2BGR)
        for img, word in ((t, f"{hz:g} Hz true"), (r, "read from floor"), (c, "camera")):
            cv2.putText(img, word, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
            cv2.putText(img, word, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(np.hstack([t, r, c]))
    if tiles:
        cv2.imwrite(os.path.join(OUT, "surface_verify.png"), np.vstack(tiles))
    print("\nSURFACE VERIFY:", "passed" if ok_all else "FAILED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())

import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
"""DishGeometry through the REAL TDA path, on Faraday-like surfaces: sums of
standing waves of wavenumber k(f) from the dispersion relation (stripes,
squares, hexagons), in a dish of known radius, imaged bright-crest or
dark-crest or as slope^2 (a harmonic), masked exactly as the main loop does,
then compute_cubical_ph -> pers_stats -> observe -> answer. The radius must
come back, the same at every frequency.

    python3 harness/geom_test.py
"""
import sys, math, time
import numpy as np
sys.path.insert(0, (ROOT + "/build"))
import cymatic_resonance_finder_hypergraph as hg

W, H = 384, 288                  # the TDA image at --tda-size 384 on a 640x480 camera
R_MM = 55.0                      # the dish we pretend to have
R_PX = 130.0                     # its radius in TDA pixels (the mask on the wall)
PPM = R_PX / R_MM
CX, CY = W / 2 + 3.0, H / 2 - 2.0
rng = np.random.default_rng(1)
yy, xx = np.mgrid[0:H, 0:W].astype(float)


def surface(freq, kind):
    k = 2 * np.pi / (hg.faraday_wavelength_mm(freq) * PPM)     # rad per pixel
    th0 = rng.uniform(0, np.pi)
    n = {"stripes": 1, "squares": 2, "hexagons": 3}[kind]
    angs = [th0 + i * (np.pi / n if n == 2 else 2 * np.pi / 3) for i in range(n)]
    x, y = xx - CX, yy - CY
    return sum(np.cos(k * (x * np.cos(a) + y * np.sin(a)) + rng.uniform(0, 0.3)) for a in angs) / n


def frame(freq, kind="hexagons", imaging="bright", noise=0.04):
    h = surface(freq, kind)
    if imaging == "bright":
        img = 0.5 + 0.35 * h
    elif imaging == "dark":
        img = 0.5 - 0.35 * h
    else:                                   # slope^2: the power moves to 2k
        gy, gx = np.gradient(h)
        s2 = gx ** 2 + gy ** 2
        img = 0.3 + 0.5 * s2 / s2.max()
    img = img + rng.normal(0, noise, img.shape)
    u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    mask = hg.make_mask(H, W, int(CX), int(CY), int(R_PX))
    return hg.apply_mask(u8, mask)


def session(freqs, cal=None, updates=3, quiet=False, **kw):
    g = hg.DishGeometry(None, cal=cal, sigma_px=4.0)
    for f in freqs:
        for _ in range(updates):
            m = frame(f, **kw)
            pers, _sm = hg.compute_cubical_ph(m, sigma=4.0, min_persist=0.001)
            g.observe(hg.pers_stats(pers)["h0"], CX, CY, R_PX, m)
        row = g.answer(f, amp=0.3, formed=True, holding=True)
        if not quiet:
            print(g.line(row))
    return g


print("dispersion:", {f: round(hg.faraday_wavelength_mm(f), 2) for f in (45, 60, 75, 90)})
print(f"true dish: R {R_MM} mm = {R_PX} px\n")
results = []
for kind in ("hexagons", "squares", "stripes"):
    for imaging in ("bright", "dark"):
        g = session([45, 60, 75, 90], quiet=True, kind=kind, imaging=imaging)
        e = g.estimate()
        per = "  ".join(f"{f:.0f}:{v:.1f}" for f, v in e["per_f"].items())
        print(f"{kind:9s} {imaging:6s}  R {e['r_mm']:5.1f} mm  spread {e['spread'] * 100:4.1f}%   per freq  {per}")
        results.append(e["r_mm"])
print(f"\nall twelve (kind x imaging x 4 freqs): R {np.mean(results):.2f} +- {np.std(results):.2f} mm (true {R_MM})")

print("\n=== one session in full (hexagons, bright) ===")
session([45, 60, 75, 90], kind="hexagons", imaging="bright")

print("\n=== slope^2 imaging (a harmonic at 2k) ===")
gs = session([45, 60, 75, 90], quiet=True, kind="hexagons", imaging="slope2")
es = gs.estimate()
print(f"   R {es['r_mm']:.1f} mm, spread {es['spread'] * 100:.1f}%   per freq "
      + "  ".join(f"{f:.0f}:{v:.1f}" for f, v in es["per_f"].items()))

print("\n=== ruler ===")
g = session([60, 90], quiet=True)
before = g.estimate()["r_mm"]
c = g.calibrate(R_MM * 1.10)                 # pretend the mask sits 10% inside the wall
print(f"   read {before:.1f} mm; ruler says {R_MM * 1.10:.1f} -> scale {c:.3f}; re-read {g.estimate()['r_mm']:.1f}")
g2 = session([75], quiet=True, cal=c)
print(f"   new session with that scale: {g2.label()}")

print("\n=== note sounding / not formed are logged but not used ===")
g3 = hg.DishGeometry(None)
for formed, note in ((True, 75.0), (False, None)):
    for _ in range(3):
        m = frame(60)
        pers, _ = hg.compute_cubical_ph(m, 4.0, 0.001)
        g3.observe(hg.pers_stats(pers)["h0"], CX, CY, R_PX, m)
    print(g3.line(g3.answer(60, formed=formed, note_hz=note)))
print(f"   estimate: {g3.estimate()}")

print("\n=== flat water: no ring ===")
g4 = hg.DishGeometry(None)
for _ in range(3):
    u8 = (np.clip(0.5 + rng.normal(0, 0.04, (H, W)), 0, 1) * 255).astype(np.uint8)
    m = hg.apply_mask(u8, hg.make_mask(H, W, int(CX), int(CY), int(R_PX)))
    pers, _ = hg.compute_cubical_ph(m, 4.0, 0.001)
    g4.observe(hg.pers_stats(pers)["h0"], CX, CY, R_PX, m)
r4 = g4.answer(60, formed=False)
print(g4.line(r4) if r4 else "   (nothing observed)")

m = frame(60)
t0 = time.perf_counter()
for _ in range(20):
    g4.wavelength_px(m, CX, CY, R_PX)
print(f"\nspectrum cost: {(time.perf_counter() - t0) / 20 * 1000:.1f} ms per TDA update")

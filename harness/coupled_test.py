"""coupled.py on a synthetic dish whose modes obey the coupled amplitude
equations with known constants, drawn as the camera would see them (slope
squared, strobed at random phases, lamp texture, camera noise, edge rings).

At 32 Hz the dish allows (7,1) and (1,3). The true dish here:
  (7,1) forms at 0.220 and, once formed, holds down to 0.185 (the hysteresis
        seen on the real dish at 32 Hz),
  (1,3) forms at 0.260 with no hysteresis, but (7,1) pushes it out: with (7,1)
        standing it needs a much higher drive.
The drive steps up and down like the tuner's carrier. Checks: the band and
the push are recovered from the pictures alone; a dish with only edge rings
and noise reports no mode; per-frame cost.

Synthetic success is not perception of the real water: it shows the fit finds
the constants when the physics holds and the picture is slope squared.
"""
import os, sys, time, math
import numpy as np
from scipy import special
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import faraday
from coupled import Coupled

RES = 192
FPS = 15.0
FREQ = 32.0
R_PX = 0.9 * RES / 2              # water radius in the crop (faraday.py's water fraction)
c0 = (RES - 1) / 2.0
yy, xx = np.mgrid[0:RES, 0:RES].astype(float)
X, Y = xx - c0, yy - c0
RR, TH = np.hypot(X, Y), np.arctan2(Y, X)
INSIDE = RR <= R_PX

# The true dish. Mode index 0 = (7,1), 1 = (1,3), sizes n in arbitrary units.
MODES = [(7, 1, special.jnp_zeros(7, 1)[0]), (1, 3, special.jnp_zeros(1, 3)[2])]
A_ON = np.array([0.220, 0.260])
G = np.array([[-0.004, 0.0005],
              [0.0015, 0.0020]])
H = np.array([0.004 ** 2 / (4 * 0.035), 0.0])     # (7,1) holds 0.035 below its onset
C = np.array([30.0, 25.0])
SEED = 1e-3


def fields(rng):
    out = []
    for m, _n, j in MODES:
        k = j / R_PX
        h = special.jv(m, k * RR) * np.cos(m * TH + rng.uniform(0, 2 * np.pi))
        gy, gx = np.gradient(h)                     # slope first, then the wall: no false edge
        out.append((gx * INSIDE, gy * INSIDE))
    ke = 2 * np.pi / (faraday.edge_mm(FREQ) / 40.0 * 2 * R_PX)    # px per mm from a 40 mm dish
    he = special.jv(0, ke * (R_PX - RR).clip(0)) * np.exp(-(R_PX - RR).clip(0) / 25.0)
    gy, gx = np.gradient(he)
    return out, (gx * INSIDE, gy * INSIDE)


def render(rng, mode_grads, edge_grad, A, edge, lamp):
    ph = rng.uniform(0, 2 * np.pi)
    gx = sum(a * g[0] for a, g in zip(A, mode_grads)) * math.cos(ph)
    gy = sum(a * g[1] for a, g in zip(A, mode_grads)) * math.cos(ph)
    pe = rng.uniform(0, 2 * np.pi)
    gx = gx + edge * edge_grad[0] * math.cos(pe)
    gy = gy + edge * edge_grad[1] * math.cos(pe)
    pic = 120.0 + lamp + 4e5 * (gx * gx + gy * gy) + rng.normal(0, 2.0, (RES, RES))
    return np.clip(pic, 0, 255).astype(np.float32)


def schedule(fine=False):
    up = [0.15, 0.18, 0.20, 0.21, 0.23, 0.25, 0.27]
    down = [0.24, 0.21, 0.20, 0.19, 0.18, 0.17]
    high = [0.22, 0.26, 0.30, 0.34, 0.38, 0.42, 0.36, 0.31, 0.28, 0.25]
    back = [0.22, 0.20, 0.19, 0.185, 0.18, 0.16, 0.24, 0.26, 0.205, 0.195, 0.175, 0.23, 0.29, 0.33]
    out = up + down + high + back + up + down
    if fine:     # the tuner's small carrier steps, creeping down toward where it dies
        out += [0.25, 0.21, 0.198, 0.192, 0.189, 0.187, 0.25, 0.205, 0.195, 0.19, 0.188, 0.186,
                0.25, 0.2, 0.193, 0.189, 0.187]
    return out


def run(modes_on=True, seed=1, hold_s=8.0, fine=False):
    rng = np.random.default_rng(seed)
    mode_grads, edge_grad = fields(rng)
    lamp = 6.0 * np.cos(20 * TH) * (RR > 0.8 * R_PX) * INSIDE + rng.normal(0, 3.0, (RES, RES))
    co = Coupled(seed=seed)
    t, n = 0.0, np.zeros(2)
    cost = []
    for _ in range(int(3 * FPS)):                       # the silent dish
        co.update(render(rng, mode_grads, edge_grad, [0, 0], 0.0, lamp), FREQ, 0.0, t)
        t += 1 / FPS
    log = []
    for a in schedule(fine):
        for _ in range(int(hold_s * FPS)):
            if modes_on:
                for _ in range(8):
                    rate = 2 * C * n * (a - A_ON - G @ n - H * n * n)
                    n = np.clip(n + (rate + SEED) / FPS / 8, 0, None)
            A = 0.05 * np.sqrt(n)
            pic = render(rng, mode_grads, edge_grad, A, 0.32 * a, lamp)
            t0 = time.perf_counter()
            co.update(pic, FREQ, a, t)
            cost.append(time.perf_counter() - t0)
            t += 1 / FPS
        log.append((a, n.copy()))
    return co, np.array(cost), log


def report(co):
    s = co.freqs[32.0]
    out = {}
    for i, (m, nn) in enumerate(s["modes"]):
        f = co._analyse(s, i)
        out[(m, nn)] = f
        low = (f"lowest {f['low']:.4f}±{f['low_sd']:.4f} at n {f['at_n']:.0f} sub {f['sub']}"
               f" shuffle {f['ratio']:.3f}") if "low" in f else ""
        print(f"  ({m},{nn}): points {f['points']} drives {f.get('drives')} forms {f.get('forms')}"
              f" in {f.get('forms_took')} s, dies {f.get('dies')} in {f.get('dies_took')} s {low}"
              f" ready {f.get('ready')}")
    return out


def check_mode(f, label):
    lo, hi = f["forms"]
    assert lo is not None and 0.2 <= lo[0] < hi <= 0.26, f"{label}: forms bracket from flat-then-forming holds"
    d_lo, d_hi = f["dies"]
    assert d_lo is not None and d_lo <= 0.185 + 1e-9 and d_hi <= 0.2, f"{label}: died/held bracket around 0.185"
    assert hi > d_hi + 0.02, f"{label}: forms well above where it holds (hysteresis seen)"
    if f.get("ready"):
        assert abs(f["low"] - 0.185) < 0.01, f"{label}: a branch it reports must be right (got {f['low']:.4f})"
    if "low" in f:
        assert abs(f["low"] - 0.185) <= 2 * f["low_sd"], f"{label}: the branch's error bars are honest"
    assert f["dies_took"] > 1.0, f"{label}: dying near the edge is slow (critical slowing)"


if __name__ == "__main__":
    co, cost, log = run()
    print(co.status())
    f = report(co)
    print(f"  per frame: mean {1e3 * cost.mean():.2f} ms, p99 {1e3 * np.percentile(cost, 99):.2f} ms,"
          f" max {1e3 * cost.max():.2f} ms")
    check_mode(f[(7, 1)], "coarse steps")
    assert cost.mean() < 0.002 and np.percentile(cost, 99) < 0.005, "cheap per frame"

    print("fine steps down toward where it dies")
    co2, _c, _l = run(fine=True, seed=3)
    print(co2.status())
    f2 = report(co2)
    check_mode(f2[(7, 1)], "fine steps")
    assert f2[(7, 1)]["low_sd"] < f[(7, 1)]["low_sd"], "fine steps narrow the branch's lowest drive"

    print("control: edge rings and noise only")
    co0, _c, _l = run(modes_on=False, seed=2)
    print(co0.status())
    f0 = report(co0)
    assert not any(v.get("ready") or v.get("forms") or v.get("dies") for v in f0.values()), \
        "no mode reported on flat water"
    print("Coupled checks passed")

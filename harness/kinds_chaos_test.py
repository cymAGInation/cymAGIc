"""kinds.py with churning water: Jeff's calm patterns (harness/data) visited in
turn, with stretches of synthetic chaos between them. There are no recordings
of the dish in chaos, so chaos here is many random waves at the Faraday
wavelength, new every frame, seen as slope squared (the camera's view); the
"wild" chaos also varies the number of waves, the wavelength and the
brightness, and adds blobs of glare.

Checks: chaos does not keep making kinds (it settles into a few, each far
more restless than any calm pattern); the calm patterns stay distinct
kinds through it; rare bursts, each look unlike the last, leave candidates
that are capped and never push a real kind out of the census.

    python3 harness/kinds_chaos_test.py
"""
import math, os, sys
import cv2
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import faraday, kinds, modes

rng = np.random.default_rng(3)
load = lambda n: cv2.imread(os.path.join(HERE, "data", f"dish_{n}.png"), 0).astype(np.float32)
sil = load("silent")
N = sil.shape[0]
yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
C = (N - 1) / 2
inside = ((xx - C) ** 2 + (yy - C) ** 2) < (0.8 * N / 2) ** 2
PX_PER_MM = 0.8 * N / 40.0

def chaos(hz, level=1.0, nwaves=40):
    k = 2 * math.pi / (faraday.faraday_mm(hz, 5.0) * PX_PER_MM)
    th, ph = rng.uniform(0, 2 * math.pi, nwaves), rng.uniform(0, 2 * math.pi, nwaves)
    a = rng.rayleigh(1.0, nwaves)
    gx, gy = np.zeros_like(xx), np.zeros_like(xx)
    for j in range(nwaves):
        s = -a[j] * k * np.sin(k * (xx * math.cos(th[j]) + yy * math.sin(th[j])) + ph[j])
        gx += s * math.cos(th[j]); gy += s * math.sin(th[j])
    pic = gx ** 2 + gy ** 2
    return sil + level * 25.0 * pic / pic[inside].mean() * inside + rng.normal(0, 1.5, sil.shape)

def wild(hz, level=1.0):
    img = chaos(hz * rng.uniform(0.6, 1.5), level * rng.uniform(0.3, 3.0), int(rng.integers(3, 60)))
    for _ in range(int(rng.integers(0, 6))):
        cx, cy = rng.uniform(40, 150, 2); r = rng.uniform(4, 20)
        img += 120 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r ** 2))
    return img

CALM = [("rings30", 30, 0.12), ("full30", 30, 0.20), ("half60", 60, 0.14),
        ("perfect60", 60, 0.16), ("full75", 75, 0.25)]
PICS = {n: load(n) for n, _, _ in CALM}

def run(make_chaos, share, chaos_looks, rounds):
    mv, t = modes.ModeAnalyzer(), [0.0]
    k = kinds.Kinds(mv)
    def frame(img, hz, amp):
        mv.update(img, hz, amp, t[0], view=1)
        k.update(img, hz, amp, t[0], view=1)
        t[0] += 0.1
    for _ in range(12):
        frame(sil + rng.normal(0, 1.5, sil.shape), 60, 0.0)
    calm_kind, made_in_chaos, chaos_kinds, real_count = {}, 0, set(), []
    for r in range(rounds):
        for name, hz, amp in CALM:
            for _look in range(6):
                for _ in range(6):
                    frame(PICS[name] + rng.normal(0, 1.5, sil.shape), hz, amp)
                if k.latest is not None and r >= 2:
                    calm_kind.setdefault(name, []).append(k.latest["kind"])
            if rng.random() < share:
                for _look in range(chaos_looks):
                    for _ in range(6):
                        frame(make_chaos(hz), hz, amp + 0.15)
                    if k.latest is not None:
                        made_in_chaos += k.latest["new"]
                        chaos_kinds.add(k.latest["kind"])
        real_count.append(len(k.established()))
    final = {n: max(set(v), key=v.count) for n, v in calm_kind.items()}
    return k, final, made_in_chaos, chaos_kinds, real_count

def report(label, k, final, made, chaos_kinds, real_count):
    once = len(k.kinds) - len(k.established())
    print(f"--- {label}: {len(k.established())} kinds (+{once} seen once), "
          f"{made} started during chaos; spread {k.spread:.2f}; kinds per round {real_count}")
    print(k.table())

# Chaos after every calm pattern: settles into a few restless kinds.
for label, maker in (("chaos after every pattern", chaos), ("wild chaos after every pattern", wild)):
    k, final, made, ck, rc = run(maker, 1.0, 6, 8)
    report(label, k, final, made, ck, rc)
    assert len(set(final.values())) == 5, "the calm patterns stay five kinds"
    assert made <= 15, f"chaos settles into a few kinds, not one per look ({made} started)"
    assert rc[-1] == rc[-3], "no new kinds in the last rounds: it has settled"
    calm_restless = max(k.kinds[i].get("restless") or 0 for i in final.values() if i in k.kinds)
    busiest = max((k.kinds[i] for i in ck if i in k.kinds and i not in final.values()),
                  key=lambda r: r["n"])
    print(f"    restless: chaos {busiest['restless']:.3f}, the most restless calm pattern {calm_restless:.3f}")
    assert busiest["restless"] > calm_restless, "the chaos kind is the most restless"

# Rare bursts: too rare to widen the spread, each look unlike the last.
k, final, made, ck, rc = run(wild, 0.15, 2, 30)
report("rare wild chaos", k, final, made, ck, rc)
assert len(set(final.values())) == 5 and all(i in k.kinds for i in final.values()), \
    "every calm pattern's kind is still in the census"
assert len(k.kinds) - len(k.established()) <= k.MAX_ONCE, "candidates are capped"
print("Kinds chaos checks passed")

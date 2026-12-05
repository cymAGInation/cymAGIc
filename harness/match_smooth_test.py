"""match_and_smooth: same tracks as the original double loop, only faster.

    python3 harness/match_smooth_test.py
"""
import copy, itertools, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "build"), os.path.join(HERE, "..")]
import headless_tk
headless_tk.install()
import cymatic_resonance_finder_hypergraph as hg

_UID = [None]


def original(tracked, incoming, match_radius=hg.GEO_MATCH_RADIUS):
    used = set()
    for t in tracked:
        best_d = match_radius
        best_i = -1
        for i, n in enumerate(incoming):
            if i in used:
                continue
            d = ((t["nx"] - n["nx"]) ** 2 + (t["ny"] - n["ny"]) ** 2) ** 0.5
            if d < best_d:
                best_d = d
                best_i = i
        if best_i >= 0:
            n = incoming[best_i]
            used.add(best_i)
            alpha = hg.GEO_SMOOTH_FACTOR * (0.5 + 0.5 * (1 - n["normP"]))
            t["sx"] += alpha * (n["nx"] - t["sx"])
            t["sy"] += alpha * (n["ny"] - t["sy"])
            t["nx"] = n["nx"]; t["ny"] = n["ny"]
            if "dnx" in n:
                t["dsx"] = t.get("dsx", n["dnx"]) + alpha * (n["dnx"] - t.get("dsx", n["dnx"]))
                t["dsy"] = t.get("dsy", n["dny"]) + alpha * (n["dny"] - t.get("dsy", n["dny"]))
            t["persistence"] = n["persistence"]
            t["normP"] = n["normP"]
            t["life"] = hg.GEO_FADE_LIFE
            t["age"] = t.get("age", 0) + 1
        else:
            t["life"] -= 1
    alive = [t for t in tracked if t["life"] > 0]
    for i, n in enumerate(incoming):
        if i in used:
            continue
        t = dict(n)
        t["sx"] = n["nx"]; t["sy"] = n["ny"]
        if "dnx" in n:
            t["dsx"] = n["dnx"]; t["dsy"] = n["dny"]
        t["life"] = hg.GEO_FADE_LIFE
        t["age"] = 0
        t["uid"] = next(_UID[0])
        alive.append(t)
    return alive


def frames(seed, count, n):
    r = np.random.default_rng(seed)
    pts = r.uniform(0, 1, (n, 2))
    for _ in range(count):
        pts = np.clip(pts + r.normal(0, 0.01, pts.shape), 0, 1)
        keep = r.random(n) > 0.1
        out = []
        for (x, y), k in zip(pts, keep):
            if k:
                p = float(r.uniform(0, 1))
                node = {"nx": float(x), "ny": float(y), "persistence": p, "normP": p}
                if r.random() < 0.5:
                    node["dnx"], node["dny"] = float(x), float(y)
                out.append(node)
        # Exact ties on purpose: the loop took the first of them.
        if out and r.random() < 0.3:
            out.append(dict(out[0]))
        yield out


ok = True
for seed, n in ((1, 0), (2, 1), (3, 5), (4, 40), (5, 200)):
    a, b = [], []
    _UID[0] = itertools.count(1)
    hg._GEO_UID = itertools.count(1)
    for inc in frames(seed, 120, n):
        a = original(a, copy.deepcopy(inc))
        b = hg.match_and_smooth(b, copy.deepcopy(inc))
    same = a == b
    ok = ok and same
    print(f"  {'PASS' if same else 'FAIL'}  {n} cells over 120 frames: {len(a)} tracks identical")
a, b, t_old, t_new = [], [], 0.0, 0.0
for inc in frames(9, 60, 300):
    t = time.perf_counter(); a = original(a, copy.deepcopy(inc)); t_old += time.perf_counter() - t
    t = time.perf_counter(); b = hg.match_and_smooth(b, copy.deepcopy(inc)); t_new += time.perf_counter() - t
print(f"  300 cells: {t_old / 60 * 1000:.1f} ms -> {t_new / 60 * 1000:.1f} ms per call")
sys.exit(0 if ok else 1)

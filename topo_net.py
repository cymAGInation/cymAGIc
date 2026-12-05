"""
The slime mold's network built from the dish's ACTUAL topology.

Nodes are the cells cripser finds on the water (H0 features at 96x96). The
network tracks them itself, frame to frame, over the STRONG features only:
the display's tracker matches greedily among hundreds of near-noise
features and hands identities around at random, which reads as churn on a
lattice that never moved. Here a cell keeps its identity while something
of its strength stays within half a cell spacing of it. Tubes are the
edges between neighbouring cells -- the Delaunay lattice over the cells
present this frame.

A tube is FED on a frame when both of its cells are present, each is still
where it was when first seen this answer, and their spacing has held; it is
STARVED when either cell flickers out, moves, or the spacing changes. That
is the physics of "moving" that the eye sees and that per-peak displacement
missed: an overdriven pattern's cells flicker on fixed sites, and the tubes
between them starve even though nothing travels.

Over one answer of the instrument (the score's own window -- no timescale
of its own), the lattice's stillness is the persistence-weighted fraction
of tube-frames that were fed:

    1  every cell kept its place and its neighbours the whole answer
    0  nothing held

Absolute, in the pattern's own units. No marks, no "usual" to normalise
against. Weak features flicker but weigh almost nothing; the strong cells
decide. Structure is the same sum unnormalised: how much lattice there was.
"""

import numpy as np

try:
    from scipy.spatial import Delaunay
    HAVE_DELAUNAY = True
except Exception:
    HAVE_DELAUNAY = False


class TopoNet:
    LEN_TOL = 0.15          # a tube has held if its length is within this of its reference
    POS_TOL = 0.25          # x median edge length: a cell has held if it is within this of its reference
    LONG_EDGE = 2.0         # x median edge length: hull edges longer than this are not tubes
    CELL_FLOOR = 0.4        # x the strong cells' persistence: weaker features are not lattice
    MATCH = 0.5             # x median cell spacing: how far a cell may be found from last frame
    FADE = 8                # frames a cell may be missed before it is dropped
    MIN_CELLS = 3

    def __init__(self):
        self.tracked = []   # cells with an identity: dicts with uid, x, y, normP, miss
        self._uid = 0
        self.reset()
        self.last = None    # (stillness, structure, cells, tubes) of the last answer

    def reset(self):
        self.frames = 0
        self.tubes = {}     # (uid_a, uid_b) -> [present_frames, held_frames, weight_sum, ref_len]
        self.nodes = {}     # uid -> (ref_x, ref_y) where the cell was first seen this answer
        self.cells = 0.0    # running mean of cells present per frame

    # ── identity ──
    def _track(self, raw):
        """Match this frame's strong features to the tracked cells (nearest
        first, within half a cell spacing); returns the cells present now."""
        if not raw:
            for t in self.tracked:
                t["miss"] += 1
            self.tracked = [t for t in self.tracked if t["miss"] <= self.FADE]
            return []
        pts = np.array([[c["nx"], c["ny"]] for c in raw], dtype=float)
        if len(pts) >= 2:
            d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
            np.fill_diagonal(d2, np.inf)
            spacing = float(np.median(np.sqrt(d2.min(1))))
        else:
            spacing = 0.1
        radius = self.MATCH * max(spacing, 1e-3)
        present = []
        used_t, used_r = set(), set()
        if self.tracked:
            tp = np.array([[t["x"], t["y"]] for t in self.tracked], dtype=float)
            d = np.sqrt(((tp[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
            for flat in np.argsort(d, axis=None):
                i, j = divmod(int(flat), len(raw))
                if d[i, j] > radius:
                    break
                if i in used_t or j in used_r:
                    continue
                used_t.add(i); used_r.add(j)
                t = self.tracked[i]
                t["x"], t["y"] = float(pts[j, 0]), float(pts[j, 1])
                t["normP"] = float(raw[j].get("normP", 1.0))
                t["miss"] = 0
                present.append(t)
        for i, t in enumerate(self.tracked):
            if i not in used_t:
                t["miss"] += 1
        self.tracked = [t for t in self.tracked if t["miss"] <= self.FADE]
        for j, c in enumerate(raw):
            if j in used_r:
                continue
            self._uid += 1
            t = {"uid": self._uid, "x": float(pts[j, 0]), "y": float(pts[j, 1]),
                 "normP": float(c.get("normP", 1.0)), "miss": 0}
            self.tracked.append(t)
            present.append(t)
        return present

    # ── one frame ──
    def observe(self, raw):
        """One frame: cripser's H0 features, as dicts with nx, ny, normP."""
        self.frames += 1
        # The essential class (normP saturates at 1) is the dish itself, not
        # a cell. The floor is set against the strong cells -- the mean of
        # the five strongest -- so hundreds of noise features cannot set it.
        raw = [c for c in raw if float(c.get("normP", 1.0)) < 0.999]
        if raw:
            ps = np.sort([float(c.get("normP", 1.0)) for c in raw])[::-1]
            top = float(ps[:5].mean())
            raw = [c for c in raw if float(c.get("normP", 1.0)) >= self.CELL_FLOOR * top]
        present = self._track(raw)
        n = len(present)
        self.cells += (n - self.cells) / self.frames
        if n < self.MIN_CELLS or not HAVE_DELAUNAY:
            return
        pts = np.array([[c["x"], c["y"]] for c in present], dtype=float)
        try:
            tri = Delaunay(pts)
        except Exception:
            return
        edges = set()
        for i, j, k in tri.simplices:
            edges.add((min(i, j), max(i, j)))
            edges.add((min(j, k), max(j, k)))
            edges.add((min(i, k), max(i, k)))
        if not edges:
            return
        lens = {e: float(np.hypot(*(pts[e[0]] - pts[e[1]]))) for e in edges}
        med = float(np.median(list(lens.values())))
        # Has each cell stayed where this answer first saw it?
        stayed = []
        for c, (x, y) in zip(present, pts):
            ref = self.nodes.get(c["uid"])
            if ref is None:
                self.nodes[c["uid"]] = (x, y)
                stayed.append(True)
            else:
                stayed.append(np.hypot(x - ref[0], y - ref[1]) <= self.POS_TOL * med)
        for (i, j), L in lens.items():
            if L > self.LONG_EDGE * med:
                continue
            a, b = present[i], present[j]
            key = (min(a["uid"], b["uid"]), max(a["uid"], b["uid"]))
            # Squared, so a tube between two strong cells outweighs the
            # transient edges to weak features many times over.
            w = min(a["normP"], b["normP"]) ** 2
            t = self.tubes.get(key)
            if t is None:
                self.tubes[key] = [1, 1, w, L]     # first seen: held by definition
                continue
            t[0] += 1
            if stayed[i] and stayed[j] and abs(L - t[3]) <= self.LEN_TOL * t[3]:
                t[1] += 1
            t[2] += w

    # ── one answer ──
    def answer(self):
        """The verdict on the window since the last reset:
        (stillness 0..1 or None, structure, cells, tubes). Then resets."""
        frames = max(1, self.frames)
        if not self.tubes:
            self.last = (None, 0.0, self.cells, 0)
            self.reset()
            return self.last
        num = den = structure = 0.0
        for present, held, wsum, _ref in self.tubes.values():
            w = wsum / present                 # mean persistence weight of the tube
            num += w * held / frames
            den += w
            structure += w * present / frames
        stillness = num / den if den > 1e-9 else None
        self.last = (stillness, structure, self.cells, len(self.tubes))
        self.reset()
        return self.last

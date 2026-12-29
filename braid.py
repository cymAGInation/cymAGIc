"""One braid that stays itself while the water moves (Jeff, 12-28: "a temporally
consistent braid, it didn't have to be that detailed").

knotwork.py weaves a picture from nothing every time, so two weaves of moving water
have nothing to do with each other. Here the net of threads is kept, and carried:

    slide     every picture (several a second) the ropes go where the water went (the
              optical flow between the pictures), are drawn sideways onto the thread they
              lie on, a whole neighbourhood together, and share their crossings evenly
              along it. Same ropes, same crossings, same colours.
    reweave   once a second or so the picture is also traced afresh. Only when the
              fresh net has kept disagreeing with the kept one for a while (threads
              nobody lies on, ropes lying on nothing or on each other) is it woven anew. Each new
              rope takes the colour of the old one it lies closest to.

So the crossings count changes only when the pattern has truly changed, and `age` says
how long this braid has lasted. As in knotwork.py the over and under is the weaving
rule, not a reading of the water.
"""
import math

import cv2
import numpy as np
from scipy import ndimage as ndi

import knotwork

SIDE = 480                       # px the braid lives in
LOOK = dict(fine=3.2, depth=.5, every=26, merge=9, thin=2.0, wide=4.8)
HALF = 5                         # steps from a corner to the middle of its edge
STEADY_S = .9                    # the water's rocking is averaged over about this long
REACH = 6                        # px a rope looks sideways for its thread, each picture
EVEN = .25                       # how much of the way to even spacing a thread's crossings go, each picture
TOGETHER = 13.0                  # px: ropes this close slide together
FRESH_S = .8                     # how often the picture is traced afresh
NEAR = 9.0                       # px: a rope this close to a thread lies on it
WRONG, WRONG_S = .25, 1.6        # this much disagreement for this long: weave anew
DRIFT, DRIFT_S = .20, 8.0        # less, for longer: the same
GONE, GONE_S = .70, .5           # nearly all of it: at once
GOLD = .381966


def _paths(edges):
    """The edges as an array: edge x (2 HALF + 1) x (y, x)."""
    out = knotwork._halves(edges, HALF)
    return np.concatenate([out[::2], out[1::2, -2::-1]], 1)


def _sideways(X):
    go = np.gradient(X, axis=1)
    go /= np.hypot(go[..., 0], go[..., 1])[..., None] + 1e-9
    return np.stack([go[..., 1], -go[..., 0]], -1)


def _at(g, X):
    return cv2.remap(g, X[..., 1].astype(np.float32), X[..., 0].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class Braid:
    def __init__(self, side=SIDE, look=LOOK):
        self.side, self.look = side, look
        self.inside = knotwork.disc(side)
        self.fine = look["fine"] * side / 480
        self.near, self.together = NEAR * side / 480, TOGETHER * side / 480
        self.forget()

    def forget(self):
        self.mean = self.when = self.seen = None
        self.chains = []                 # the edges of each thread, in a row, from junction to junction
        self.crowd = 0.0
        self.turn = None                 # which rope end follows which round each corner: fixed for its life
        self.X = None                    # edge x steps x 2: where it lies
        self.thick = None
        self.weaves = getattr(self, "weaves", 0)     # how many braids so far; it names this one
        self.born = self.traced = 0.0
        self.bad = {}                    # how long each kind of disagreement has lasted
        self.wrong = 0.0
        self.hues, self.order = [], None
        self.used = 0

    # ── the picture ──
    def _see(self, gray, now):
        pic = cv2.resize(gray, (self.side, self.side), interpolation=cv2.INTER_AREA if len(gray) > self.side else cv2.INTER_CUBIC).astype(np.float32)
        if self.mean is None:
            self.mean, self.when = pic, now
        else:
            new = 1 - math.exp(-max(0., now - self.when) / STEADY_S)
            self.mean += new * (pic - self.mean)
            self.when = now
        return knotwork._relief(self.mean, self.inside, self.fine).astype(np.float32)

    # ── carrying it along ──
    def _flow(self, g):
        """Go where the water went since the last picture."""
        seen = np.clip(110 + 70 * g, 0, 255).astype(np.uint8)
        if self.seen is not None:
            if not hasattr(self, "eye"):
                self.eye = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
            went = self.eye.calc(self.seen, seen, None)
            went = cv2.GaussianBlur(went, (0, 0), 6 * self.side / 480)
            self.X = self.X + np.stack([_at(went[..., 1].copy(), self.X), _at(went[..., 0].copy(), self.X)], -1)
        self.seen = seen

    def _even(self):
        """Share the crossings evenly along each thread; only its junctions are places of their own."""
        for chain in self.chains:
            way = [self.X[i] if ahead else self.X[i, ::-1] for i, ahead in chain]
            line = np.concatenate([way[0]] + [w[1:] for w in way[1:]])
            d = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
            t = np.linspace(0, d[-1], len(line))
            line = line + EVEN * (np.stack([np.interp(t, d, line[:, k]) for k in (0, 1)], 1) - line)
            for j, (i, ahead) in enumerate(chain):
                part = line[2 * HALF * j:2 * HALF * (j + 1) + 1]
                self.X[i] = part if ahead else part[::-1]

    def _threads(self, edges):
        """The edges in rows: corners where just two meet only cut a thread into crossings."""
        at = {}
        for i, (u, v, _) in enumerate(edges):
            at.setdefault(u, []).append((i, 0))
            at.setdefault(v, []).append((i, 1))
        through = {}
        for ends in at.values():
            if len(ends) == 2 and ends[0][0] != ends[1][0]:
                through[ends[0]], through[ends[1]] = ends[1], ends[0]
        done, rows = set(), []
        for first in [(i, s) for i in range(len(edges)) for s in (0, 1) if (i, s) not in through] + [(i, 0) for i in range(len(edges))]:
            row, end = [], first
            while end is not None and end[0] not in done:
                done.add(end[0])
                row.append((end[0], end[1] == 0))
                end = through.get((end[0], 1 - end[1]))
            if row:
                rows.append(row)
        return rows

    def _crowded(self):
        """How much of the rope lies on another thread's rope."""
        X = self.X[:, 1:-1:2]
        whose = np.empty(len(self.X), int)
        for k, chain in enumerate(self.chains):
            whose[[i for i, _ in chain]] = k
        from scipy.spatial import cKDTree
        flat = X.reshape(-1, 2)
        whose = np.repeat(whose, X.shape[1])
        pairs = cKDTree(flat).query_pairs(4.5 * self.side / 480, output_type="ndarray")
        pairs = pairs[whose[pairs[:, 0]] != whose[pairs[:, 1]]]
        return len(np.unique(pairs)) / len(flat)

    def _slide(self, g):
        """One small step of every rope towards its thread, a neighbourhood at a time."""
        self._flow(g)
        steps = np.arange(-REACH, REACH + 1) * self.side / 480
        for _ in range(2):
            side = _sideways(self.X)
            seen = _at(g, (self.X[..., None, :] + side[..., None, :] * steps[:, None]).reshape(len(self.X), -1, 2)).reshape(*self.X.shape[:2], -1)
            # Its own thread is the nearest ridge, not the brightest in reach (or ropes on faint
            # threads would creep over to a bright neighbour); on a plain slope, one step uphill.
            ridge = np.zeros(seen.shape, bool)
            ridge[..., 1:-1] = (seen[..., 1:-1] >= seen[..., :-2]) & (seen[..., 1:-1] > seen[..., 2:])
            nearest = np.where(ridge, np.abs(steps), np.inf).argmin(-1)
            uphill = np.sign(seen[..., REACH + 1] - seen[..., REACH - 1]) * steps[REACH + 1]
            off = np.where(ridge.any(-1), steps[nearest], uphill)
            sure = np.maximum(seen.max(-1) - np.median(seen, -1), 0) + 1e-4
            # What the ropes nearby want, as one smooth field: they slide together and keep their crossings.
            cell = 4.0 * self.side / 480
            n = int(self.side / cell) + 1
            at = np.clip(np.rint(self.X / cell).astype(int), 0, n - 1).reshape(-1, 2)
            want = (side * (off * sure)[..., None]).reshape(-1, 2)
            grid = np.zeros((n, n, 3), np.float32)
            np.add.at(grid, (at[:, 0], at[:, 1]), np.c_[want, sure.reshape(-1)])
            grid = cv2.GaussianBlur(grid, (0, 0), self.together / cell)
            field = grid[..., :2] / (grid[..., 2:] + 1e-4)
            self.X = self.X + .6 * np.stack([_at(field[..., k].copy(), self.X / cell) for k in (0, 1)], -1)
        # Even out each edge's steps and keep it supple; its corners stay where the field put them.
        inner = self.X[:, 1:-1]
        self.X[:, 1:-1] = inner + .15 * ((self.X[:, :-2] + self.X[:, 2:]) / 2 - inner)
        self._even()

    def _held(self, g):
        """For each rope: is there a thread under it?"""
        side = _sideways(self.X) * 2.5 * self.fine
        return (_at(g, self.X) - (_at(g, self.X + side) + _at(g, self.X - side)) / 2)[:, 1:-1].mean(1) > .15 * self.look["depth"]

    # ── is it still the pattern? ──
    def _disagrees(self, g, edges):
        """0: the fresh net and the kept one are the same threads; 1: nothing in common."""
        fresh = _paths(edges)
        weight = np.maximum(_at(g, fresh).mean(1), .05) * np.array([len(e[2]) for e in edges])
        mark = np.ones((self.side, self.side), np.uint8)
        cv2.polylines(mark, [np.rint(x[:, ::-1]).astype(np.int32).reshape(-1, 1, 2) for x in self.X], False, 0)
        alone = _at(cv2.distanceTransform(mark, cv2.DIST_L2, 3), fresh).mean(1) > self.near
        return max(float((weight * alone).sum() / weight.sum()), float(1 - self._held(g).mean()), 2 * (self._crowded() - self.crowd))

    def _lasted(self, name, yes, now):
        if not yes:
            self.bad.pop(name, None)
            return 0.0
        return now - self.bad.setdefault(name, now)

    def _weave(self, edges, g, now):
        old = self.strands() if self.X is not None else []
        self.X, self.turn, self.chains = _paths(edges), knotwork.turns(edges, HALF), self._threads(edges)
        self.crowd = self._crowded()
        bright = _at(g, self.X).mean(1)
        lo, hi = np.percentile(bright, [10, 95])
        thick = self.look["thin"] + (self.look["wide"] - self.look["thin"]) * np.clip((bright - lo) / (hi - lo + 1e-9), 0, 1) ** 1.3
        length = np.hypot(*np.diff(self.X, axis=1).transpose(2, 0, 1)).sum(1)
        self.thick = np.minimum(thick, np.maximum(self.look["thin"], length / 5.)) * self.side / 480
        self.weaves, self.born, self.bad = self.weaves + 1, now, {}
        # Colours: the longest rope first, each takes the colour of the old rope it lies closest to.
        new, before, taken = self.strands(), self.hues, set()
        self.hues = [None] * len(new)
        if old:
            from scipy.spatial import cKDTree
            tree = cKDTree(np.concatenate([o[:, :2] for o in old]))
            whose = np.repeat(np.arange(len(old)), [len(o) for o in old])
        for k in sorted(range(len(new)), key=lambda k: -len(new[k])):
            if old:
                far, i = tree.query(new[k][:, :2])
                votes = np.bincount(whose[i[far < 2 * self.near]], minlength=len(old))
                for o in np.argsort(-votes):
                    if votes[o] > .3 * len(new[k]) and before[o] not in taken:
                        self.hues[k] = before[o]
                        break
            if self.hues[k] is None:
                self.hues[k] = (.58 + self.used * GOLD) % 1
                self.used += 1
            taken.add(self.hues[k])

    # ── the braid ──
    def look_at(self, gray, now):
        """One more picture (a gray square of the water) at time `now`, s. True if it was woven anew."""
        g = self._see(gray, now)
        if self.X is not None:
            self._slide(g)
        if self.X is not None and now - self.traced < FRESH_S:
            return False
        self.traced = now
        edges = self._fresh(g)
        if len(edges) < 4:                       # nothing to braid: keep the old one a moment, then let go
            if self.X is not None and self._lasted("empty", True, now) > WRONG_S:
                self.X, self.hues, self.bad = None, [], {}
                return True
            return False
        self.bad.pop("empty", None)
        if self.X is None:
            self._weave(edges, g, now)
            return True
        self.wrong = self._disagrees(g, edges)
        if any([self._lasted("gone", self.wrong > GONE, now) >= GONE_S, self._lasted("wrong", self.wrong > WRONG, now) >= WRONG_S,
                self._lasted("drift", self.wrong > DRIFT, now) >= DRIFT_S]):
            self._weave(edges, g, now)
            return True
        return False

    def _fresh(self, g):
        L, k = self.look, self.side / 480
        return knotwork._edges(knotwork._net(g, self.inside, L["depth"]), L["merge"] * k, L["every"] * k,
                               lambda path: knotwork._is_thread(path, g, 2.5 * self.fine, .3 * L["depth"]))

    def strands(self):
        """Its ropes: rows (y, x, half width, height). While the braid lasts, the same row is
        always the same place on the same rope."""
        if self.X is None:
            return []
        loops = knotwork.weave([(0, 0, x) for x in self.X], self.thick, half=HALF, turn=self.turn)
        return [ndi.gaussian_filter1d(l, 1.1, axis=0, mode="wrap") if len(l) > 12 else l for l in loops]

    def rest(self):
        """The tone went off: keep the braid as it lies, and start afresh on the picture when it comes back."""
        self.mean = self.when = self.seen = None
        self.bad = {}

    def age(self, now):
        return now - self.born if self.X is not None else 0.0

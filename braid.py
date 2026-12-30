"""One braid that stays itself while the water moves (Jeff, 12-28: "a temporally
consistent braid"; 12-29: could it change over smoothly, continuously?).

knotwork.py weaves a picture from nothing every time, so two weaves of moving water
have nothing to do with each other. Here the net of threads is kept, and carried:

    slide     every picture (several a second) the ropes go where the water went (the
              optical flow between the pictures), are drawn sideways onto the thread they
              lie on, a whole neighbourhood together, and share their crossings evenly
              along it. Same ropes, same crossings, same colours.
    mend      once a second or so the picture of the last few seconds is also traced afresh:
              only the threads between holes that the barcode calls real (knotwork.holes: how
              high the wall round a dark hole stands above its bottom). When that net has had
              a thread more or less for a while, the braid is laid on it: the fresh threads
              are cut into crossings where the old ones were, and every crossing that is still
              there stays just as it lies. Only what has come or gone is woven in or taken out.

So its knot is that of the pattern's lasting holes, not of whatever one glance happened to
catch. Measured on recordings of five tones, 12-29, two halves of the pictures with none in
common: about 87% of the threads of a 3 s look are the same in both, 73% of a 0.7 s look; a
stricter cutoff made it worse, not better (fewer holes, and each one near the cutoff counts
for more).

Every crossing has a name (`names`) that it keeps for as long as it lives, so whoever draws the
ropes can carry each point over a mend and let just the new ones grow and the old ones shrink.
Colours stay where they are too.

`weaves` counts the mends, and `age` says how long it is since the last one. As in knotwork.py
the over and under is the weaving rule, not a reading of the water.
"""
import collections
import math

import cv2
import numpy as np
from scipy import ndimage as ndi

import knotwork

SIDE = 480                       # px the braid lives in
LOOK = dict(fine=3.2, depth=.5, every=26, merge=9, thin=2.5, wide=3.2)
HALF = 5                         # steps from a corner to the middle of its edge
STEADY_S = .9                    # the water's rocking is averaged over about this long
REACH = 6                        # px a rope looks sideways for its thread, each picture
ALONE = .2                       # how much of the way to its own thread a rope goes by itself
EVEN = .25                       # how much of the way to even spacing a thread's crossings go, each picture
TOGETHER = 13.0                  # px: ropes this close slide together
FRESH_S = .8                     # how often the picture is traced afresh
NEAR = 9.0                       # px: a rope this close to a thread lies on it
LOOK_S = 4.5                     # the tracing looks at the average of about this long, carried along with the water
CHANGED_S, UNTRUE_S = 2.0, 1.5   # a thread must have come, or gone, this long; a hole have no loop of its own (the long look has waited already)
OTHER, GONE_S = .85, .5          # when the last second looks this little like the long look, for this long: it is another pattern, at once
                                 # (steady water of five tones, 12-29: .91 to .99; just after a change of tone: .5 to .75)
REAL, STILL = .7, .4             # how long a hole's bar must be (in the relief's units) to count as one, and to go on counting:
                                 # a bar's length wobbles by .1 to .2 from one set of pictures to another, so with one cutoff
                                 # the holes near it, and with them the knot, would come and go
SAME = 1.8                       # times NEAR: a junction this close to an old one is that one
LONG = .12                       # a rope with more than this share of all points runs through the colours
BLEND = 8                        # points: over about this much of a rope two colours blend
UNLIKE, PART = .17, .02          # two strands that cross should be this unlike (of the colour circle); they part this fast, a second
GOLD = .381966
NAMES = 1 << 13                  # then they begin again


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


def points(ways):
    """For every point of a rope that runs along these half strands: the half strand, the step from the
    corner, and which way the rope goes (1: away from the corner). The middle of a crossing belongs to two
    half strands; it goes by the lower number."""
    called = np.repeat(np.asarray(ways, int), [HALF + 1, HALF], axis=1)
    aside, called = called[:, 0] & knotwork.ASIDE, called & ~knotwork.ASIDE
    go = np.tile(np.r_[np.full(HALF + 1, -1.), np.full(HALF, 1.)], (len(ways), 1))
    twin = called[:, 0] ^ np.where(aside, 3, 2)
    go[twin < called[:, 0], 0] = 1
    called[:, 0] = np.minimum(called[:, 0], twin)
    return called.reshape(-1), np.tile(np.r_[np.arange(HALF, -1, -1), np.arange(HALF)], len(ways)), go.reshape(-1)


def _length(X):
    return np.hypot(*np.moveaxis(np.diff(X, axis=-2), -1, 0)).sum(-1)


def _along(v, s):
    """Smoothed round a loop, over s points."""
    soft = lambda v: ndi.gaussian_filter1d(v, s, mode="wrap")
    return soft(v.real) + 1j * soft(v.imag) if np.iscomplexobj(v) else soft(v)


def _bridges(ends):
    """Which of these links (corner, corner) alone hold two parts of the net together."""
    at = {}
    for k, (u, v) in enumerate(ends):
        at.setdefault(u, []).append((k, v))
        at.setdefault(v, []).append((k, u))
    order, low, out = {}, {}, set()
    for root in at:
        if root in order:
            continue
        order[root] = low[root] = len(order)
        way = [(root, None, iter(at[root]))]
        while way:
            u, came, links = way[-1]
            for k, v in links:
                if k == came:
                    continue
                if v in order:
                    low[u] = min(low[u], order[v])
                else:
                    order[v] = low[v] = len(order)
                    way.append((v, k, iter(at[v])))
                    break
            else:
                way.pop()
                if way:
                    above = way[-1][0]
                    low[above] = min(low[above], low[u])
                    if low[u] > order[above]:
                        out.add(came)
    return out


def _runs(yes):
    """[from, to) of each stretch where it is true."""
    turn = np.flatnonzero(np.diff(np.r_[False, yes, False].astype(int)))
    return list(zip(turn[::2].tolist(), turn[1::2].tolist()))


class Braid:
    def __init__(self, side=SIDE, look=LOOK):
        self.side, self.look = side, look
        self.inside = knotwork.disc(side)
        self.fine = look["fine"] * side / 480
        self.near, self.together = NEAR * side / 480, TOGETHER * side / 480
        self.forget()

    def forget(self):
        self.mean = self.when = self.seen = self.long = None
        self.chains = []                 # the edges of each thread, in a row, from junction to junction
        self.turn = None                 # which rope end follows which round each corner: fixed till the next mend
        self.names = self.ends = None    # each edge's own number, and its two corners'
        self.crossed = None              # and whether its two strands cross on it: on one edge of each thread
        self.flips = {}                  # crossings, by name, at which the water has the other strand over than the weaving rule (updown.py)
        self.back = []                   # which ropes are to be read backwards, to run as they did before
        self.X = None                    # edge x steps x 2: where it lies
        self.thick = None
        self.weaves = getattr(self, "weaves", 0)     # how many braids so far; it names this one
        self.born = self.traced = 0.0
        self.absent = None               # for each edge: how long there has been no traced thread under it
        self.lonely = np.zeros((self.side, self.side), np.float32)   # for each spot: how long there has been a thread with no rope
        self.other, self.alike = 0.0, 1.0            # how long the water has looked like another pattern; how much it looks like the long look
        self.untrue = 0.0                # how long the ropes have walled in the holes less well than the tracing does
        self.empty = 0.0                 # how long there has been no pattern at all
        self.wrong = 0.0
        self.bars = self.wells = np.zeros((0, 3))    # the barcode's holes at the last tracing (y, x, length), and the real ones
        self.hues = []                   # the colour each rope begins with
        self.hue = np.zeros(0)           # and every point's, in strands()' order
        self.coloured = 0.0
        self.tint = np.full((4 * NAMES, HALF + 1, 2), np.nan)        # for each half strand's points: colour, and which way its rope ran
        self.used = self.called = self.corners = 0
        self.changed = 0.0               # how much of it the last mend wove new

    # ── the picture ──
    def _see(self, gray, now):
        pic = cv2.resize(gray, (self.side, self.side), interpolation=cv2.INTER_AREA if len(gray) > self.side else cv2.INTER_CUBIC).astype(np.float32)
        if self.mean is None:
            self.mean, self.when = pic, now
        else:
            new = 1 - math.exp(-max(0., now - self.when) / STEADY_S)
            self.mean += new * (pic - self.mean)
            if self.long is not None:
                self.long += (1 - math.exp(-max(0., now - self.when) / LOOK_S)) * (pic - self.long)
            self.when = now
        if self.long is None:
            self.long = self.mean.copy()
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
            if np.percentile(np.hypot(went[..., 0], went[..., 1])[self.inside], 90) > .3 * self.side / 480:
                y, x = np.mgrid[:self.side, :self.side].astype(np.float32)          # the long look goes along, or it would blur
                self.long = cv2.remap(self.long, x - went[..., 0], y - went[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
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

    def _slide(self, g):
        """One small step of every rope: along with the water, and towards its thread in the long look, a
        neighbourhood at a time."""
        self._flow(g)
        g = knotwork._relief(self.long, self.inside, self.fine).astype(np.float32)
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
            # And a little by itself, so that a small ring keeps its shape.
            by = np.where(np.abs(off) <= 3 * self.side / 480, off, 0) * np.minimum(sure / self.look["depth"], 1)
            by = ndi.gaussian_filter1d(by, 1.5, axis=1, mode="nearest")
            by[:, [0, -1]] = 0
            self.X = self.X + ALONE * by[..., None] * side
        # Even out each edge's steps and keep it supple; its corners stay where the field put them.
        inner = self.X[:, 1:-1]
        self.X[:, 1:-1] = inner + .15 * ((self.X[:, :-2] + self.X[:, 2:]) / 2 - inner)
        self._even()

    def _held(self, g):
        """For each rope: is there a thread under it?"""
        side = _sideways(self.X) * 2.5 * self.fine
        return (_at(g, self.X) - (_at(g, self.X + side) + _at(g, self.X - side)) / 2)[:, 1:-1].mean(1) > .15 * self.look["depth"]

    # ── is it still the pattern? ──
    def _from_ropes(self, which=slice(None)):
        """How far every spot is from the nearest rope, px."""
        mark = np.ones((self.side, self.side), np.uint8)
        cv2.polylines(mark, [np.rint(x[:, ::-1]).astype(np.int32).reshape(-1, 1, 2) for x in self.X[which]], False, 0)
        return cv2.distanceTransform(mark, cv2.DIST_L2, 3)

    def unfaithful(self, lines=None):
        """How far these lines (or the ropes) are from walling in every real hole by itself: the holes that share
        a loop, or have none, and the loops with no hole. 0: the knot has the barcode's topology."""
        mark = np.ones((self.side, self.side), np.uint8)
        cv2.polylines(mark, [np.rint(x[:, ::-1]).astype(np.int32).reshape(-1, 1, 2) for x in (self.X if lines is None else lines)], False, 0, 2)
        many, loop = cv2.connectedComponents(mark, connectivity=4)
        big = np.bincount(loop.ravel(), minlength=many) > 60 * (self.side / 480) ** 2
        y, x = np.rint(self.wells[:, :2]).astype(int).T
        own = loop[y, x]
        for k in np.flatnonzero(own == 0):                   # its darkest spot lies under a line
            near = loop[max(0, y[k] - 3):y[k] + 4, max(0, x[k] - 3):x[k] + 4]
            own[k] = np.bincount(near[near > 0], minlength=1).argmax()
        holes = np.bincount(own, minlength=many)
        outside = loop[0, 0]
        empty = big & (holes == 0)
        empty[[0, outside]] = False
        return int(((holes[own] != 1) | (own == outside) | (own == 0)).sum() + empty.sum())

    def _disagrees(self, g, threads):
        """0: the fresh net and the kept one are the same threads; 1: nothing in common."""
        every, parts = self.look["every"] * self.side / 480, []
        for _, _, path in threads:
            stops = np.linspace(0, len(path) - 1, max(1, round(len(path) / every)) + 1).astype(int)
            parts += [(0, 0, path[a:b + 1]) for a, b in zip(stops, stops[1:]) if b > a]
        fresh = _paths(parts)
        weight = np.maximum(_at(g, fresh).mean(1), .05) * np.array([len(p[2]) for p in parts])
        alone = _at(self._from_ropes(), fresh).mean(1) > self.near
        return max(float((weight * alone).sum() / weight.sum()), float(1 - self._held(g).mean()))

    def _thick(self, X, g):
        """How thick a rope at X is: its thread's brightness among the others'."""
        bright = _at(g, X).mean(1)
        lo, hi = self.scale
        fit = self.look["thin"] + (self.look["wide"] - self.look["thin"]) * np.clip((bright - lo) / (hi - lo + 1e-9), 0, 1) ** 1.3
        return np.minimum(fit, np.maximum(self.look["thin"], _length(X) / 5.)) * self.side / 480

    def _cut(self, threads, exact):
        """The threads in pieces, cut at the old corners where they lie on them and evenly elsewhere:
        (corner, corner, path), each corner by its old name if it has one, and where it was unless `exact`."""
        from scipy.spatial import cKDTree
        every, ends = self.look["every"] * self.side / 480, {}
        for u, v, path in threads:
            ends[u], ends[v] = path[0], path[-1]
        name, place, spots = {}, {}, [[] for _ in threads]
        if self.X is not None:
            old, i, many = np.unique(self.ends.T.reshape(-1), return_index=True, return_counts=True)
            at = np.concatenate([self.X[:, 0], self.X[:, -1]])[i]
            # A junction is the old corner closest to it, a junction if it can be.
            keys = list(ends)
            meet = np.array([sum((u == k) + (v == k) for u, v, _ in threads) for k in keys])
            pairs = cKDTree(np.array([ends[k] for k in keys])).sparse_distance_matrix(cKDTree(at), SAME * self.near, output_type="ndarray")
            unlike = (meet[pairs["i"]] > 2) != (many[pairs["j"]] > 2)
            for k in np.argsort(pairs["v"] + .7 * self.near * unlike):
                key, c = keys[pairs["i"][k]], int(old[pairs["j"][k]])
                if key not in name and c not in place and pairs["v"][k] < (1 if unlike[k] else SAME) * self.near:
                    name[key], place[c] = c, ends[key] if exact else at[pairs["j"][k]]
            # The other old corners cut the thread they lie on.
            first = np.r_[0, np.cumsum([len(t[2]) for t in threads])]
            far, i = cKDTree(np.concatenate([t[2] for t in threads])).query(at)
            for k in np.flatnonzero(far < self.near):
                if int(old[k]) not in place:
                    t = int(np.searchsorted(first, i[k], "right")) - 1
                    s = int(i[k] - first[t])
                    spots[t].append((s, int(old[k]), threads[t][2][s] if exact else at[k]))

        def new(q):
            self.corners += 1
            place[self.corners] = q
            return self.corners
        for key, q in ends.items():
            if key not in name:
                name[key] = new(q)
        pieces = []
        for (u, v, path), cuts in zip(threads, spots):
            last, stops = len(path) - 1, [(0, name[u])]
            for s, c, q in sorted(cuts, key=lambda c: c[0]):
                if s - stops[-1][0] >= .35 * every and last - s >= .35 * every:
                    stops.append((s, c))
                    place[c] = q
            stops.append((last, name[v]))
            full = [stops[0]]
            for s, c in stops[1:]:
                a = full[-1][0]
                parts = max(3 if u == v and len(stops) == 2 else 1, int((s - a) / every + .45))
                for k in range(1, parts):
                    m = a + (s - a) * k // parts
                    if m > full[-1][0]:
                        full.append((m, new(path[m])))
                full.append((s, c))
            for (a, p), (b, q) in zip(full, full[1:]):
                if b > a:
                    way = path[a:b + 1]
                    t = np.linspace(0, 1, len(way))[:, None]
                    pieces.append((p, q, way + (1 - t) * (place[p] - way[0]) + t * (place[q] - way[-1])))
        return pieces

    def _lay(self, threads, g, now, exact=False):
        """The braid is this net from now on; every old crossing that lies on it stays as it is (or, if `exact`,
        keeps its name but moves onto the traced line)."""
        pieces = self._cut(threads, exact)
        X, ends = _paths(pieces), [p[:2] for p in pieces]
        names, kept = np.full(len(X), -1), np.zeros(len(X), bool)
        if self.X is not None:
            # How far each piece lies from each old crossing, read forwards and backwards.
            apart = np.stack([np.hypot(*(X[:, None] - old[None]).transpose(3, 0, 1, 2)).mean(-1) for old in (self.X, self.X[:, ::-1])])
            far, turned = apart.min(0), apart[1] < apart[0]
            mine, theirs = np.sort(ends, axis=1), np.sort(self.ends, axis=1)
            same = (mine[:, None] == theirs[None]).all(-1)
            free = np.ones(len(self.X), bool)
            for fits, least in ((same, self.near), (~same, 2 * self.near)):      # between the same corners: just as it lies. Cut otherwise, or moved a little: it slides over
                near = np.argwhere(fits & (far < least))
                for k, i in near[np.argsort(far[tuple(near.T)])]:
                    if names[k] < 0 and free[i]:
                        names[k], free[i], kept[k] = self.names[i], False, fits is same
                        if turned[k, i]:
                            X[k], ends[k] = X[k, ::-1].copy(), ends[k][::-1]
                        if kept[k] and not exact:
                            X[k] = self.X[i]
            if not exact and self.unfaithful(X) > self.unfaithful([t[2] for t in threads]):
                return self._lay(threads, g, now, True)
        taken = set(names.tolist()) | (set() if self.X is None else set(self.names.tolist()))
        for k in np.flatnonzero(names < 0):
            while self.called % NAMES in taken:                                 # (after a few hours the numbers come round again)
                self.called += 1
            names[k] = self.called % NAMES
            self.called += 1
        before = np.zeros(0, int) if self.X is None else self.names
        self.changed = float(max(np.mean(~np.isin(names, before)), np.mean(~np.isin(before, names)) if len(before) else 1))
        edges = [(u, v, x) for (u, v), x in zip(ends, X)]
        self.X, self.ends, self.names, self.absent = X, np.array(ends), names, np.zeros(len(X))
        self.scale = np.percentile(_at(g, X).mean(1), [10, 95])
        self.thick = self._thick(X, g)
        self.turn, self.chains = knotwork.turns(edges, HALF), self._threads(edges)
        self._cross()
        self.weaves, self.born = self.weaves + 1, now
        self._colour(now)

    def _cross(self):
        """Where the strands cross: once on every thread, as near its middle as may be, and where they did before.
        That is the simplest knot that still has the whole net in it (one crossing for each thread, and from the
        crossings the net can be read back). A thread that alone holds two parts together, or ends loose, needs
        none, and nor does a ring by itself: its twist would come out by turning one side over. What is left can't be drawn with fewer crossings
        (Tait's rule for alternating knots), but for a thread that runs back to its own corner: it keeps its one, to show."""
        ends = [(self.ends[c[0][0]][0 if c[0][1] else 1], self.ends[c[-1][0]][1 if c[-1][1] else 0]) for c in self.chains]
        alone = _bridges(ends)
        many = np.bincount(np.unique(self.ends, return_inverse=True)[1].ravel())
        many = dict(zip(np.unique(self.ends).tolist(), many.tolist()))
        alone |= {k for k, (u, v) in enumerate(ends) if u == v and many[int(u)] == 2}          # a ring by itself
        did, self.crossed = getattr(self, "did", set()), np.zeros(len(self.X), bool)
        for k, chain in enumerate(self.chains):
            if k in alone:
                continue
            of = [i for i, _ in chain]
            far = np.abs(np.cumsum(_length(self.X[of])) - _length(self.X[of]) / 2 - _length(self.X[of]).sum() / 2)
            before = [j for j, i in enumerate(of) if self.names[i] in did]
            self.crossed[of[min(before or range(len(of)), key=lambda j: far[j])]] = True
        self.did = set(self.names[self.crossed].tolist())

    def _mend(self, threads, g, now, dt):
        """Has the net had a thread more, or less, than the braid for a while? Then lay it anew. True if so."""
        unit = self.side / 480
        mark = np.ones((self.side, self.side), np.uint8)
        cv2.polylines(mark, [np.rint(t[2][:, ::-1]).astype(np.int32).reshape(-1, 1, 2) for t in threads], False, 0)
        absent = _at(cv2.distanceTransform(mark, cv2.DIST_L2, 3), self.X).mean(1) > self.near
        self.absent = np.where(absent, self.absent + dt, np.maximum(self.absent - 2 * dt, 0))
        far, alone = self._from_ropes(), np.zeros((self.side, self.side), np.uint8)
        for _, _, path in threads:
            d = _at(far, path[None])[0]
            for a, b in _runs(d > .66 * self.near):
                if d[a:b].max() > self.near:
                    cv2.polylines(alone, [np.rint(path[a:b, ::-1]).astype(np.int32).reshape(-1, 1, 2)], False, 1, int(round(10 * unit)))
        self.lonely = np.where(alone > 0, self.lonely + dt, np.maximum(self.lonely - 2 * dt, 0)).astype(np.float32)
        self.untrue = self.untrue + dt if self.unfaithful() > self.unfaithful([t[2] for t in threads]) else 0.0
        long = [_length(self.X[[i for i, _ in c]]).mean() for c in self.chains]
        if max(self.absent.max(), self.lonely.max()) < CHANGED_S and self.untrue < UNTRUE_S and max(long) < 1.8 * self.look["every"] * unit:
            return False
        self.lonely[:], self.untrue = 0, 0.0
        self._lay(threads, g, now)
        return True

    def _colour(self, now):
        """A first braid: a colour for every rope, and a long one runs once through all of them. After
        that every point keeps the colour it had. New pieces take theirs from the rope they are tied into,
        and where two strands that cross have come to look alike, they slowly part."""
        self.back = None
        ropes, ways = self.strands(ways=True)
        total = sum(len(r) for r in ropes)
        self.back, hues, had, at = [False] * len(ropes), [None] * len(ropes), [None] * len(ropes), [None] * len(ropes)
        tint = np.full_like(self.tint, np.nan)
        for k in sorted(range(len(ropes)), key=lambda k: -len(ropes[k])):
            *w, go = points(ways[k])
            if np.nansum(self.tint[tuple(w)][:, 1] * go) < 0:
                self.back[k] = True
                *w, go = points(ways[k][::-1, ::-1])
            at[k], n = tuple(w), len(go)
            was = self.tint[at[k]][:, 0]
            had[k] = ~np.isnan(was)
            if had[k].any():
                old = np.where(had[k], np.exp(2j * np.pi * np.where(had[k], was, 0)), 0)
                near = np.zeros(n, complex)
                for s in (BLEND, 6 * BLEND, 36 * BLEND):
                    near = np.where(np.abs(near) > .1, near, _along(old, s))
                hues[k] = np.angle(near) / 2 / np.pi
            else:
                hues[k] = .58 + self.used * GOLD + (np.arange(n) / n if n > LONG * total else np.zeros(n))
                self.used += 1
            tint[at[k]] = np.stack([hues[k], go], -1)
        if not ropes:
            self.tint, self.hue, self.hues = tint, np.zeros(0), []
            return
        cut = np.cumsum([len(h) for h in hues])[:-1]
        hue, had, half, step = np.concatenate(hues), np.concatenate(had), *(np.concatenate([a[d] for a in at]) for d in (0, 1))
        if had.any():
            # Each crossing's two strands, in its middle.
            mid = np.flatnonzero(step == HALF)
            mid = mid[np.argsort(half[mid])]
            a, b = mid[::2], mid[1::2]
            here = np.zeros(len(hue))
            here[mid] = 1
            many = np.concatenate([_along(h, 2 * HALF) for h in np.split(here, cut)]) + 1e-6
            most = np.where(had, PART * min(now - self.coloured, 1.), .5)
            begun = hue.copy()
            for _ in range(6):
                d = (hue[a] - hue[b] + .5) % 1 - .5
                push = np.where(d < 0, -1, 1) * np.maximum(UNLIKE - np.abs(d), 0) / 2
                here[a], here[b] = push, -push
                far = np.concatenate([_along(h, 2 * HALF) for h in np.split(here, cut)]) / many
                hue = begun + np.clip(hue + far - begun, -most, most)
        self.hue, self.coloured = hue % 1, now
        for w, h in zip(at, np.split(self.hue, cut)):
            tint[w + (0,)] = h
        self.tint, self.hues = tint, [float(h[0]) for h in np.split(self.hue, cut)]

    # ── the braid ──
    def look_at(self, gray, now):
        """One more picture (a gray square of the water) at time `now`, s. True if it was woven or mended."""
        g = self._see(gray, now)
        if self.X is not None:
            self._slide(g)
        if self.X is not None and now - self.traced < FRESH_S:
            return False
        dt, self.traced = min(now - self.traced, 2 * FRESH_S), now
        whole = knotwork._relief(self.long, self.inside, self.fine).astype(np.float32)
        self.alike = float(np.corrcoef(whole[self.inside], g[self.inside])[0, 1])
        self.other = self.other + dt if self.alike < OTHER else 0.0
        if self.other >= GONE_S:                 # another pattern: the long look is of no use now
            self.long, whole = self.mean.copy(), g
        g = whole
        threads = self._fresh(g)
        if sum(len(t[2]) for t in threads) < 4 * self.look["every"] * self.side / 480:        # nothing to braid: keep the old one a moment, then let go
            self.empty += dt
            if self.X is not None and self.empty > CHANGED_S:
                self.X, self.hues = None, []
                return True
            return False
        self.empty = 0.0
        if self.X is None:
            self._lay(threads, g, now)
            return True
        self.wrong = self._disagrees(g, threads)
        return self._mend(threads, g, now, dt)

    def _fresh(self, g):
        """The threads of the picture, whole: (corner, corner, path). Only those between holes that the barcode calls real."""
        L, k = self.look, self.side / 480
        bars = knotwork.holes(g, self.inside)
        real = bars[:, 2] >= REAL
        if len(self.wells) and len(bars):
            # A hole that counted and still stands: wherever in it the darkest spot is now.
            still = bars[:, 2] >= STILL
            real[knotwork.cells(g, self.inside, bars[still, :2])[tuple(np.rint(self.wells[:, :2]).astype(int).T)]] = True
        self.bars, self.wells = bars, bars[real]
        if real.sum() < 2:
            return []
        threads = knotwork._edges(knotwork._net(g, self.inside, L["depth"], self.wells[:, :2]), L["merge"] * k, 1e9)
        while True:                              # a loose end walls nothing in
            many = collections.Counter(c for t in threads for c in t[:2])
            tied = [t for t in threads if many[t[0]] > 1 and many[t[1]] > 1]
            if len(tied) == len(threads):
                return threads
            threads = tied

    def strands(self, ways=False):
        """Its ropes: rows (y, x, half width, height). Till the next mend the same row is always the same
        place on the same rope. With `ways` also which half strands each runs along (knotwork.weave's names)."""
        if self.X is None:
            return ([], []) if ways else []
        loops, along = knotwork.weave([(0, 0, x) for x in self.X], self.thick, half=HALF, turn=self.turn, names=self.names, crossed=self.crossed,
                                      flipped=[self.flips.get(n, False) for n in self.names.tolist()])
        if self.back is not None:
            loops = [np.roll(l[::-1], 1, axis=0) if b else l for l, b in zip(loops, self.back)]
            along = [w[::-1, ::-1] if b else w for w, b in zip(along, self.back)]
        loops = [ndi.gaussian_filter1d(l, 1.1, axis=0, mode="wrap") if len(l) > 12 else l for l in loops]
        return (loops, along) if ways else loops

    def lift(self, flips):
        """Over and under as the water has it: for each crossing by name, whether the other strand goes over than by the
        weaving rule. True if a strand of the braid changes places."""
        here = set() if self.X is None else set(self.names[self.crossed].tolist())
        flips = {n: bool(up) for n, up in flips.items() if n in here}
        news = any(flips.get(n, False) != self.flips.get(n, False) for n in here)
        self.flips = flips
        if news:
            self.weaves, self.changed = self.weaves + 1, 0.0
        return news

    def rest(self):
        """The tone went off: keep the braid as it lies, and start afresh on the picture when it comes back."""
        self.mean = self.when = self.seen = self.long = None

    def age(self, now):
        return now - self.born if self.X is not None else 0.0

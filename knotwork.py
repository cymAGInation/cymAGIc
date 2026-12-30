"""The dish's pattern woven into knots.

The bright threads of the picture are traced as one connected net (the ridges
between its dark cells), and the net is woven the way Celtic knotwork is: two
strands run along every thread, cross in the middle of it, and turn the corner
into the next one. That always gives closed loops with no loose ends, each going
over, under, over, under.

What comes from the water: where the threads run, how thick each is (its
brightness), and the colour when a `hue` is given (phase_view.py gives the moment
of the cycle each spot lights up). What is only the weaving rule: that strands
come in pairs, and which goes over. So it draws the pattern as a knot; it does not
say that the water is knotted. (The knot points that are measured are in
phase_view.py's words.)

    weave_picture(gray, inside)   ->  RGB picture, crossings, loops
    trace(gray, inside)           ->  the loops themselves (live_weaver.py draws them in the browser)
"""
import math

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import h_minima, skeletonize
from skimage.segmentation import watershed

EIGHT = np.ones((3, 3), int)
AROUND = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
ASIDE = 1 << 15   # in weave()'s names: the two strands run side by side here
GRAIN = 4.0       # gray levels: a thread fainter than this against its surroundings is the camera's grain
# fine: smoothing (px); depth: how much darker a cell is than its rim; every: px between crossings;
# merge: corners closer than this are one; thin, wide: half a strand's width, faintest to brightest
PANEL = dict(fine=2.4, depth=.45, every=17, merge=6, thin=1.0, wide=2.7)
LIVE = dict(fine=2.2, depth=.28, every=17, merge=5, thin=.95, wide=3.5)
LACE = dict(fine=2.6, depth=.25, every=20, merge=5, thin=.9, wide=4.2)


def disc(n, frac=.93):
    y, x = np.mgrid[:n, :n] - (n - 1) / 2
    return np.hypot(x, y) <= frac * n / 2


def _soft(p, s, mode="nearest"):
    return ndi.gaussian_filter1d(p, s, axis=0, mode=mode)


def _even(p, step=1.):
    """The path (rows y, x, ...) at equal steps."""
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]
    t = np.linspace(0, d[-1], max(2, int(round(d[-1] / step)) + 1))
    return np.stack([np.interp(t, d, p[:, k]) for k in range(p.shape[1])], 1)


def _relief(pic, inside, fine):
    """How bright each spot is for its own surroundings."""
    water = inside.astype(np.float32)

    def blur(m, s):                      # of the water alone: the rim is not an edge
        return cv2.GaussianBlur(m * water, (0, 0), s) / np.maximum(cv2.GaussianBlur(water, (0, 0), s), 1e-3)
    m, n = pic.astype(np.float32), len(pic)
    few = max(1, n // 200)               # the wide blurs need no detail: done small
    small = cv2.resize(water, (n // few, n // few), interpolation=cv2.INTER_AREA)
    weight = np.maximum(cv2.GaussianBlur(small, (0, 0), .06 * n / few), 1e-3)

    def wide(m):
        m = cv2.resize(m * water, small.shape, interpolation=cv2.INTER_AREA)
        return cv2.resize(cv2.GaussianBlur(m, (0, 0), .06 * n / few) / weight, (n, n), interpolation=cv2.INTER_LINEAR)
    g = blur(m, fine)
    far = wide(m)
    return (g - far) / (np.sqrt(np.maximum(wide((g - far) ** 2), 0)) + .15 * g[inside].std() + GRAIN)


def holes(g, inside, least=.05):
    """The barcode of the picture's dark holes: rows (y, x of its darkest spot, length of its bar), the longest first.
    A bar goes from the bottom of the hole to the lowest place in the bright wall round it, where on the way up it
    runs together with a deeper one. The dish's edge is no wall. (GUDHI's cubical complex, as in the finder.)"""
    import gudhi
    few = max(1, len(g) // 240)                  # the relief is smooth: half the size will do
    n = len(g) // few
    small = cv2.resize(np.where(inside, g, -9).astype(np.float32), (n, n), interpolation=cv2.INTER_AREA) if few > 1 else np.where(inside, g, -9)
    small = small.astype(np.float64)
    whole = gudhi.CubicalComplex(top_dimensional_cells=small)
    whole.compute_persistence(min_persistence=least)
    pairs = whole.cofaces_of_persistence_pairs()[0]
    if not len(pairs) or not len(pairs[0]):
        return np.zeros((0, 3))
    born, gone = pairs[0].T
    y, x = np.unravel_index(born, small.shape, order="F")
    level = small.ravel(order="F")
    out = np.stack([(y + .5) * few - .5, (x + .5) * few - .5, level[gone] - level[born]], 1)
    return out[np.argsort(-out[:, 2])]


def cells(g, inside, wells):
    """Which of these holes (y, x) each spot of the picture belongs to: their number, or 0 for the first where there is none."""
    few = max(1, len(g) // 240)
    small = cv2.resize(np.where(inside, g, -9).astype(np.float32), (len(g) // few,) * 2, interpolation=cv2.INTER_AREA)
    marks = np.zeros(small.shape, np.int32)
    y, x = np.rint(np.asarray(wells) / few).astype(int).clip(0, len(small) - 1).T
    marks[y, x] = np.arange(1, len(marks[y, x]) + 1)
    water = cv2.resize(inside.astype(np.uint8), small.shape, interpolation=cv2.INTER_NEAREST) > 0
    marks[~water] = len(y) + 1
    of = watershed(np.where(water, small, small[water].min() - 1), marks)
    of = np.where(of > len(y), 1, of) - 1
    return cv2.resize(of.astype(np.float32), g.shape, interpolation=cv2.INTER_NEAREST).astype(int)


def _net(g, inside, depth, wells=None):
    """The threads as lines one pixel wide: the rims of the dark cells (of these `wells` (y, x), or of all deeper than `depth`)."""
    if wells is None:
        marks, _ = ndi.label(h_minima(np.where(inside, g, -9), depth), EIGHT)
    else:
        marks = np.zeros(g.shape, np.int32)
        y, x = np.rint(wells).astype(int).clip(0, len(g) - 1).T
        marks[y, x] = np.arange(1, len(wells) + 1)
    marks[~inside] = marks.max() + 1
    return skeletonize((watershed(np.where(inside, g, g[inside].min() - 1), marks, watershed_line=True) == 0) & inside)


def _is_thread(path, g, reach, by):
    """Is it brighter along the path than `reach` px to either side? Two seeds in one
    dark cell, or the rim, leave a line where the water has no thread."""
    d = _soft(np.gradient(path, axis=0), 2.)
    d /= np.hypot(*d.T)[:, None] + 1e-9
    at = lambda k: g[tuple(np.rint(path + k * reach * np.stack([d[:, 1], -d[:, 0]], 1)).astype(int).clip(0, len(g) - 1).T)].mean()
    return at(0) - max(at(1), at(-1)) > 0 and at(0) - (at(1) + at(-1)) / 2 > by


def _edges(lines, merge, every, real=lambda path: True):
    """The net as edges (corner, corner, path), long ones cut into pieces about `every` long."""
    sk = np.pad(lines, 1)
    corner = sk & (ndi.convolve(sk.astype(int), EIGHT, mode="constant") >= 4)
    where, count = ndi.label(corner, EIGHT)
    branch, many = ndi.label(sk & ~corner, EIGHT)
    same = list(range(count + 1))

    def root(i):
        while same[i] != i:
            i = same[i]
        return i
    ys, xs = np.nonzero(branch)
    order = np.argsort(branch[ys, xs], kind="stable")
    ys, xs = ys[order], xs[order]
    cut, kept = np.searchsorted(branch[ys, xs], np.arange(1, many + 2)), []
    for k in range(many):
        todo = set(zip(ys[cut[k]:cut[k + 1]].tolist(), xs[cut[k]:cut[k + 1]].tolist()))
        p = next((p for p in todo if sum((p[0] + a, p[1] + b) in todo for a, b in AROUND) <= 1), None) or next(iter(todo))
        path = []
        while p is not None:
            path.append(p)
            todo.discard(p)
            p = next(((p[0] + a, p[1] + b) for a, b in AROUND if (p[0] + a, p[1] + b) in todo), None)
        ends = [next((int(where[q[0] + a, q[1] + b]) for a, b in AROUND if where[q[0] + a, q[1] + b]), 0) for q in (path[0], path[-1])]
        if ends[0] and ends[1] and len(path) < merge:
            same[root(ends[0])] = root(ends[1])
        elif len(path) >= merge and real(np.array(path, float) - 1):
            kept.append((np.array(path, float) - 1, ends))
    same = np.array([root(i) for i in range(count + 1)])
    ys, xs = np.nonzero(where)
    k = same[where[ys, xs]]
    n = np.bincount(k, minlength=count + 1) + 1e-9
    at = list(np.stack([np.bincount(k, ys, count + 1) / n - 1, np.bincount(k, xs, count + 1) / n - 1], 1))
    out = []
    for path, ends in kept:
        ring = not ends[0] and not ends[1] and np.hypot(*(path[0] - path[-1])) < 4
        ids = []
        for q, e in zip((path[0], path[-1]), ends):
            if ring and ids:
                ids.append(ids[0])
            elif e:
                ids.append(int(same[e]))
            else:
                ids.append(len(at))
                at.append(q)
        path = _even(np.concatenate([[at[ids[0]]], path, [at[ids[1]]]]))
        path = _soft(path, min(4., len(path) / 5))
        path[0], path[-1] = at[ids[0]], at[ids[1]]
        path = _even(path)
        parts = max(3 if ring else 1, int(round(len(path) / every)))
        stops = np.linspace(0, len(path) - 1, parts + 1).astype(int)
        names = [ids[0]] + list(range(len(at), len(at) + parts - 1)) + [ids[1]]
        at += [path[s] for s in stops[1:-1]]
        out += [(names[j], names[j + 1], path[stops[j]:stops[j + 1] + 1]) for j in range(parts) if stops[j + 1] > stops[j]]
    return out


def _halves(edges, half):
    """Every edge from each of its ends to its middle: end x (half + 1) x (y, x). End e of edge i is number 2i + e."""
    many = np.array([len(e[2]) for e in edges])
    first = np.r_[0, np.cumsum(many)[:-1]]
    every = np.concatenate([e[2] for e in edges])
    at = first[:, None] + np.linspace(0, 1, 2 * half + 1) * (many[:, None] - 1)
    low = np.minimum(np.floor(at).astype(int), (first + np.maximum(many - 2, 0))[:, None])
    path = every[low] + (at - low)[..., None] * (every[np.minimum(low + 1, len(every) - 1)] - every[low])
    return np.stack([path[:, :half + 1], path[:, ::-1][:, :half + 1]], 1).reshape(-1, half + 1, 2)


def turns(edges, half=8):
    """For every edge end, the next one round the same corner. This alone says which loops there are."""
    out = _halves(edges, half)
    corner = np.array([c for e in edges for c in e[:2]])
    d = out[:, half // 2] - out[:, 0]
    order = np.lexsort((np.arctan2(d[:, 0], d[:, 1]), corner))
    group = np.flatnonzero(np.r_[True, np.diff(corner[order]) != 0])
    after = np.arange(1, len(order) + 1)
    after[np.r_[group[1:], len(order)] - 1] = group         # the last one's next is the first
    turn = np.empty(len(order), int)
    turn[order] = order[after]
    return turn


def weave(edges, thick, apart=1.75, half=8, turn=None, names=None, crossed=None, flipped=None):
    """Closed loops: rows (y, x, half width, height), height +1 where it goes over and -1 under.

    Round every corner a strand runs from the middle of one edge to the middle of the
    next one round. It goes over where it starts and under where it ends; at the middle of
    an edge it carries on, at the same height, on the other side. So heights always alternate.
    Half an edge is `half` steps. `turn` (from turns()) keeps the same loops while the edges move.
    `crossed`, yes or no for every edge: along the others the two strands run side by side, and over and
    under alternate from one crossing to the next. `flipped`, yes or no for every edge: at that crossing the other
    strand goes over than by that rule.
    `names`, a number for every edge: also returns, for each loop, which half edges it runs along: a row
    (coming, going) for every 2 half + 1 points. They come to a corner from the middle (steps half .. 0) and go
    on (0 .. half - 1), and the number is 4 name + 2 end + side, + ASIDE where the strands don't cross."""
    if not edges:
        return [] if names is None else ([], [])
    out = _halves(edges, half)
    turn = turns(edges, half) if turn is None else np.asarray(turn)
    over = np.ones(len(edges), bool) if crossed is None else np.asarray(crossed, bool)
    go = ndi.gaussian_filter1d(np.gradient(out, axis=1), 1., axis=1, mode="nearest")
    go /= np.hypot(go[..., 0], go[..., 1])[..., None] + 1e-9
    thick = np.repeat(np.asarray(thick, float), 2)
    aside = np.where(np.repeat(over, 2)[:, None], np.sin(np.pi / 2 * np.clip(np.arange(half, -1, -1) / (.8 * half), 0, 1)), 1.)
    beside = (apart * thick[:, None] * aside)[..., None] * np.stack([go[..., 1], -go[..., 0]], -1)
    ending = np.empty(len(turn), int)
    ending[turn] = np.arange(len(turn))
    width = np.broadcast_to(thick[:, None, None], (len(thick), half + 1, 1))
    piece = np.concatenate([np.concatenate([out - beside, width], -1)[:, ::-1], np.concatenate([out + beside, width], -1)[turn]], 1)
    height = np.broadcast_to(np.cos(np.pi * np.linspace(0, 1, 2 * half + 2))[None, :, None], piece.shape[:2] + (1,))
    piece = np.concatenate([piece, height], -1)
    if names is not None:
        called = 2 * (2 * np.repeat(np.asarray(names), 2) + np.tile([0, 1], len(edges))) + ASIDE * ~np.repeat(over, 2)
        called = np.stack([called, called[turn] + 1], 1)
    turn, ending, crosses, done, loops, ways = turn.tolist(), ending.tolist(), over.tolist(), set(), [], []
    for start in range(len(turn)):
        if start in done:
            continue
        run, back, now, turned = [], [], start, False
        while now not in done:
            done.add(now)
            run.append(now)
            back.append(turned)
            end = now if turned else turn[now]              # it comes to the middle of this edge: over it if turned, else under;
            if crosses[end >> 1]:                           # and on, the other way along
                turned = not turned
            now = ending[end ^ 1] if turned else end ^ 1
        run, back = np.array(run), np.array(back)
        loop = piece[run]
        loop[back] = loop[back, ::-1]
        loop = loop[:, :-1].reshape(-1, 4)
        if crossed is not None:
            step = 2 * half + 1
            on = np.where(back, np.asarray(turn)[run], run) >> 1                # the edge in whose middle each piece begins
            meets = np.flatnonzero(over[on])                                    # the pieces that begin at a crossing
            loop[:, 3] = 0
            for m in meets:                                 # high or low just at the crossing, level between
                near = np.arange(-step + 1, step)
                rows = (m * step + near) % len(loop)
                rise = (-1 if back[m] != (flipped is not None and bool(flipped[on[m]])) else 1) * np.cos(np.pi / 2 * near / step)
                loop[rows, 3] = np.where(np.abs(rise) > np.abs(loop[rows, 3]), rise, loop[rows, 3])
        loops.append(loop)
        if names is not None:
            way = called[run]
            way[back] = way[back, ::-1]
            ways.append(way)
    return loops if names is None else (loops, ways)


def rope(loop, step):
    """One loop smoothed, at equal steps: rows (y, x, half width, height), its end joining its start."""
    b = _even(np.concatenate([loop, loop[:1]]), step)[:-1]
    return _soft(b, 2.7 / step, "wrap") if len(b) > 12 else b


def _draw(pic, loops, hue, inside, back, step=.9):
    n, rows = len(pic), []
    m = pic.astype(np.float32)
    lo, hi = np.percentile(m[inside], [1, 99.7])
    m = np.clip((m - lo) / max(hi - lo, 20.), 0, 1) * 255 * back
    im = np.stack([m * .62, m * .72, m], -1) * inside[..., None]
    for loop in loops:
        if len(loop) >= 8:
            b = rope(loop, step)
            g = np.gradient(b[:, :2], axis=0)
            rows.append(np.c_[b, g / (np.hypot(*g.T)[:, None] + 1e-9)])
    if not rows:
        return im.astype(np.uint8)
    A = np.concatenate(rows)
    w, height = A[:, 2:3], A[:, 3]
    r = int(math.ceil(w.max() + 1.5))
    off = np.stack([a.ravel() for a in np.mgrid[-r:r + 1, -r:r + 1]], 1)
    q = np.rint(A[:, None, :2]) + off[None]
    v = q - A[:, None, :2]
    d = np.hypot(v[..., 0], v[..., 1])
    across = v[..., 0] * A[:, 5:6] - v[..., 1] * A[:, 4:5]
    # A round rope: its height is where it is in the weave plus its own roundness; the highest wins the pixel.
    z = height[:, None] * 4 + w * .5 + np.sqrt(np.maximum(1 - (d / w) ** 2, 0)) * 1.3 - (d > w) * 1.4
    I, J = np.nonzero((d <= w + 1.2) & (q >= 0).all(-1) & (q < n).all(-1))
    order = np.argsort(z[I, J], kind="stable")
    I, J = I[order], J[order]
    y, x = q[I, J].astype(int).T
    side = np.clip(across[I, J] / w[I, 0], -1, 1)
    h, s = hue(A[:, 0], A[:, 1], n) if hue else (np.full(len(A), .12), np.full(len(A), .15))
    hsv = np.stack([h * 179, s * 255, np.full(len(A), 255.)], -1).astype(np.uint8)
    col = cv2.cvtColor(hsv[None], cv2.COLOR_HSV2RGB)[0].astype(np.float32)[I]
    light = np.sqrt(np.maximum(1 - (side + .25) ** 2, 0)) * .7 + .3
    col = col * (light * (.68 + .16 * (height[I] + 1)))[:, None] + (np.maximum(light - .9, 0) * 700)[:, None]
    col[d[I, J] > w[I, 0] - .15] = (4, 4, 8)
    im[y, x] = np.clip(col, 0, 255)
    return im.astype(np.uint8)


def trace(gray, inside=None, n=None, look=PANEL):
    """The weave of a square picture as lines: (the picture n x n, the water, loops, crossings)."""
    n = n or len(gray)
    inside = disc(n) if inside is None else cv2.resize(inside.astype(np.uint8), (n, n), interpolation=cv2.INTER_NEAREST) > 0
    pic = cv2.resize(gray, (n, n), interpolation=cv2.INTER_AREA if len(gray) > n else cv2.INTER_CUBIC)
    g = _relief(pic, inside, look["fine"])
    edges = _edges(_net(g, inside, look["depth"]), look["merge"], look["every"],
                   lambda path: _is_thread(path, g, 2.5 * look["fine"], .3 * look["depth"]))
    if not edges:
        return pic, inside, [], 0
    bright = np.array([g[tuple(e[2].astype(int).clip(0, n - 1).T)].mean() for e in edges])
    lo, hi = np.percentile(bright, [10, 95])
    thick = look["thin"] + (look["wide"] - look["thin"]) * np.clip((bright - lo) / (hi - lo + 1e-9), 0, 1) ** 1.3
    thick = np.minimum(thick, np.maximum(look["thin"], np.array([len(e[2]) for e in edges]) / 5.))
    return pic, inside, weave(edges, thick), len(edges)


def weave_picture(gray, inside=None, n=None, hue=None, back=.35, look=PANEL):
    """gray: a square picture of the dish; inside: the water (bool, the same size).
    hue(y, x, n) -> (hue 0..1, colour strength 0..1) at points of the n x n answer.
    Returns (RGB picture n x n, crossings, closed loops)."""
    pic, inside, loops, crossings = trace(gray, inside, n, look)
    return _draw(pic, loops, hue, inside, back), crossings, len(loops)

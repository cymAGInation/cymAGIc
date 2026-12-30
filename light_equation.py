"""The pattern you see, as one equation.

The camera's steady picture of the water (the look the braid is traced from: about 4.5 s of
pictures averaged, carried along with the water) written as a sum of the dish's own wave shapes,

    light(r, theta) = c + sum_i  a_i J_m(k r) cos m(theta - theta_i),     J_m'(k R) = 0,

the shapes a round dish with a free edge has (Bessel modes). A plain least-squares fit, so there is
nothing to guess and nothing to jump: one picture has one answer. The biggest are kept and
fitted again together.

It is an equation for the light, not for the water's height. live_fit.py looks for the height; from
one camera looking straight down that is not settled: at 44 Hz on 2026-12-30 its light matched the
camera 0.03, and a full simulation of the lamp's light found unlike waters that fitted equally well.
This one matches looks it has not seen 0.67-0.79 (slow light and dark across the dish taken out), and
other patterns' looks 0.16 at most (more for 40 and 41.5 Hz, which are alike).

How fine, and how many, goes with the tone: the water's waves are shorter at a higher one. (With one
fineness for all, right at 40 Hz, 62 Hz came out as a blur: Jeff, "its not really getting anything for
62 hz". Its ladder of bars is there at 0.57-0.66, where it was 0.47-0.52. Live on
2026-12-30 it followed 25, 36, 47, 56, 62, 70 and 90 Hz about as well as the water stayed like itself.)

Few shapes on purpose: Jeff wants smooth, glossy waves that match the water and the braid. With 160
shapes up to k R = 58 the match was 0.85-0.90, but it drew spots and specks, not waves.
"""
import math

import cv2
import numpy as np
from scipy import linalg, special

import faraday

SIDE = 136           # px the picture is fitted at (its half is the water's radius)
INSIDE = .93         # the share of the radius it is fitted in, as the braid's
FINEST = 60.0        # no shape finer than this k R: about 19 waves across the dish
WAVES = 1.5          # shapes up to this many times as fine as the water's own wave
SHAPES = 26          # how many are kept at 40 Hz; at another tone as many more or fewer as waves fit in the dish
LEAST, MOST = 30, 110
COARSEST = 36.0      # but always shapes up to this k R: at 25 Hz the dish shows close rings, finer than its slow wave (0.82 with them, 0.19 without)
EVEN = .6            # this much of the slow light and dark across the dish is taken out before the fit ...
SLOW = .45           # ... slow: over more than this share of a wave
DISH_MM, DEEP_MM = 36.8, 5.0          # the dish's radius and the water's depth
STAY = .7            # one that is kept gives way only to one with 1/STAY of its strength
RIDGE = 1e-3
SAME = .98           # an equation whose drawing is this like the last one told is not told again
SOFT = .0085         # the picture is softened by this share of its width: finer than any shape


def shapes():
    """Every (m, k R) of the dish up to FINEST; (0, 0) is the even light."""
    out = [(0, 0.0)]
    for m in range(int(FINEST) + 2):
        out += [(m, float(j)) for j in special.jnp_zeros(m, int(FINEST / math.pi) + 3) if j <= FINEST]
    return out


class LightEquation:
    def __init__(self, side=SIDE):
        self.side = side
        y, x = (np.mgrid[:side, :side] - (side - 1) / 2) / (side / 2)
        r, th = np.hypot(x, y), np.arctan2(y, x)
        self.inside = r <= INSIDE
        r, th = r[self.inside], th[self.inside]
        self.shapes, cols, self.at = shapes(), [], []           # at: each shape's columns
        fine = np.linspace(0, 1, 3000)
        for m, j in self.shapes:
            J = np.interp(r, fine, special.jv(m, j * fine)) if j else np.ones_like(r)
            here = [J * np.cos(m * th), J * np.sin(m * th)] if m else [J]
            self.at.append(list(range(len(cols), len(cols) + len(here))))
            cols += here
        self.B = np.array(cols, np.float32)                     # shape x place
        self.size = np.sqrt((self.B ** 2).mean(1)).astype(float)        # their own strengths, to compare them by
        self.G = (self.B @ self.B.T).astype(float)
        self.fine = np.array([j for _, j in self.shapes])
        self.hz = None
        w = cv2.GaussianBlur(self.inside.astype(np.float32), (0, 0), .07 * side)
        self.weight = np.maximum(w, .2)
        self.tune(40.0)
        self.forget()

    def tune(self, hz):
        """The tone: how fine its waves are says how fine the equation is."""
        hz = min(max(float(hz), 15.0), 150.0)
        if self.hz is not None and abs(hz - self.hz) < .25:
            return
        self.hz = hz
        wave = 2 * math.pi / faraday.faraday_mm(hz, DEEP_MM) * DISH_MM             # its k R
        of_40 = 2 * math.pi / faraday.faraday_mm(40.0, DEEP_MM) * DISH_MM
        self.may = np.flatnonzero(self.fine <= max(COARSEST, min(FINEST, WAVES * wave)))
        self.many = int(min(max(round(SHAPES * (wave / of_40) ** 2), LEAST), MOST, len(self.may) - 1))
        self.cols = np.array([q for i in self.may for q in self.at[i]])
        self.all = self._factor(self.cols)
        self.slow = SLOW * math.pi / wave * self.side
        self.under = np.maximum(cv2.GaussianBlur(self.inside.astype(np.float32), (0, 0), self.slow), .15)
        self.kept = []

    def _factor(self, cols):
        return linalg.cho_factor(self.G[np.ix_(cols, cols)] + np.diag(RIDGE * len(self.B[0]) * self.size[cols] ** 2))

    def forget(self):
        self.kept = []               # the shapes in the equation now
        self.told = None             # what was last said: (version, dict)
        self.version = getattr(self, "version", 0)

    def _picture(self, look):
        p = cv2.resize(np.asarray(look, np.float32), (self.side, self.side), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(p, (0, 0), SOFT * self.side)[self.inside].astype(float)

    def _evened(self, p):
        f = np.zeros((self.side, self.side), np.float32)
        f[self.inside] = p - p.mean()
        return p - EVEN * (cv2.GaussianBlur(f, (0, 0), self.slow) / self.under)[self.inside]

    def _detail(self, v):
        """v without the slow light and dark across the dish."""
        f = np.zeros((self.side, self.side), np.float32)
        f[self.inside] = v - v.mean()
        return (f - cv2.GaussianBlur(f, (0, 0), .07 * self.side) / self.weight)[self.inside]

    def match(self, v, look):
        """How alike a drawing (from draw()) and a picture are: 1 the same, 0 nothing in common."""
        a, b = self._detail(v), self._detail(self._picture(look))
        a, b = a - a.mean(), b - b.mean()
        return float(a @ b / (math.sqrt(float((a @ a) * (b @ b))) or 1.0))

    def fit(self, look):
        """The equation of a picture: (shapes kept, their numbers, the drawing)."""
        p = self._evened(self._picture(look))
        to = (self.B @ p.astype(np.float32)).astype(float)
        c = np.zeros(len(self.G))
        c[self.cols] = linalg.cho_solve(self.all, to[self.cols])
        c *= self.size
        strong = np.array([math.hypot(*c[i]) for i in self.at])
        strong[0] = np.inf                                       # the even light always
        for i in self.kept:
            strong[i] /= STAY
        kept = sorted(np.argsort(-strong)[:self.many + 1].tolist())
        cols = np.array([q for i in kept for q in self.at[i]])
        a = np.zeros(len(self.G))
        a[cols] = linalg.cho_solve(self._factor(cols), to[cols])
        return kept, a[cols], (a.astype(np.float32) @ self.B).astype(float)

    def read(self, look):
        """Take in a look; returns what to tell: {n, base, shapes: [[m, k R, cos part, sin part]...],
        match}, the same object while the pattern is the same."""
        kept, a, v = self.fit(look)
        self.kept = kept
        if self.told is not None:
            u, w = self.seen - self.seen.mean(), v - v.mean()
            if float(u @ w) / (math.sqrt(float((u @ u) * (w @ w))) or 1.0) > SAME:
                return self.told
        rows, q = [], 0
        for i in kept:
            m, j = self.shapes[i]
            n = len(self.at[i])
            if j:
                rows.append([m, round(j, 3), round(float(a[q]), 1), round(float(a[q + 1]), 1) if n > 1 else 0.0])
            else:
                base = round(float(a[q]), 1)
            q += n
        size = {(m, round(j, 3)): self.size[self.at[i][0]] for i, (m, j) in enumerate(self.shapes)}
        rows.sort(key=lambda t: -math.hypot(t[2], t[3]) * size[t[0], t[1]])
        self.version += 1
        self.seen = v
        self.told = {"n": self.version, "base": base, "shapes": rows, "match": round(self.match(v, look), 2)}
        return self.told

    def draw(self, told):
        """The picture the told numbers make, from the numbers alone."""
        y, x = (np.mgrid[:self.side, :self.side] - (self.side - 1) / 2) / (self.side / 2)
        r, th = np.hypot(x, y)[self.inside], np.arctan2(y, x)[self.inside]
        v = np.full(len(r), told["base"])
        fine = np.linspace(0, 1, 3000)
        for m, j, c, s in told["shapes"]:
            v = v + np.interp(r, fine, special.jv(m, j * fine)) * (c * np.cos(m * th) + s * np.sin(m * th))
        return v

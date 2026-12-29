"""How much of a mandala is the pattern? (2026-12-27)

A kaleidoscope picture comes back to itself two ways: when it is turned by one
petal, and when it is flipped over a line through its middle. Both are read off
the pattern, with everything that is the same all the way round (rings) taken
out first:

    turn     the share of the picture that repeats after 1/n of a circle, the best n of 2 to 14
    mirror   how well it matches itself flipped, over the best line
    score    the mean of the two

The coarsest layout (one side against the other, or two broad lobes) counts
against a picture and never for it: broad stripes, blobs and squashed rings
match themselves turned by half and flipped without being a mandala. With it
counted, the ring-like 50.0 Hz photo of 12-19 scored as high as 43.0 Hz's star.

At 41.5 Hz on 12-27 the dish made a clear two-sided kaleidoscope (score about
0.56) and the finder left it for a calmer drive, then locked a jumble (0.35):
nothing in it could tell the two apart. Of eleven clear mandalas in the gallery
the lowest reads 0.47 and the middle one 0.57; of ten rings, stripes and
jumbles the highest reads 0.48 and the middle one 0.27 (harness/symmetry_test.py).
45.1 Hz the same afternoon, a ten-petal star not used to set any of this: 0.46.

It says nothing about whether there IS a pattern: flat water shows the lamp's
ring of dots, which is as even as anything can be. Ask only of a formed pattern.
"""
import collections
import cv2
import numpy as np


class Symmetry:
    N = 270                    # pictures are read at this size
    BLUR = 2.0                 # the shape's layout counts, not the single threads (px at N)
    REACH = 0.74               # of the dish's mask: inside the lamp's ring and the wall's waves
    HOLE = 1 / 6               # of that: the middle, too small to have an angle
    MARGIN = 1.08              # update()'s square reaches this far past the mask, as pattern_lines does
    CLEAR = 0.45               # a clear mandala or kaleidoscope from here
    EVERY_S = 0.5
    latest = None              # dict(t, hz, amp, score, turn, fold, mirror)

    def __init__(self):
        k = np.arange(1, 91)
        self._folds = np.arange(2, 15)
        self._turns = np.cos(2 * np.pi * k[None, :] / self._folds[:, None])
        self._looks = collections.deque(maxlen=40)
        self._middle = None    # where the pattern's middle was last, so the next look is quick

    def _at(self, g, dx, dy, reach):
        c = self.N / 2
        polar = cv2.warpPolar(g, (48, 180), (c + dx, c + dy), reach * c, cv2.WARP_POLAR_LINEAR)
        polar = polar[:, int(round(48 * self.HOLE)):]
        F = np.fft.fft(polar - polar.mean(0), axis=0)
        whole = float((np.abs(F) ** 2).sum()) + 1e-6
        F[1:3] = F[-2:] = 0.0                               # the coarse layout: in the whole only
        power = (np.abs(F) ** 2).sum(1)
        half = power[1:91].copy()
        half[:89] *= 2.0                                    # each wave and its twin
        turn = (self._turns @ half) / whole
        mirror = float(np.real(np.fft.ifft((F ** 2).sum(1))).max()) * len(F) / whole
        i = int(np.argmax(turn))
        return 0.5 * (mirror + float(turn[i])), float(turn[i]), int(self._folds[i]), mirror

    def read(self, square, reach=REACH, near=None):
        """(score, turn, fold, mirror) of a square picture centred on the dish.
        reach: how much of the square's half-width the pattern is read over."""
        g = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY) if square.ndim == 3 else square
        g = cv2.resize(g, (self.N, self.N), interpolation=cv2.INTER_AREA).astype(np.float32)
        g = cv2.GaussianBlur(g, (0, 0), self.BLUR)
        steps = (-1.5, 0.0, 1.5) if near is not None else (-4.5, -3.0, -1.5, 0.0, 1.5, 3.0, 4.5)
        mx, my = near if near is not None else (0.0, 0.0)
        best, middle = None, (0.0, 0.0)
        for dx in steps:
            for dy in steps:
                at = (max(-4.5, min(4.5, mx + dx)), max(-4.5, min(4.5, my + dy)))
                r = self._at(g, at[0], at[1], reach)
                if best is None or r[0] > best[0]:
                    best, middle = r, at
        self._middle = middle
        return best

    def update(self, gray, cx, cy, r, hz, amp, t):
        """Read the dish at (cx, cy, r) camera pixels in a full camera picture."""
        last = self.latest
        if last is not None and t - last["t"] < self.EVERY_S and last["hz"] == hz and last["amp"] == amp:
            return last
        R = r * self.MARGIN
        x0, y0, x1, y1 = int(round(cx - R)), int(round(cy - R)), int(round(cx + R)), int(round(cy + R))
        H, W = gray.shape[:2]
        sq = gray[max(y0, 0):min(y1, H), max(x0, 0):min(x1, W)]
        if sq.size == 0 or r < 40:
            return None
        pad = (max(-y0, 0), max(y1 - H, 0), max(-x0, 0), max(x1 - W, 0))
        if any(pad):
            sq = cv2.copyMakeBorder(sq, *pad, cv2.BORDER_REPLICATE)
        near = self._middle if last is not None and last["hz"] == hz else None
        score, turn, fold, mirror = self.read(sq, self.REACH / self.MARGIN, near)
        self.latest = dict(t=t, hz=hz, amp=amp, score=score, turn=turn, fold=fold, mirror=mirror)
        self._looks.append((t, hz, amp, score))
        return self.latest

    def lately(self, hz, amp, t, seconds=6.0):
        """The mean score of the last few looks at this note and drive, or None.
        One look flickers (0.4 to 0.7 within ten seconds at 41.5 Hz)."""
        v = [s for (when, h, a, s) in self._looks
             if h == hz and abs(a - amp) < 1e-6 and t - when <= seconds]
        return float(np.mean(v)) if len(v) >= 3 else None

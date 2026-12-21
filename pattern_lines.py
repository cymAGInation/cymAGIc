"""Is there a pattern on the water? Read from its lines (2026-12-19).

A formed pattern bends the lamp's ring into fine threads all over the water.
Flat water shows only the lamp's dots, and the wall's rings stretch those dots
into thick smears. So the reading asks two things of one camera picture:

    fineness   the light's detail at thread size against its detail at smear size
    cover      the share of the water with threads in it

definition = how far the fineness is from rings (0) to threads (1), times cover.

It replaces the daisy count, which read full patterns as 0.02-0.1 (45.6, 48.2,
54.3 Hz on 12-18 and 12-19) and rings as 0.95. RINGS and THREADS come from the
labelled 42 Hz pictures of 12-14 alone (rings 0.28-0.32, pattern 0.50-0.54);
harness/pattern_lines_test.py checks every other saved picture against them.
"""
import cv2
import numpy as np


class PatternLines:
    N = 540                        # pictures are read at this size, so thread size means the same thing
    MARGIN = 1.08                  # the square reaches this far past the dish's mask
    WATER = 0.68                   # inside the lamp's ring of dots (of the square's half)
    RINGS, THREADS = 0.30, 0.50    # fineness of the wall's rings, and of a formed pattern
    CELL = 20.0                    # threads cover the water this far around them (px at N)
    THREAD = 12.0                 # a thread stands this far above its surroundings (grey levels)
    EVERY_S = 0.4
    latest = None                  # dict(t, hz, definition, fineness, cover)

    def __init__(self):
        y, x = np.mgrid[:self.N, :self.N]
        c = self.N / 2
        self._water = np.hypot(x - c, y - c) < self.WATER * c
        self._k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    def read(self, square):
        """(definition, fineness, cover) of one square picture of the dish."""
        g = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY) if square.ndim == 3 else square
        g = cv2.resize(g, (self.N, self.N), interpolation=cv2.INTER_AREA).astype(np.float32)
        a, b, c, d = (cv2.GaussianBlur(g, (0, 0), s) for s in (0.8, 2.0, 5.0, 12.0))
        size = lambda z: float(np.sqrt((z[self._water] ** 2).mean()))
        fineness = size(a - b) / (size(b - c) + size(c - d) + 3.0)
        threads = (cv2.morphologyEx(a, cv2.MORPH_TOPHAT, self._k) > self.THREAD).astype(np.float32)
        dense = (cv2.blur(threads, (25, 25)) > 0.15).astype(np.uint8)
        # Cover is the water within a cell of the threads, not only where they
        # lie thick. At 32.5 Hz (12-21) the cells are big and their calm middles
        # read as bare: a full, still pattern scored 0.36-0.58, under the
        # carrier's 0.5, so it never locked and the gallery never kept it.
        near = cv2.distanceTransform(1 - dense, cv2.DIST_L2, 5) <= self.CELL
        cover = float(near[self._water].mean())
        kind = min(1.0, max(0.0, (fineness - self.RINGS) / (self.THREADS - self.RINGS)))
        return kind * cover, fineness, cover

    def update(self, gray, cx, cy, r, hz, t):
        """Read the dish at (cx, cy, r) camera pixels in a full camera picture."""
        if self.latest is not None and t - self.latest["t"] < self.EVERY_S and self.latest["hz"] == hz:
            return self.latest
        R = r * self.MARGIN
        x0, y0, x1, y1 = int(round(cx - R)), int(round(cy - R)), int(round(cx + R)), int(round(cy + R))
        H, W = gray.shape[:2]
        sq = gray[max(y0, 0):min(y1, H), max(x0, 0):min(x1, W)]
        if sq.size == 0 or r < 40:
            return None
        pad = (max(-y0, 0), max(y1 - H, 0), max(-x0, 0), max(x1 - W, 0))
        if any(pad):                                # the dish near the picture's edge
            sq = cv2.copyMakeBorder(sq, *pad, cv2.BORDER_REPLICATE)
        d, f, c = self.read(sq)
        self.latest = dict(t=t, hz=hz, definition=d, fineness=f, cover=c)
        return self.latest

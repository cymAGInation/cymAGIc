"""Experimental spatial measurements; never a controller or a physics label.

Trace bright ridges, measure the fraction belonging to branched components,
and compare traces a second apart. Rings can persist without being branched;
reflections can branch too. These are evidence to inspect, not a definition
of resonance. All history is bounded RAM and is discarded on context changes.
"""
from collections import deque

import cv2
import numpy as np
from skimage.filters import sato
from skimage.morphology import skeletonize

# Line strength that counts as a line when the silent dish has not been seen
# yet. From Jeff's screenshots: silent water's 90th percentile was 2-3, formed
# patterns' 15-22. Once the dish has been seen with the tone off, its own
# reading replaces this.
DEFAULT_FLOOR = 7.5
SILENT_MARGIN = 2.5


def overlap(a, b, tolerance=1):
    """Symmetric trace overlap with a pixel tolerance; empty isn't stable."""
    if not a.any() or not b.any():
        return None
    kernel = np.ones((2 * tolerance + 1,) * 2, np.uint8)
    near_a = cv2.dilate(a.astype(np.uint8), kernel).astype(bool)
    near_b = cv2.dilate(b.astype(np.uint8), kernel).astype(bool)
    return float(0.5 * (near_b[a].mean() + near_a[b].mean()))


def line_strength(gray):
    """How line-like each pixel is (bright ridges), in image units."""
    g = cv2.GaussianBlur(np.asarray(gray, dtype=np.float32), (0, 0), 1.0)
    return sato(g, sigmas=[2, 3], black_ridges=False)


def dish_mask(shape):
    h, w = shape
    y, x = np.ogrid[:h, :w]
    # Exclude the meniscus/rim; this also makes the omitted region visible.
    return (x - (w - 1) / 2) ** 2 + (y - (h - 1) / 2) ** 2 < (min(h, w) * .43) ** 2


def trace_web(gray, floor=DEFAULT_FLOOR, strength=None):
    """Return spatial evidence without using motion, scores or drive history.

    The lines are followed with a ridge filter, which keeps the dim joins
    between bright crests. Thresholding brightness alone broke a connected
    mandala into fragments and read a diamond lattice the same as flat water.
    """
    mask = dish_mask(np.shape(gray))
    ridge = line_strength(gray) if strength is None else strength
    binary = (ridge > floor) & mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), 8)
    keep = np.zeros(count, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 12
    trace = skeletonize(keep[labels])
    # Crossing number, rather than neighbour count: diagonal stair-steps
    # along an unbranched line must not count as junctions.
    p = np.pad(trace, 1)
    ring = [p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:],
            p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]]
    crossings = sum((~ring[i] & ring[(i + 1) % 8]).astype(np.uint8) for i in range(8))
    junctions = trace & (crossings >= 3)
    _, components = cv2.connectedComponents(trace.astype(np.uint8), 8)
    branch_ids = np.unique(components[junctions])
    branched = trace & np.isin(components, branch_ids)
    connected = float(branched.sum() / trace.sum()) if trace.any() else 0.0
    nj, _ = cv2.connectedComponents(junctions.astype(np.uint8), 8)
    return dict(trace=trace, junctions=junctions, mask=mask,
                connected=connected, junction_count=max(0, nj - 1),
                web=float(branched.sum() / mask.sum()),
                coverage=float(trace.sum() / mask.sum()))


class OrganisationObserver:
    """Passive observer at at most 5 Hz. No files, labels, or actuator calls.

    Return similarity is measured only after a commanded level has been held
    for a second. This is an observation, not proof of recovery or settling.
    Mixed tones invalidate amplitude-return comparisons.
    """
    def __init__(self):
        self.context = None
        self.history = deque(maxlen=16)
        self.visits = deque(maxlen=24)
        self.latest = None
        self.last_t = None
        self.amp = None
        self.since = None
        self.visit_trace = None
        self.return_trace = None
        self.image = None

    def floor(self):
        """The line floor from this dish with the tone off, once seen.

        The silent dish is learned pixel by pixel: what is line-like there
        with the tone off (the lamp's reflections in the meniscus, a scratch)
        is scenery, and a line has to rise above the scenery at its own
        place. A single number for the whole dish could not do this: on
        2026-11-12 the reflection ring read 15-30 while the open water read
        about 1, so the silent dish set the floor at 32.6, above every formed
        pattern (15-22), and nothing was ever traced.

        Returns (floor, background map or None, measured). The background is
        each pixel's low end over the silent readings, and the floor is the
        low end of their leftover noise, so water still ringing down after a
        stop raises neither."""
        quiet = getattr(self, "silent", None)
        if not quiet or len(quiet) < 5:
            return DEFAULT_FLOOR, None, False
        if getattr(self, "_bg_n", None) != getattr(self, "_silent_added", 0):
            stack = np.stack(list(quiet))
            bg = np.percentile(stack, 20, axis=0).astype(np.float32)
            m = dish_mask(bg.shape)
            noise = [float(np.percentile((s - bg)[m], 90)) for s in stack]
            self._bg = bg
            self._bg_floor = max(1.0, SILENT_MARGIN * float(np.percentile(noise, 20)))
            self._bg_n = getattr(self, "_silent_added", 0)
        return self._bg_floor, self._bg, True

    def update(self, gray, now, amplitude, context, mixed=False):
        key = (context, bool(mixed), gray.shape)
        if key != self.context or (self.last_t is not None and now - self.last_t > 2):
            quiet = getattr(self, "silent", None)
            added = getattr(self, "_silent_added", 0)
            def view(c):       # context is (frequency, mask...) in the app
                return tuple(c[1:]) if isinstance(c, (tuple, list)) else None
            same_view = self.context is not None and self.context[2] == key[2] \
                and view(self.context[0]) == view(context)
            self.__init__()
            self.context = key
            # The silent dish does not depend on the frequency; keep it unless
            # the camera view itself changed.
            keep = same_view and quiet is not None
            # 30 silent maps at 5 a second: six seconds of the still dish.
            self.silent = quiet if keep else deque(maxlen=30)
            self._silent_added = added if keep else 0
            if not keep:
                self._bg_n = None
        if self.last_t is not None and now - self.last_t < .19:
            return self.latest
        self.last_t = now
        self.image = np.asarray(gray, dtype=np.uint8).copy()
        strength = line_strength(gray)
        if amplitude <= 0 and not mixed:
            self.silent.append(strength.astype(np.float32))
            self._silent_added = getattr(self, "_silent_added", 0) + 1
        floor, background, measured = self.floor()
        if background is not None:
            strength = strength - background
        sample = trace_web(gray, floor, strength)
        # Line strength above the silent dish, averaged over the dish: one
        # number that keeps growing as lines sharpen and spread, with no
        # floor and no cap (the threshold sweep reads it).
        sample['line'] = float(np.clip(strength, 0, None)[sample['mask']].mean())
        sample.update(floor=floor, floor_measured=measured)
        sample.update(lasting=None, return_match=None)
        old = [s for t, s in self.history if .9 <= now - t <= 1.4]
        if old:
            sample['lasting'] = overlap(sample['trace'], old[-1])
        self.history.append((now, sample['trace']))
        if self.amp is None or abs(amplitude - self.amp) > 1e-6:
            if self.visit_trace is not None and not mixed:
                self.visits.append((self.amp, self.visit_trace))
            self.return_trace = next((s for a, s in reversed(self.visits)
                                      if abs(a - amplitude) <= 1e-5), None)
            self.amp, self.since = amplitude, now
            self.visit_trace = None
        if not mixed and now - self.since >= 1:
            self.visit_trace = sample['trace'].copy()
            if self.return_trace is not None:
                sample['return_match'] = overlap(sample['trace'], self.return_trace)
        self.latest = sample
        return sample

    def status(self):
        if self.latest is None:
            return 'Web measurements: waiting for camera'
        s = self.latest
        def percent(v):
            return '—' if v is None else f'{100 * v:.0f}%'
        return (f"Web (experimental; observing only): web covers {100 * s['web']:.1f}% of dish"
                f"  |  branched trace {percent(s['connected'])}"
                f"  |  trace retained over 1 s {percent(s['lasting'])}"
                f"  |  junctions {s['junction_count']}"
                f"  |  trace area {percent(s['coverage'])}"
                f"  |  return similarity {percent(s['return_match'])}"
                f"  |  line floor {s['floor']:.1f} "
                f"({'silent dish' if s['floor_measured'] else 'default; not yet seen silent'})")

    def render(self, gray):
        rgb = cv2.cvtColor(self.image if self.image is not None else np.asarray(gray, dtype=np.uint8),
                           cv2.COLOR_GRAY2RGB)
        if self.latest is not None:
            s = self.latest
            rgb[~s['mask']] //= 3
            rgb[s['trace']] = (50, 240, 180)
            dots = cv2.dilate(s['junctions'].astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            rgb[dots] = (255, 100, 210)
        return rgb

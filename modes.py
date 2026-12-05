"""The cymatic as mathematics: which solutions of the wave equation the dish
allows at a frequency, and which of them the water is showing.

No prediction and no learning. This is analysis.

THE DISH'S MODES
The surface of water in a round dish of radius R, in polar coordinates, is a
sum of the modes

    eta_mn(r, theta, t) = J_m(k_mn r) cos(m theta + phi) cos(omega t)

J_m is the Bessel function of order m. m counts the nodal diameters (the
pattern repeats m times around the dish) and n the nodal circles. Water
cannot flow through the wall but may rise and fall there, so the slope
across the wall is zero (Neumann):  J_m'(k_mn R) = 0,  k_mn = j'_mn / R,
where j'_mn is the n-th zero of J_m'.

The drive at f makes the Faraday pattern oscillate at f/2, and the water's
dispersion relation (faraday.py) fixes the wavenumber k_F a wave of that
frequency has. So at a given drive frequency the dish can only stand in the
modes whose k_mn lies near k_F: a short list of (m, n), computed here from
the Bessel zeros. That list is what the dish can draw at that frequency.

WHAT THE CAMERA SHOWS
The camera sees light reflected off the slope of the surface, the same for
a crest and a trough, so a mode that repeats m times around shows a picture
that repeats 2m times. Two modes m1 and m2 standing together also show their
sum and difference, m1 + m2 and |m1 - m2|. The picture is unwrapped around
the dish's centre and its angular Fourier series taken: the energy at each
order q says how strongly the picture repeats q times around. Order 0 is
everything that is the same all the way round: rings.

So the analysis reads: the orders the picture carries, and which of the
dish's allowed modes those orders are the signature of.

What is assumed, and may be off: the wall condition (a pinned contact line
would shift the zeros), R (the mask is set by eye), and that the lamp is
even all the way round (a ring of LEDs adds an order of its own to rings).
"""
import math

import cv2
import numpy as np
from scipy import special

import faraday


def dish_modes(drive_hz, radius_mm=20.0, depth_mm=5.0, tol=0.06, m_max=24):
    """(kR, [(m, n, j'_mn), ...]): the Faraday wavenumber times the radius,
    and the dish's modes within `tol` of it, nearest first."""
    kR = 2.0 * math.pi * radius_mm / faraday.faraday_mm(drive_hz, depth_mm)
    out = []
    for m in range(m_max + 1):
        n_zeros = int(kR / math.pi) + 3
        zeros = special.jnp_zeros(m, n_zeros)
        if m == 0:
            # scipy leaves out J_0'(0) = 0, the flat surface; its first
            # listed zero is the mode with one nodal circle.
            pass
        for n, j in enumerate(zeros, start=1):
            if abs(j - kR) / kR <= tol:
                out.append((m, n, float(j)))
    out.sort(key=lambda mode: abs(mode[2] - kR))
    return kR, out


class ModeAnalyzer:
    RES = 192
    NR, NT = 64, 256
    INNER = 0.74             # of the mask radius: inside the lamp's ring of reflections
    ORDERS = 40
    EVERY_S = 0.5

    def __init__(self, dish_mm=40.0, depth_mm=5.0):
        self.radius_mm = dish_mm / 2.0
        self.depth_mm = depth_mm
        self.view = None
        self.silent = None       # the silent dish, unwrapped (running mean)
        self.silent_n = 0
        self.centre = np.zeros(2)   # the pattern's centre, as an offset from the mask's (px)
        self.power = None        # angular power by order, smoothed
        self.latest = None
        self._last = -1e9
        self._modes = {}

    # ── unwrap the dish around a centre ──
    def unwrap(self, crop, offset=(0.0, 0.0)):
        g = np.asarray(crop, dtype=np.float32)
        if g.shape != (self.RES, self.RES):
            g = cv2.resize(g, (self.RES, self.RES), interpolation=cv2.INTER_AREA)
        hp = g - cv2.GaussianBlur(g, (0, 0), self.RES / 8.0)
        rr = (np.arange(self.NR) + 0.5) / self.NR * self.INNER * (self.RES / 2.0)
        tt = np.arange(self.NT) * 2.0 * math.pi / self.NT
        c = (self.RES - 1) / 2.0
        mx = (c + offset[0] + rr[:, None] * np.cos(tt)[None, :]).astype(np.float32)
        my = (c + offset[1] + rr[:, None] * np.sin(tt)[None, :]).astype(np.float32)
        return cv2.remap(hp, mx, my, cv2.INTER_LINEAR), rr

    def angular_power(self, polar, rr):
        """Energy at each order q: how strongly the picture repeats q times
        around the centre (area-weighted over the radius)."""
        c = np.fft.rfft(polar, axis=1) / self.NT
        p = (np.abs(c) ** 2 * rr[:, None]).sum(axis=0)
        p[1:] *= 2.0
        return p[:self.ORDERS + 1]

    def set_dish_mm(self, dish_mm, tolerance=0.05):
        """A new water diameter (mm), measured from the pattern by the
        finder's size readout. The allowed modes depend on it, so the ones
        worked out per frequency are dropped. True when it changed."""
        if not dish_mm or dish_mm <= 0 or abs(float(dish_mm) / (2.0 * self.radius_mm) - 1.0) < tolerance:
            return False
        self.radius_mm = float(dish_mm) / 2.0
        self._modes = {}
        return True

    def modes_for(self, drive_hz):
        key = round(float(drive_hz), 1)
        if key not in self._modes:
            self._modes[key] = dish_modes(drive_hz, self.radius_mm, self.depth_mm)
        return self._modes[key]

    # ── per frame ──
    def update(self, crop, drive_hz, amplitude, t, view=None, mixed=False):
        if view != self.view:
            self.view = view
            self.silent, self.silent_n, self.power = None, 0, None
            self.centre = np.zeros(2)
            self.latest = None
        if amplitude <= 0 and not mixed:
            pol, _ = self.unwrap(crop)
            self.silent_n += 1
            self.silent = pol if self.silent is None else \
                self.silent + (pol - self.silent) / min(self.silent_n, 40)
            self.power = None
            return self.latest
        if self.silent is None or self.silent_n < 8 or not drive_hz or t - self._last < self.EVERY_S:
            return self.latest
        self._last = t
        # The pattern's own centre: the mask is set by eye, and a picture
        # unwrapped off-centre smears every order into its neighbours and
        # into order 1 (a lopsided picture). Of the nine centres a step
        # around the current one, keep the one with the least order 1.
        best = None
        for dx in (-1.5, 0.0, 1.5):
            for dy in (-1.5, 0.0, 1.5):
                off = self.centre + (dx, dy)
                pol, rr = self.unwrap(crop, off)
                p = self.angular_power(pol - self.silent, rr)
                lop = p[1] / (p.sum() + 1e-12)
                if best is None or lop < best[0]:
                    best = (lop, off, p)
        self.centre = np.clip(self.centre + 0.3 * (best[1] - self.centre), -12.0, 12.0)
        p = best[2]
        self.power = p if self.power is None else self.power + 0.25 * (p - self.power)
        total = float(self.power.sum()) + 1e-12
        share = self.power / total
        kR, allowed = self.modes_for(drive_hz)
        seen = [(int(q), float(share[q])) for q in np.argsort(share[2:])[::-1][:4] + 2]
        # What each order is the signature of. A mode repeating m times shows
        # as order 2m; two modes standing together show m1 + m2 and |m1 - m2|.
        # Single modes first, then pairs, nearest to the Faraday wavenumber
        # first (the list is already in that order). None: no allowed mode
        # or pair gives that order (the lamp's LEDs on rings, for one).
        def explain(q):
            for m, n, _j in allowed:
                if m >= 1 and 2 * m == q:
                    return f"({m},{n})"
            for m, n, _j in allowed:
                # The same mode's next harmonic, but only under a stronger
                # first one: a harmonic is never louder than what it echoes.
                if m >= 1 and 4 * m == q and share[2 * m] > share[q]:
                    return f"({m},{n}) again"
            for i, (m1, n1, _a) in enumerate(allowed):
                for m2, n2, _b in allowed[i + 1:]:
                    if m1 + m2 == q or abs(m1 - m2) == q:
                        return f"({m1},{n1})+({m2},{n2})"
            return None
        named = []
        for m, n, j in allowed:
            if m >= 1 and 2 * m <= self.ORDERS:
                named.append((float(share[2 * m]), m, n, j))
        named.sort(reverse=True)
        self.latest = dict(
            kR=kR, allowed=allowed, rings=float(share[0]),
            seen=[(q, sh, explain(q)) for q, sh in seen],
            named=[(m, n, j, sh) for sh, m, n, j in named[:3]],
            wavelength_mm=faraday.faraday_mm(drive_hz, self.depth_mm),
            centre=(float(self.centre[0]), float(self.centre[1])))
        return self.latest

    def status(self, drive_hz=None):
        s = self.latest
        if s is None:
            if drive_hz:
                kR, allowed = self.modes_for(drive_hz)
                return (f"Modes at {drive_hz:.0f} Hz: kR {kR:.1f}; the dish allows "
                        + " ".join(f"({m},{n})" for m, n, _j in allowed[:8]))
            return "Modes: waiting for the silent dish"
        allowed = " ".join(f"({m},{n})" for m, n, _j in s["allowed"][:6])
        seen = "; ".join(f"{q}-fold {100 * sh:.0f}% = {why or 'no mode'}" for q, sh, why in s["seen"])
        return (f"Modes: wavelength {s['wavelength_mm']:.1f} mm, kR {s['kR']:.1f}; dish allows {allowed}"
                f"  |  picture: rings {100 * s['rings']:.0f}%; {seen}")

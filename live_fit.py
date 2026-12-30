"""Live vision: the water's equation, fitted to every picture.

The camera can't see the water's height. It sees the lamp's LEDs reflected
in the water. Flat water shows them as a ring of short arcs near the wall
(on Jeff's 73 mm dish, at the foot of the meniscus). A patch of water tilted
by slope s shows what flat water shows a little way off, at

    y = x + D * grad(eta)(x)                (D: the lamp's height)

so the camera's picture is the silent dish's light, moved place by place by
the water's slope (the same law cymatic_sim.Camera draws with). The water
itself can only take the dish's own shapes at half the drive frequency:

    eta = sum_i  c_i * J_m(k r) cos/sin(m theta),   J_m'(k R) = 0,  k near
                                                    the Faraday wavenumber

so a picture is explained by a handful of numbers c_i. This module finds
them on every picture:

  1. The lamp, measured: the silent dish (tone off a couple of seconds),
     averaged. Its brightest blobs lying on one circle are the LEDs; the
     rest is the floor (its loose flecks included, which move and are not
     light).
  2. Each picture's light: what is brighter than the floor's brightest
     flecks.
  3. The fit: start from the last picture's answer (and its mirror image,
     because the water is at the other end of its swing half a cycle
     later), redraw the light the camera would see from that water, and
     nudge the numbers until the redraw matches (Gauss-Newton on the
     redraw, blurred coarse to fine so a glint that is a little off still
     pulls the right way). It locks on as the pattern grows from flat
     water, where only one or two shapes are present. When the match is
     lost (a new frequency, the pattern switching), it finds the pattern
     again from the current picture: every shape, turned and sized, tried
     alone, the best one taken as the start. Never from random numbers.
  4. The answer: the shapes held over the recent pictures, each with its
     height and angle, written as the water's equation, and the redraw
     beside the camera so anyone can see whether it matches.

When the water is curved enough to fold the lamp's light (most real
patterns), the camera shows daisies: a dark disc ringed with spokes. Over
one exposure each LED's reflection runs along a streak, and as the swing
grows the streaks run in towards a point where the water is level (a
crest, a trough or a saddle), stopping short of it. So each daisy is a
place where the water's slope is zero, and its disc's size says how curved
the water is there. These are read from the picture first (_daisies), and
the shapes solved for directly from them (_level_solve: slope zero at the
daisies is a linear condition on the numbers c), in both bands the water
could answer in (Faraday waves at half the drive, or waves at the drive
itself); the band whose own level points fall on the camera's daisies,
without adding many the camera doesn't show, is the one read. The redraw is
then the exact picture of that water (_lit_redraw): each place lit for the
share of the exposure in which the lamp's ring is seen there.

Watch-only: nothing here steers the drive. Heights assume the lamp is
LEVER_MM above the water; a different height scales every height by the
same factor and changes no shape or angle.

Live: saving this file moves the finder's running fitter onto the new code
(live.py), keeping what it has measured.
"""
import collections
import math

import cv2
import numpy as np
from scipy import special

import faraday


class LiveFit:
    WATER = 0.90         # the water's share of the crop's half-width (as faraday.py)
    WORK = 128           # the fit's picture, px across the crop
    SHOW = 200           # the shown pictures, px across
    BAND = 0.10          # the shapes: within this of the Faraday wavenumber
    SILENT_LOOKS = 6     # silent pictures averaged for the lamp
    QUIET_S = 2.0        # tone off this long before the water counts as silent
    EVERY_S = 0.1        # one fit at most this often
    LEVER_MM = 200.0     # the lamp's height above the water (height scale only)
    BLURS = (8.0, 4.0, 2.0, 1.2)     # px at WORK size, coarse to fine
    ITERS = (2, 3, 3, 2)
    MARGIN = 0.08        # the redraw must beat flat water's by this to count as locked
    MIN_MATCH = 0.35     # and match the camera at least this well
    _locked_t = -1e9
    RELOCK_S = 4.0       # a full search for the pattern at most this often (it takes ~0.3 s)
    HOLD = 0.2           # how fast the held shape follows new pictures
    HOLD_S = 10.0        # the top of the swing: from the matching pictures this recent
    _lamp_t = -1e9
    _daisy_t = -1e9
    _daisy_reads = None
    _dk = None
    _geo = None
    _geo_t = -1e9
    _geo_latest = None
    _geo_seen_t = -1e9
    _band_votes = None
    _lock_votes = None

    def __init__(self, dish_mm=40.0, depth_mm=5.0):
        self.radius_mm = float(dish_mm) / 2.0
        self.depth_mm = float(depth_mm)
        self._new_radius = None
        self._bases = {}
        self._last_t = -1e9
        self._reset(None)

    # ── the dish's size and the view ──
    def set_dish_mm(self, dish_mm, tolerance=0.05):
        if not dish_mm or dish_mm <= 0 or abs(float(dish_mm) / (2.0 * self.radius_mm) - 1.0) < tolerance:
            return False
        self._new_radius = float(dish_mm) / 2.0       # taken up by the fitting thread
        return True

    def _reset(self, view):
        self.view = view
        self._silent = []
        self._off_since = None
        self.lamp = None
        self._forget()

    def _forget(self):
        """Back to not knowing the pattern (new frequency, new size)."""
        self._hz = None
        self._c = None            # the last picture's numbers
        self._good = None         # the last numbers that matched
        self._shape = None        # the held shape: the numbers' direction
        self._sizes = collections.deque()    # (t, size) of recent matching pictures
        self._last_search = -1e9
        self._win = (1.0, 1.0)    # where in the swing the last picture's exposure was
        self.latest = None
        self._daisy_t = -1e9      # the daisies (level points) read from recent pictures
        self._daisy_reads = []
        self._geo = None          # the shape held from them
        self._geo_t = -1e9
        self._geo_latest = None
        self._geo_seen_t = -1e9
        self._band_votes = []     # which band each recent look found best
        self._lock_votes = []     # whether each recent look locked
        self._board = []          # the guesses at this pattern, each tested on every look
        self._shown = None        # the one of them that is shown

    # ── the lamp ──
    def _measure_lamp(self, S):
        """From the silent dish (grey, full resolution): the LEDs, the floor,
        and the light the fit moves about."""
        n = S.shape[0]
        c = (n - 1) / 2.0
        yy, xx = np.mgrid[:n, :n].astype(np.float32)
        rr = np.hypot(xx - c, yy - c)
        Rw = self.WATER * n / 2.0
        water = rr < Rw
        vals = S[water]
        hi = max(float(np.percentile(vals, 99.5)), float(np.median(vals)) + 60.0)
        b = ((S >= hi) & water).astype(np.uint8)
        nb, lab, st, cen = cv2.connectedComponentsWithStats(b)
        area_min = max(4, int((n / 900.0) ** 2 * 12))
        blobs = [(cen[i], st[i, 4], i) for i in range(1, nb) if st[i, 4] >= area_min]
        keep = []
        ring = None
        if len(blobs) >= 6:
            pts = np.array([p for p, a, i in blobs], float)
            wts = np.array([a for p, a, i in blobs], float)
            ok = np.ones(len(pts), bool)
            for _ in range(6):
                A = np.c_[2 * pts[ok], np.ones(ok.sum())]
                sol = np.linalg.lstsq(A * wts[ok, None], (pts[ok] ** 2).sum(1) * wts[ok], rcond=None)[0]
                ctr, rad = sol[:2], math.sqrt(max(sol[2] + (sol[:2] ** 2).sum(), 1.0))
                new = np.abs(np.hypot(*(pts - ctr).T) - rad) < 0.06 * rad
                if new.sum() < 6 or (new == ok).all():
                    ok = new if new.sum() >= 6 else ok
                    break
                ok = new
            if ok.sum() >= 6:
                ring = (ctr, rad)
                keep = [blobs[j][2] for j in np.flatnonzero(ok)]
        if not keep:
            keep = [i for p, a, i in blobs]
        leds = np.isin(lab, keep).astype(np.uint8)
        grow = max(3, int(round(n / 150.0)))
        leds_wide = cv2.dilate(leds, np.ones((grow, grow), np.uint8))
        small = max(1, n // 450)
        S8 = np.clip(S, 0, 255).astype(np.uint8)
        if small > 1:
            fl = cv2.inpaint(cv2.resize(S8, (n // small, n // small), interpolation=cv2.INTER_AREA),
                             cv2.resize(leds_wide, (n // small, n // small), interpolation=cv2.INTER_NEAREST) * 255,
                             3, cv2.INPAINT_TELEA)
            floor = cv2.resize(fl, (n, n), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            floor = np.where(leds_wide > 0, floor, S)
        else:
            floor = cv2.inpaint(S8, leds_wide * 255, 3, cv2.INPAINT_TELEA).astype(np.float32)
        # The floor's brightest flecks: anything brighter than this is light.
        fleck = float(np.percentile(floor[water & (leds_wide == 0)], 99.7))
        light = np.clip(S - fleck, 0, None) * (leds_wide > 0) * water
        lamp = {"n": n, "fleck": fleck, "count": len(keep), "leds": None,
                "ring": None if ring is None else float(np.hypot(*(ring[0] - c)) / Rw),
                "ring_r": None if ring is None else float(ring[1] / Rw)}
        if ring is not None:
            lamp["leds"], lamp["arcs"], lamp["spot"] = self._leds(lab, keep, ring, c, Rw)
            lamp["count"] = len(lamp["leds"])
        lamp["measured"] = light
        lamp["floor_show"] = cv2.resize(floor, (self.SHOW, self.SHOW), interpolation=cv2.INTER_AREA)
        self._lamp_light(lamp)
        return lamp

    LED_MM = 0.8         # an LED's spot in flat water (Gaussian width), when the meniscus hides it
    OUT_MM = 1.5         # how far past its squeezed arc an LED's flat-water spot sits

    def _leds(self, lab, keep, ring, c, Rw):
        """The LEDs from the bright blobs on the ring: pieces of one LED (an
        arc the meniscus broke up) joined by angle. Each LED: (angle, radius
        as a share of the water's). Flat water shows a round spot for an LED;
        a meniscus squeezes it into a thin arc along the wall, hiding where
        its spot would be: then the spot is put just past the arc."""
        ys, xs = np.nonzero(np.isin(lab, keep))
        ang = np.arctan2(ys - c, xs - c)
        rad = np.hypot(xs - c, ys - c)
        order = np.argsort(ang)
        ang, rad, ids = ang[order], rad[order], lab[ys, xs][order]
        # split where the angle jumps (more than 4 degrees with no light)
        gaps = np.flatnonzero(np.diff(ang) > math.radians(4.0))
        groups = np.split(np.arange(len(ang)), gaps + 1)
        if len(groups) > 1 and (ang[0] + 2 * math.pi - ang[-1]) <= math.radians(4.0):
            groups[0] = np.concatenate([groups[-1], groups[0]])
            groups = groups[:-1]
        leds, tang, radial = [], [], []
        for g in groups:
            if len(g) < 3:
                continue
            z = np.exp(1j * ang[g]).mean()
            a0 = math.atan2(z.imag, z.real)
            r0 = float(rad[g].mean())
            leds.append((a0, r0 / Rw))
            d = np.angle(np.exp(1j * (ang[g] - a0)))
            tang.append(float(np.std(d * r0)))
            radial.append(float(np.std(rad[g])) + 0.5)
        arcs = bool(leds) and float(np.median(np.array(tang) / np.array(radial))) > 2.0
        spot = None if arcs else float(np.median(radial)) / Rw
        return leds, arcs, spot

    def _lamp_light(self, lamp):
        """The light the fit moves about, at the fit's and the shown sizes,
        and blurred for the fit: the LEDs as round spots where flat water
        would show them (or, with no ring of LEDs found, the silent
        picture's bright light as it is)."""
        out = {}
        for name, size in (("work", self.WORK), ("show", self.SHOW)):
            if lamp.get("leds"):
                Rw = self.WATER * size / 2.0
                ppm = Rw / self.radius_mm
                cc = (size - 1) / 2.0
                yy, xx = np.mgrid[:size, :size].astype(np.float32)
                img = np.zeros((size, size), np.float32)
                if lamp["arcs"]:
                    sig = self.LED_MM * ppm
                    out_px = self.OUT_MM * ppm
                else:
                    sig = max(0.5, lamp["spot"] * Rw)
                    out_px = 0.0
                for a0, r0 in lamp["leds"]:
                    r = r0 * Rw + out_px
                    x0, y0 = cc + r * math.cos(a0), cc + r * math.sin(a0)
                    img += np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2.0 * sig * sig))
                out[name] = 255.0 * np.clip(img, 0, 1)
            else:
                out[name] = cv2.resize(lamp["measured"], (size, size), interpolation=cv2.INTER_AREA)
        lamp["work"], lamp["show"] = out["work"], out["show"]
        lamp["radius_mm"] = self.radius_mm
        lamp["blurred"] = {}
        for s in self.BLURS:
            L = cv2.GaussianBlur(lamp["work"], (0, 0), s)
            lamp["blurred"][s] = (L, cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3) / 8.0,
                                  cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3) / 8.0)

    # ── the dish's shapes ──
    def _basis(self, hz):
        key = (round(hz, 2), round(self.radius_mm, 3))
        b = self._bases.get(key)
        if b is not None:
            return b
        R = self.radius_mm
        kF = 2.0 * math.pi / faraday.faraday_mm(hz, self.depth_mm)
        kR = kF * R
        modes = []
        for m in range(int(kR * (1 + self.BAND)) + 3):
            for nn, j in enumerate(special.jnp_zeros(m, int(kR / math.pi) + 4), start=1):
                if abs(j / kR - 1.0) <= self.BAND:
                    modes.append((m, nn, float(j)))
        n = self.WORK
        c = (n - 1) / 2.0
        Rw = self.WATER * n / 2.0
        mm = R / Rw                                       # mm per work px
        yy, xx = np.mgrid[:n, :n].astype(np.float64)
        x, y = (xx - c) * mm, (yy - c) * mm
        r, th = np.hypot(x, y), np.arctan2(y, x)
        water = r < R
        cols, gxs, gys, names = [], [], [], []
        for m, nn, j in modes:
            k = j / R
            J = special.jv(m, k * r)
            dJ = k * special.jvp(m, k * r)
            Jr = np.where(r > 1e-9, J / np.maximum(r, 1e-9), 0.5 * k if m == 1 else 0.0)
            for orient in ((0,) if m == 0 else (0, 1)):
                ang = np.cos(m * th) if orient == 0 else np.sin(m * th)
                dang = -m * np.sin(m * th) if orient == 0 else m * np.cos(m * th)
                phi = J * ang
                norm = math.sqrt(float(np.mean(phi[water] ** 2))) or 1.0     # 1 mm RMS per unit
                d_r, d_t = dJ * ang / norm, Jr * dang / norm
                cols.append(np.where(water, phi / norm, 0.0))
                gxs.append(np.where(water, d_r * np.cos(th) - d_t * np.sin(th), 0.0))
                gys.append(np.where(water, d_r * np.sin(th) + d_t * np.cos(th), 0.0))
                names.append((m, nn, orient, k))
        fit = r < 0.99 * R
        b = {"names": names, "kR": kR, "k": kF, "fit": fit,
             "px": xx[fit].astype(np.float32)[None], "py": yy[fit].astype(np.float32)[None],
             "Phi": np.stack(cols, -1).astype(np.float32).reshape(n * n, -1) if cols else np.zeros((n * n, 0), np.float32),
             "Gx": np.stack(gxs, -1).astype(np.float32).reshape(n * n, -1) if gxs else np.zeros((n * n, 0), np.float32),
             "Gy": np.stack(gys, -1).astype(np.float32).reshape(n * n, -1) if gys else np.zeros((n * n, 0), np.float32),
             "lever": self.LEVER_MM / mm}                   # slope -> work px
        idx = np.flatnonzero(fit.ravel())
        b["Gx_fit"], b["Gy_fit"] = b["Gx"][idx], b["Gy"][idx]
        # each shape pair, for the search: (m, n) -> (column of cos, column of sin or None)
        pairs = {}
        for i, (m, nn, orient, k) in enumerate(names):
            pairs.setdefault((m, nn), [None, None])[orient] = i
        b["pairs"] = pairs
        self._bases[key] = b
        return b

    # ── the redraw and the fit ──
    # The camera's shutter is open while the water swings: one picture is
    # the light of every instant of part of the swing, piled up. An LED
    # seen through a patch that tilts more and more over the exposure
    # traces a line, not a dot; around a crest or trough, whose curvature
    # grows and shrinks, the whole ring of LEDs traces a sunburst. So a
    # picture is redrawn as the water at SAMPLES instants, from swing s_a to
    # s_b (each between -1 and 1: where in the swing the exposure began and
    # ended), the light of each instant added up, then clipped as the
    # camera clips (an LED is far brighter than white, so a glint that
    # crosses a place for part of the exposure still shows bright).
    SAMPLES = 6
    SWING = (-1.0, -0.6, -0.2, 0.2, 0.6, 1.0)
    BRIGHT = 4.0         # how far past white an LED's light goes in one exposure

    def _swing(self, win):
        a, z = win
        return np.linspace(a, z, self.SAMPLES) if a != z else np.full(1, a)

    def _windows(self):
        return [(a, z) for a in self.SWING for z in self.SWING if a <= z]

    def _warp(self, b, c, blur, sv, grads=False):
        L, Lx, Ly = self.lamp["blurred"][blur]
        lev = b["lever"]
        gx = (lev * (b["Gx_fit"] @ c)).astype(np.float32)[None]
        gy = (lev * (b["Gy_fit"] @ c)).astype(np.float32)[None]
        m = 0.0
        ax = ay = 0.0
        for s in sv:
            mx, my = b["px"] + float(s) * gx, b["py"] + float(s) * gy
            m = m + cv2.remap(L, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[0]
            if grads:
                ax = ax + float(s) * cv2.remap(Lx, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[0]
                ay = ay + float(s) * cv2.remap(Ly, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[0]
        k = self.BRIGHT / 255.0 / len(sv)
        e = np.exp(-k * m)
        w = 1.0 - e                                   # the camera's clipping
        if not grads:
            return w
        return w, k * e * ax, k * e * ay

    @staticmethod
    def _gain(o, w):
        """The redraw's brightness and offset that best match (never a
        negative brightness: light is light)."""
        wm, om = float(w.mean()), float(o.mean())
        var = float(((w - wm) ** 2).mean())
        beta = max(0.0, float(((w - wm) * (o - om)).mean()) / var) if var > 1e-9 else 0.0
        return beta, om - beta * wm

    def _cost(self, b, c, obs, blur, sv):
        w = self._warp(b, c, blur, sv)
        beta, alpha = self._gain(obs[blur], w)
        r = obs[blur] - (beta * w + alpha)
        return float(r @ r) + self._ridge(b, obs, blur) * float(c @ c)

    def _ridge(self, b, obs, blur):
        """A small pull towards less water: of two equally good answers, the
        calmer one."""
        return 1e-3 * float(obs[blur].var()) * len(obs[blur])

    def _gauss_newton(self, b, c, obs, blur, iters, sv):
        lev = b["lever"]
        Gx, Gy = b["Gx_fit"], b["Gy_fit"]
        lam = 1e-2
        ridge = self._ridge(b, obs, blur)
        w, wx, wy = self._warp(b, c, blur, sv, grads=True)
        beta, alpha = self._gain(obs[blur], w)
        r = obs[blur] - (beta * w + alpha)
        cost = float(r @ r) + ridge * float(c @ c)
        for _ in range(iters):
            bb = beta if beta > 0 else float(obs[blur].std()) * 4.0 + 1.0
            J = (bb * lev) * (wx[:, None] * Gx + wy[:, None] * Gy)
            H = J.T @ J
            g = J.T @ r - ridge * c
            dH = np.diag(H).copy() + ridge
            for _try in range(4):
                step = np.linalg.solve(H + np.diag(lam * dH + ridge), g)
                c2 = c + step
                w2, wx2, wy2 = self._warp(b, c2, blur, sv, grads=True)
                beta2, alpha2 = self._gain(obs[blur], w2)
                r2 = obs[blur] - (beta2 * w2 + alpha2)
                cost2 = float(r2 @ r2) + ridge * float(c2 @ c2)
                if cost2 < cost:
                    c, w, wx, wy, beta, alpha, r, cost = c2, w2, wx2, wy2, beta2, alpha2, r2, cost2
                    lam = max(lam / 3.0, 1e-4)
                    break
                lam *= 5.0
            else:
                break
        return c

    def _ncc(self, b, c, obs, blur, sv):
        w = self._warp(b, c, blur, sv)
        o = obs[blur]
        a, z = o - o.mean(), w - w.mean()
        den = math.sqrt(float((a @ a) * (z @ z)))
        return float(a @ z) / den if den > 0 else 0.0

    def _best_window(self, b, c, obs, blur):
        """Where in the swing this picture's exposure was, for this water."""
        return min(self._windows(), key=lambda win: self._cost(b, c, obs, blur, self._swing(win)))

    def _search(self, b, obs):
        """The pattern found from this picture alone: every shape, turned
        and sized, tried by itself on the coarse redraw over a whole swing.
        Returns the best numbers (None if nothing beats flat water)."""
        blur = self.BLURS[0]
        N = len(b["names"])
        sv = self._swing((-1.0, 1.0))
        best = (self._cost(b, np.zeros(N), obs, blur, sv), None)
        amps = np.geomspace(0.01, 3.0, 10)
        for (m, nn), (ic, is_) in b["pairs"].items():
            angles = [0.0] if m == 0 else np.linspace(0, 2 * math.pi / m, 8, endpoint=False)
            for psi in angles:
                for A in amps:
                    c = np.zeros(N)
                    c[ic] = A * math.cos(m * psi)
                    if is_ is not None:
                        c[is_] = A * math.sin(m * psi)
                    cost = self._cost(b, c, obs, blur, sv)
                    if cost < best[0]:
                        best = (cost, c)
        return best[1]


    # ── the daisies: where the water is level ──
    # Strongly curved water folds the lamp's light: over one exposure each
    # LED's reflection runs along a streak, and as the swing grows every
    # streak runs in towards a point where the water is level (a crest, a
    # trough or a saddle), stopping short of it where the light no longer
    # reaches. The camera sees a dark disc ringed with spokes: a daisy. A
    # daisy is a place where the slope is zero; the smaller its disc, the
    # more curved the water there (the disc's edge is where the lamp's ring
    # comes into view: ring radius = LEVER * curvature * disc radius). Both
    # are read from the picture alone, and the shapes follow without a
    # search: slope zero at the daisies is a linear condition on c.
    DAISY_S = 2.0          # one look at most this often (it takes ~0.7-1.9 s)
    DAISY_PX_MM = 11.0     # the picture's sharpness for it (a streak is ~0.2 mm wide)
    DISC_MM = (0.5, 0.75, 1.05, 1.4)    # the dark discs' sizes looked for
    DAISY_MIN = 0.2        # spokes pointing in, a dark middle, light all round (0..1)
    SAME_MM = 1.2          # two daisies this close are one
    DAISY_KEEP_S = 3.0     # a standing wave's level points stay put: looks this recent are pooled
    DAISY_R = 0.8          # looked for inside this share of the water (glints at the rim point inward too)
    INNER = 0.7            # the equation's daisies are checked against the camera's inside this share
    LEVEL_PULL = 10.0      # how hard the solve holds the slope at the daisies to zero

    def _daisy_kit(self, rd):
        key = round(float(rd), 2)
        kit = (self._dk or {}).get(key)
        if kit is not None:
            return kit
        h = int(math.ceil(2.6 * rd)) + 1
        Y, X = np.mgrid[-h:h + 1, -h:h + 1].astype(np.float32)
        R, T = np.hypot(X, Y), np.arctan2(Y, X)
        w = ((R >= rd) & (R < 2.5 * rd)).astype(np.float32)
        ann = (R >= 1.1 * rd) & (R < 2.0 * rd)
        def few(off, most):          # an average needs only so many pixels
            return off[np.linspace(0, len(off) - 1, most).astype(int)] if len(off) > most else off
        secs = []
        for k in range(12):
            lo = -math.pi + 2 * math.pi * k / 12
            secs.append(few(np.argwhere(ann & (T >= lo) & (T < lo + 2 * math.pi / 12)) - h, 40))
        disc = (R < 0.7 * rd).astype(np.float32)
        kit = {"cos": w * np.cos(2 * T), "msin": -w * np.sin(2 * T), "w": w,
               "disc": few(np.argwhere(R < 0.7 * rd) - h, 60), "secs": secs,
               "disc_k": disc / disc.sum(), "ring_k": ann.astype(np.float32) / ann.sum()}
        if self._dk is None:
            self._dk = {}
        self._dk[key] = kit
        return kit

    def _daisies(self, g):
        """The daisies in one picture: [(score, x mm, y mm, disc radius mm)].
        A daisy's spokes are lines pointing at its middle, so around it the
        picture's edges run across the radius, not along it; its middle is
        dark, and light lies all round it (in at least 10 of 12 directions:
        a neighbour may darken two)."""
        n0 = g.shape[0]
        nd = int(round(min(n0, 2.0 * self.radius_mm / self.WATER * self.DAISY_PX_MM)))
        a = cv2.resize(g, (nd, nd), interpolation=cv2.INTER_AREA) if nd != n0 else g
        mm = self.radius_mm / (self.WATER * nd / 2.0)
        a = cv2.GaussianBlur(np.asarray(a, np.float32), (0, 0), 0.7)
        gx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
        Gr, Gi, E0 = gx * gx - gy * gy, 2.0 * gx * gy, gx * gx + gy * gy
        c = (nd - 1) / 2.0
        yy, xx = np.mgrid[:nd, :nd]
        look = np.hypot(xx - c, yy - c) < self.DAISY_R * self.WATER * nd / 2.0
        pts = []
        for rho in self.DISC_MM:
            rd = rho / mm
            kit = self._daisy_kit(rd)
            re = cv2.filter2D(Gr, -1, kit["cos"]) - cv2.filter2D(Gi, -1, kit["msin"])
            rad = np.clip(-re / (cv2.filter2D(E0, -1, kit["w"]) + 1e-6), 0, 1)
            # where to try: the peaks of a quick version of the score (the
            # middle darker than the whole ring round it); the full test,
            # light in every direction, is made at those alone
            cen0 = cv2.filter2D(a, -1, kit["disc_k"])
            ring0 = cv2.filter2D(a, -1, kit["ring_k"])
            quick = np.sqrt(rad * np.clip((ring0 - cen0) / (ring0 + cen0 + 1.0), 0, 1))
            ys, xs = np.nonzero((quick > 0.75 * self.DAISY_MIN) & look)
            if not len(ys):
                continue

            def mean_at(off):
                yi = np.clip(ys[:, None] + off[None, :, 0], 0, nd - 1)
                xi = np.clip(xs[:, None] + off[None, :, 1], 0, nd - 1)
                return a[yi, xi].mean(1)
            cen = mean_at(kit["disc"])
            low = np.sort(np.stack([mean_at(o) for o in kit["secs"]], 1), 1)[:, 2]
            dark = np.clip((low - cen) / (low + cen + 1.0), 0, 1)
            score = np.sqrt(dark * rad[ys, xs])
            for x, y, v in zip(xs, ys, score):
                if v > self.DAISY_MIN:
                    pts.append((float(v), (x - c) * mm, (y - c) * mm, rho))
        pts.sort(reverse=True)
        keep = []
        for p in pts:
            if all(math.hypot(p[1] - k[1], p[2] - k[2]) > self.SAME_MM for k in keep):
                keep.append(p)
        return np.array(keep, float).reshape(-1, 4)

    # How much of the water the pattern fills (2026-12-08): the share of the
    # water, inside the lamp's ring where daisies are looked for, that lies
    # within half a Faraday wavelength of a daisy (the pattern's own reach at
    # this frequency). On 12-08's snapshots it read 0.04 for a lone centre
    # sunburst, 0.28 for a half-formed 75 Hz centre cluster and 0.79 for a
    # full 30 Hz pattern, as Jeff judged them; the Faraday energy had read
    # those 0.48, 1.00 and 0.65. The finder uses it as the definition.
    # (time, drive Hz, share) of the last look, or None. The share is the
    # mean of the last COVER_LOOKS looks at this frequency within COVER_S:
    # one look catches some daisies and misses others (at one drive on 12-08
    # it went 0.82, 0.77, 0.69, 0.61, 0.78, 0.53, 0.72), and Jeff saw the bar
    # jump.
    cover = None
    COVER_LOOKS = 5
    COVER_S = 12.0
    _cover_hist = None

    def _cover(self, D, hz):
        R = self.radius_mm
        lam = self._fwave_mm(hz)
        n = 120
        if getattr(self, "_cover_grid", None) is None or self._cover_grid[0] != (n, R):
            ys, xs = np.mgrid[:n, :n].astype(np.float32)
            x = (xs - (n - 1) / 2.0) / (n / 2.0) * R
            y = (ys - (n - 1) / 2.0) / (n / 2.0) * R
            inside = np.hypot(x, y) < self.DAISY_R * R
            self._cover_grid = ((n, R), x[inside], y[inside])
        _, x, y = self._cover_grid
        if len(D) == 0 or x.size == 0:
            return 0.0
        near = np.zeros(x.shape, bool)
        for d in D:
            near |= np.hypot(x - d[1], y - d[2]) < lam / 2.0
        return float(near.mean())

    def _fwave_mm(self, hz):
        """The Faraday wavelength (mm) at this drive: the wave at half its frequency."""
        import faraday
        return faraday.faraday_mm(float(hz), getattr(self, "depth_mm", 5.0))

    def _pool_daisies(self, t):
        """The recent looks' daisies merged: [(weight, x, y, disc radius)].
        A standing wave's level point is seen again and again in one place;
        a glint passing for a daisy is not, so with three looks or more a
        daisy counts only when seen in two."""
        reads = [r for r in (self._daisy_reads or []) if t - r[0] <= self.DAISY_KEEP_S]
        self._daisy_reads = reads
        groups = []
        for i, (t0, P) in enumerate(reads):
            for v, x, y, rho in P:
                for gr in groups:
                    if math.hypot(x - gr[1], y - gr[2]) < self.SAME_MM:
                        w = gr[0] + v
                        gr[1], gr[2], gr[0] = (gr[1] * gr[0] + x * v) / w, (gr[2] * gr[0] + y * v) / w, w
                        gr[3].append(rho)
                        gr[4].add(i)
                        break
                else:
                    groups.append([v, x, y, [rho], {i}])
        need = 2 if len(reads) >= 3 else 1
        out = [(gr[0] / len(reads), gr[1], gr[2], float(np.median(gr[3]))) for gr in groups if len(gr[4]) >= need]
        return np.array(out, float).reshape(-1, 4)

    def _bands(self, hz):
        """The two ways the water can answer the drive: Faraday waves at half
        its frequency, or waves at the drive's own frequency."""
        return (("half", hz / 2.0, self._basis(hz)), ("drive", float(hz), self._basis(2.0 * hz)))

    def _curvature_cols(self, b):
        if "Hxx" in b:
            return
        n = self.WORK
        mmw = self.radius_mm / (self.WATER * n / 2.0)
        N = len(b["names"])
        gx, gy = b["Gx"].reshape(n, n, N), b["Gy"].reshape(n, n, N)
        b["Hxx"] = np.gradient(gx, mmw, axis=1).reshape(n * n, N).astype(np.float32)
        b["Hxy"] = np.gradient(gx, mmw, axis=0).reshape(n * n, N).astype(np.float32)
        b["Hyy"] = np.gradient(gy, mmw, axis=0).reshape(n * n, N).astype(np.float32)

    def _rows_at(self, b, X, Y, keys):
        """The shapes' slopes or curvatures at points (mm): one row per point."""
        n = self.WORK
        cg = (n - 1) / 2.0
        mmw = self.radius_mm / (self.WATER * n / 2.0)
        px, py = np.asarray(X, float) / mmw + cg, np.asarray(Y, float) / mmw + cg
        x0 = np.clip(np.floor(px).astype(int), 0, n - 2)
        y0 = np.clip(np.floor(py).astype(int), 0, n - 2)
        fx, fy = (px - x0)[:, None], (py - y0)[:, None]
        corners = ((y0 * n + x0, (1 - fx) * (1 - fy)), (y0 * n + x0 + 1, fx * (1 - fy)),
                   ((y0 + 1) * n + x0, (1 - fx) * fy), ((y0 + 1) * n + x0 + 1, fx * fy))
        return [sum(b[k][i].astype(np.float64) * w for i, w in corners) for k in keys]

    def _level_solve(self, b, X, Y, W):
        """The water whose level points sit on the daisies: of all numbers c
        of one size, the one most curved at the daisies with its slope there
        held near zero (both quadratic in c, so it is the top eigenvector).
        A daisy it cannot make level is dropped and it is solved again (a
        glint can pass for a daisy). Returns c (unit size), which daisies
        were kept, and the curvature rows at them."""
        k = b["k"]
        Gx, Gy, Hxx, Hxy, Hyy = self._rows_at(b, X, Y, ("Gx", "Gy", "Hxx", "Hxy", "Hyy"))
        keep = np.ones(len(X), bool)
        u = np.zeros(len(b["names"]))
        for _ in range(3):
            w = np.asarray(W, float) * keep
            A = (Hxx.T * w) @ Hxx + 2 * (Hxy.T * w) @ Hxy + (Hyy.T * w) @ Hyy
            C = (Gx.T * w) @ Gx + (Gy.T * w) @ Gy
            u = np.linalg.eigh(A / k ** 4 - self.LEVEL_PULL * C / k ** 2)[1][:, -1]
            slope = np.hypot(Gx @ u, Gy @ u) * k
            curv = np.sqrt(((Hxx @ u) ** 2 + 2 * (Hxy @ u) ** 2 + (Hyy @ u) ** 2) / 2) + 1e-12
            new = slope / curv < max(0.35, 2.5 * float(np.median(slope / curv)))
            if new.sum() < 3 or (new == keep).all():
                break
            keep = new
        return u, keep, (Hxx, Hxy, Hyy)

    def _ring_mm(self):
        """Where the lamp's ring is seen in flat water (mm from the middle)."""
        L = self.lamp or {}
        if L.get("ring_r"):
            return L["ring_r"] * self.radius_mm + (self.OUT_MM if L.get("arcs") else 0.0)
        return self.radius_mm

    def _level_points(self, b, c):
        """The equation's own daisies: where its slope is zero and it is
        curved enough both ways to fold the lamp's light (LEVER * curvature
        > 2). Returns x, y (mm) and each one's kind (crest, trough, saddle)."""
        n = self.WORK
        cg = (n - 1) / 2.0
        mmw = self.radius_mm / (self.WATER * n / 2.0)
        gx, gy, hxx, hxy, hyy = [(b[k] @ c).reshape(n, n) for k in ("Gx", "Gy", "Hxx", "Hxy", "Hyy")]
        yy, xx = np.mgrid[:n, :n]
        X, Y = (xx - cg) * mmw, (yy - cg) * mmw
        inside = np.hypot(X, Y) < 0.95 * self.radius_mm
        g2 = (gx * gx + gy * gy).astype(np.float32)
        typical = float(np.sqrt(g2[inside].mean())) if inside.any() else 0.0
        g2[~inside] = 1e30
        low = (g2 <= cv2.erode(g2, np.ones((5, 5), np.uint8))) & inside & (np.sqrt(g2) < 0.25 * typical)
        tr, det = hxx + hyy, hxx * hyy - hxy * hxy
        half = np.sqrt(np.maximum(tr * tr / 4 - det, 0))
        kmin = np.minimum(np.abs(tr / 2 + half), np.abs(tr / 2 - half))
        ys, xs = np.nonzero(low & (self.LEVER_MM * kmin > 2.0))
        kind = np.where(det[ys, xs] < 0, "saddle", np.where(tr[ys, xs] < 0, "crest", "trough"))
        return X[ys, xs], Y[ys, xs], kind

    @staticmethod
    def _match(PX, PY, QX, QY, tol):
        """Each P paired with the nearest unpaired Q within tol: (pairs, which Q)."""
        used = np.zeros(len(QX), bool)
        for x, y in zip(PX, PY):
            if not len(QX):
                break
            d = np.hypot(QX - x, QY - y)
            d[used] = np.inf
            j = int(np.argmin(d))
            if d[j] <= tol:
                used[j] = True
        return int(used.sum()), used

    def _geo_read(self, g, hz, t):
        """Look for daisies in this picture, pool them with the recent looks,
        and solve the water from them in both bands. The band kept is the
        one whose own daisies best fall on the camera's (the share of each
        found in the other, combined). Locked when at least 4 fall on the
        camera's, more than in any of 30 tries with the camera's daisies
        put at random."""
        if self._daisy_reads is None:
            self._daisy_reads = []
        self._daisy_reads.append((t, self._daisies(g)))
        Dz = self._pool_daisies(t)
        hist = [x for x in (self._cover_hist or []) if x[1] == float(hz) and t - x[0] <= self.COVER_S]
        hist = (hist + [(t, float(hz), self._cover(Dz, hz))])[-self.COVER_LOOKS:]
        self._cover_hist = hist
        self.cover = (t, float(hz), float(np.mean([x[2] for x in hist])))
        out = {"daisies": Dz, "t": t, "locked": False, "b": None}
        if self.lamp is None:
            return out
        flow = self._flow_read(g, hz, t, Dz, dict(out))
        if flow is not None and flow["locked"]:
            return flow
        light, inw = self._light_map(g, self.FIT_PX)
        if len(Dz) < 3:
            return self._judge_by_light(out, hz, None, light, inw)
        W, X, Y, RHO = Dz.T
        R = self.radius_mm
        inner = np.hypot(X, Y) < self.INNER * R
        seen = int(inner.sum())
        ring_in = self._ring_mm() - 0.5 * self._led_ring()[1]
        rng = np.random.default_rng(0)
        rr = self.INNER * R * np.sqrt(rng.uniform(0, 1, (30, seen)))
        th = rng.uniform(0, 2 * math.pi, (30, seen))
        bands = []
        for name, wave_hz, b in self._bands(hz):
            if not b["names"]:
                continue
            self._curvature_cols(b)
            u, keep, (Hxx, Hxy, Hyy) = self._level_solve(b, X, Y, W)
            kap = np.sqrt(np.abs((Hxx @ u) * (Hyy @ u) - (Hxy @ u) ** 2)) + 1e-12
            amp = float(np.median((ring_in / (self.LEVER_MM * RHO) / kap)[keep]))
            c = amp * u
            PX, PY, kind = self._level_points(b, c)
            pin = np.hypot(PX, PY) < self.INNER * R
            tol = 0.12 * 2 * math.pi / b["k"]
            got, used = self._match(X[inner], Y[inner], PX[pin], PY[pin], tol)
            chance = [self._match(rr[i] * np.cos(th[i]), rr[i] * np.sin(th[i]), PX[pin], PY[pin], tol)[0]
                      for i in range(30)]
            made = int(pin.sum())
            prec, rec = got / max(made, 1), got / max(seen, 1)
            bands.append({"name": name, "wave_hz": wave_hz, "b": b, "c": c, "keep": keep,
                          "PX": PX[pin], "PY": PY[pin], "kind": kind[pin], "used": used, "got": got,
                          "made": made, "chance": float(np.mean(chance)), "chance_max": int(max(chance)),
                          "score": 2 * prec * rec / (prec + rec) if got else 0.0})
        if not bands:
            return out
        # The band: the one most of the recent looks found best (one look
        # with a dozen daisies can tip either way).
        bands.sort(key=lambda x: -x["score"])
        votes = (self._band_votes or [])[-9:] + [bands[0]["name"]]
        self._band_votes = votes
        tally = {nm: votes.count(nm) for nm in set(votes)}
        top = max(tally.values())
        held = self._geo["band"] if self._geo is not None else None
        pick = held if tally.get(held, 0) == top else max(tally, key=lambda nm: (tally[nm], nm == bands[0]["name"]))
        bands.sort(key=lambda x: x["name"] != pick)
        out.update(bands[0])
        out.update(others=bands[1:], seen=seen, X=X, Y=Y, inner=inner, rr=rr, th=th)
        return self._judge_by_light(out, hz, bands[0], light, inw)

    def _judge_by_light(self, out, hz, band, light, inw):
        """The redraw's say. Tried, each at every height and part of the
        swing: the daisies' answer, its biggest shapes alone, every ring
        shape (a calm pattern is often one shape), and what is held. Kept:
        the answer with the most evidence from both checks (the camera's
        daisies it explains, its own extra ones against it; its redraw
        against flat water's). Locked when its daisies fall on the camera's
        (at least 4, more than chance) or its redraw matches the light
        (MIN_LIGHT, and MARGIN past flat water)."""
        if band is not None:
            name, wave_hz, b, c0 = band["name"], band["wave_hz"], band["b"], band["c"]
        else:
            votes = self._band_votes or []
            name = max(set(votes), key=votes.count) if votes else "half"
            wave_hz, b = {nm: (wh, bb) for nm, wh, bb in self._bands(hz)}[name]
            c0 = None
        if not b["names"]:
            return out
        self._curvature_cols(b)
        size = light.shape[0]
        flat = self._light_ncc(light, inw, self._lit(b, np.zeros(len(b["names"])), (-1.0, 1.0), size), size)
        starts = []
        if c0 is not None:
            starts.append(c0)
            shares = sorted(b["pairs"].items(), key=lambda kv: -(c0[kv[1][0]] ** 2 + (c0[kv[1][1]] ** 2 if kv[1][1] is not None else 0)))
            for (m, nn), (ic, is_) in shares[:1]:
                e = np.zeros(len(c0))
                e[ic] = c0[ic]
                if is_ is not None:
                    e[is_] = c0[is_]
                starts.append(e)
        for (m, nn), (ic, is_) in b["pairs"].items():
            if m == 0:
                e = np.zeros(len(b["names"]))
                e[ic] = 1.0
                starts.append(e)
        H = self._geo
        if H is not None and H["band"] == name and H["shape"] is not None and len(H["shape"]) == len(b["names"]):
            starts.append(H["shape"])
        R = self.radius_mm

        def daisies_of(c):
            """The water's own daisies against the camera's: (its points,
            kinds, which fell on one, how many, by chance, at best by chance,
            seen)."""
            PX, PY, kind = self._level_points(b, c)
            pin = np.hypot(PX, PY) < self.INNER * R
            got, used, chance, chance_max, seen = 0, np.zeros(int(pin.sum()), bool), 0.0, 0, 0
            if "X" in out:
                X, Y, inner, rr, th = out["X"], out["Y"], out["inner"], out["rr"], out["th"]
                seen = int(inner.sum())
                tol = 0.12 * 2 * math.pi / b["k"]
                got, used = self._match(X[inner], Y[inner], PX[pin], PY[pin], tol)
                tries = [self._match(rr[i] * np.cos(th[i]), rr[i] * np.sin(th[i]), PX[pin], PY[pin], tol)[0]
                         for i in range(len(rr))]
                chance, chance_max = float(np.mean(tries)), int(max(tries))
            return PX[pin], PY[pin], kind[pin], used, got, chance, chance_max, seen

        def evidence(d, match):
            """Both checks together: the daisies it explains, less those it
            would explain by chance, against all it shows and all the camera
            shows (its own extra daisies count against it); and how much
            better its redraw matches the light than flat water's."""
            PXk, PYk, kind, used, got, chance, chance_max, seen = d
            # flat water lights nothing inside the dish, so it is no baseline
            # below zero: a match counts from no match at all
            return 2.0 * (got - chance) / max(len(PXk) + seen, 1) + max(0.0, match - max(flat, 0.0))

        tried = []
        null = max(flat, 0.0)
        c, win, match, other = self._optics_refine(b, starts, light, inw)
        null = max(null, other)
        if c is not None:
            tried.append((c, win, match))
        if c0 is not None:
            wins = ((-1.0, 1.0), (0.2, 1.0), (-1.0, -0.2))
            scores = [self._light_ncc(light, inw, self._lit(b, c0, w_, size), size) for w_ in wins]
            tried.append((c0, wins[int(np.argmax(scores))], max(scores)))
        if not tried:
            return out
        judged = [(evidence(d, m), cc, w_, m, d) for cc, w_, m in tried for d in [daisies_of(cc)]]
        _, c, win, match, d = max(judged, key=lambda j: j[0])
        PXk, PYk, kind, used, got, chance, chance_max, seen = d
        by_daisies = got >= 4 and got > chance_max
        by_light = match >= self.MIN_LIGHT and match - null >= self.MARGIN
        out.update(name=name, wave_hz=wave_hz, b=b, c=c, win=win, PX=PXk, PY=PYk, kind=kind,
                   used=used, got=got, made=len(PXk), chance=chance, chance_max=chance_max, seen=seen,
                   light=match, light_flat=null, by_daisies=by_daisies, by_light=by_light,
                   locked=by_daisies or by_light)
        out.setdefault("others", [])
        return out

    # ── one equation for one pattern (2026-12-30) ──
    # Each look makes a fresh guess, and on a rich pattern several unlike
    # guesses score about the same: the winner of one look was not the winner
    # of the next, so a pattern locked for minutes showed a new equation every
    # two or three seconds (at 40 Hz two of them had 0.15 in common). So the
    # guesses are kept, and every look tests all of them the same way: the
    # camera's daisies they explain, the light, the streaks. A guess is only
    # judged on looks that came after it (a wrong one fits the picture it was
    # made from, and nothing later: on simulated water 0.45 and then 0.00),
    # and two guesses only on looks both were tested on. Another takes the
    # shown one's place when it has done clearly better over several looks,
    # or much better on each of the last few: then the pattern has changed.
    GUESSES = 6            # kept at most
    ALIKE = 0.8            # two guesses whose water is this alike are one
    MEMORY = 0.96          # how much a look still counts one look later (about a minute)
    PROVEN = 4             # looks shared before the better average counts ...
    BETTER = 1.25          # ... and how much better it must be
    CHANGED = 3            # looks running in which another did ...
    MUCH = 1.5             # ... this much better: the pattern has changed
    NOTHING = 0.05         # a score this small is none
    STILL = 0.995          # the numbers shown stay as they are while the shape is this
    STILL_SIZE = 0.12      # alike and its height within this share
    _board = ()
    _shown = None
    _looks = 0

    def _look(self, g, hz, t):
        """What one look shows, for testing guesses: daisies, light, streaks."""
        Dz = self._pool_daisies(t)
        W, X, Y, _ = Dz.T if len(Dz) else (np.zeros(0),) * 4
        R, n = self.radius_mm, self.WORK
        inner = np.hypot(X, Y) < self.INNER * R
        seen = int(inner.sum())
        rng = np.random.default_rng(0)
        rr = self.INNER * R * np.sqrt(rng.uniform(0, 1, (30, seen)))
        th = rng.uniform(0, 2 * math.pi, (30, seen))
        light, inw = self._light_map(g, self.FIT_PX)
        tx, ty, w = self._streaks(g)
        mmw, cg = R / (self.WATER * n / 2.0), (n - 1) / 2.0
        yy, xx = np.mgrid[:n, :n]
        use = np.hypot((xx - cg) * mmw, (yy - cg) * mmw) < 0.8 * R
        w = w * use / max(float(w[use].mean()), 1e-9)
        idx = np.flatnonzero(use.ravel())
        return {"X": X, "Y": Y, "inner": inner, "seen": seen, "rx": rr * np.cos(th), "ry": rr * np.sin(th),
                "light": light, "inw": inw, "T": (tx.ravel()[idx], ty.ravel()[idx], w.ravel()[idx]), "idx": idx}

    def _test(self, e, L):
        """One guess against one look; its score goes up with each daisy it
        explains beyond chance (down with those it adds), how much better than
        flat water it matches the light, and how well its streaks run."""
        b, c = e["b"], e["dir"] * e["size"]
        self._curvature_cols(b)
        PX, PY, kind = self._level_points(b, c)
        pin = np.hypot(PX, PY) < self.INNER * self.radius_mm
        PX, PY, kind = PX[pin], PY[pin], kind[pin]
        tol = 0.12 * 2 * math.pi / b["k"]
        got, used = self._match(L["X"][L["inner"]], L["Y"][L["inner"]], PX, PY, tol)
        tries = [self._match(x, y, PX, PY, tol)[0] for x, y in zip(L["rx"], L["ry"])]
        chance = float(np.mean(tries)) if tries else 0.0
        size = L["light"].shape[0]
        lights = [(self._light_ncc(L["light"], L["inw"], self._lit(b, c, w, size), size), w)
                  for w in ((-1.0, 1.0), (0.2, 1.0), (-1.0, -0.2))]
        light, win = max(lights)
        if "flat" not in L:
            L["flat"] = max(0.0, self._light_ncc(L["light"], L["inw"], self._lit(b, 0 * c, (-1.0, 1.0), size), size))
        agree = self._streak_agree(b, c, L["T"], L["idx"])
        score = (2.0 * (got - chance) / max(len(PX) + L["seen"], 1)
                 + max(0.0, light - L["flat"]) + max(0.0, agree))
        return {"PX": PX, "PY": PY, "kind": kind, "used": used, "got": got, "made": len(PX), "seen": L["seen"],
                "chance": chance, "chance_max": int(max(tries)) if tries else 0, "light": light, "win": win,
                "agree": agree, "score": score}

    def _surface(self, b, c):
        """The water of c on a coarse grid, one size: for telling guesses apart."""
        n = self.WORK
        q = np.linspace(0, n - 1, 40).round().astype(int)
        cg = (n - 1) / 2.0
        yy, xx = np.meshgrid(q, q, indexing="ij")
        inside = np.hypot(xx - cg, yy - cg) < 0.95 * self.WATER * n / 2.0
        f = b["Phi"][(yy * n + xx)[inside]] @ c
        return f / (float(np.sqrt(f @ f)) or 1.0)

    def _worth(self, e, since=None):
        """How well a guess has explained the looks after it (from look
        number `since` on), the recent ones counting most."""
        S = [(n, v) for n, v in e["scores"] if since is None or n >= since]
        if not S:
            return 0.0
        w = self.MEMORY ** np.arange(len(S) - 1, -1, -1.0)
        return float(w @ [v for _, v in S] / w.sum())

    def _takes_over(self, e, now):
        """Whether guess e has earned the shown one's place: (yes, and because
        the pattern changed)."""
        both = sorted({n for n, _ in e["scores"]} & {n for n, _ in now["scores"]})
        run = self.CHANGED if now["tested"] >= 2 * self.CHANGED else 2          # a new guess is let go sooner
        a, b = dict(e["scores"]), dict(now["scores"])
        if len(both) >= run and all(a[n] > max(self.MUCH * b[n], self.NOTHING) for n in both[-run:]):
            return True, True
        return (len(both) >= self.PROVEN and self._worth(e, both[0])
                > max(self.BETTER * self._worth(now, both[0]), self.NOTHING)), False

    def _settle(self, geo, g, hz, t):
        """This look's guess joins the others, all are tested on this look, and
        what is shown is the one that has held up best. Returns the look as
        that guess explains it."""
        board = self._board = list(self._board or [])
        size = float(np.sqrt(geo["c"] @ geo["c"]))
        if geo["locked"] and size > 0:
            f, u = self._surface(geo["b"], geo["c"]), geo["c"] / size
            near = max(board, key=lambda e: abs(float(e["f"] @ f)), default=None)
            if near is not None and abs(float(near["f"] @ f)) >= self.ALIKE:
                near["sizes"].append(size)
                if near["b"] is geo["b"]:                  # the same shapes: the numbers averaged
                    near["n"] += 1
                    v = near["dir"] + (u * (1.0 if float(u @ near["dir"]) >= 0 else -1.0) - near["dir"]) / near["n"]
                    near["dir"] = v / (float(np.sqrt(v @ v)) or 1.0)
                    near["f"] = self._surface(near["b"], near["dir"])
                near["size"] = float(np.median(near["sizes"]))
            else:
                if len(board) >= self.GUESSES:
                    out = min((e for e in board if e is not self._shown),
                              key=lambda e: self._worth(e) if e["scores"] else 1e9)
                    board[:] = [e for e in board if e is not out]          # (not .remove: that compares the arrays in them)
                board.append({"b": geo["b"], "dir": u, "f": f, "n": 1, "size": size, "wins": [],
                              "sizes": collections.deque([size], maxlen=40), "scores": collections.deque(maxlen=60), "born": t, "tested": 0, "name": geo["name"],
                              "flow": bool(geo.get("flow")), "wave_hz": geo["wave_hz"], "told": None,
                              "how": {k: geo[k] for k in ("nfold", "nscore", "alpha", "mscore", "mirrored", "kf") if k in geo}})
        if not board:
            return geo
        L = self._look(g, hz, t)
        self._looks += 1
        for e in board:
            r = e["r"] = self._test(e, L)
            if e["born"] < t:
                e["tested"] += 1
                e["scores"].append((self._looks, r["score"]))
            e["wins"] = (e["wins"] + [r["win"]])[-9:]
        now = self._shown if any(e is self._shown for e in board) else board[-1]
        better = [(self._worth(e, self._looks - self.CHANGED + 1), new, e) for e in board if e is not now
                  for yes, new in [self._takes_over(e, now)] if yes]
        if better:
            _, new, now = max(better, key=lambda x: x[0])
            if new:                                        # what came before was another pattern
                for e in board:
                    e["scores"] = collections.deque(list(e["scores"])[-self.CHANGED:], maxlen=60)
        elif len(now["scores"]) >= 2 and max(v for _, v in list(now["scores"])[-2:]) < self.NOTHING:
            # it explains nothing any more: whichever explains these looks,
            # or else this look's own guess, until one proves itself
            late = self._looks - 1
            best = max(board, key=lambda e: self._worth(e, late))
            now = best if self._worth(best, late) > self.NOTHING else next((e for e in board if e["born"] == t), now)
        self._shown = now
        # its numbers, held still while they say the same water
        told = now["told"]
        if (told is None or abs(float(told[0] @ now["dir"])) < self.STILL
                or abs(now["size"] / told[1] - 1.0) > self.STILL_SIZE):
            told = now["told"] = (now["dir"].copy(), now["size"])
        r = now["r"]
        win = max(set(now["wins"]), key=now["wins"].count)
        other = max([L["flat"]] + [e["r"]["light"] for e in board if abs(float(e["f"] @ now["f"])) < 0.5])
        by_daisies = r["got"] >= 4 and r["got"] > r["chance_max"]
        # (it already beat the other guesses, over many looks: here it need
        # only fit this one better than flat water would)
        by_light = ((r["agree"] >= self.STREAK_MIN and r["got"] >= r["chance"])
                    or (r["light"] >= self.MIN_LIGHT and r["light"] - L["flat"] >= self.MARGIN))
        self._geo = {"band": now["name"], "n": len(told[0]), "shape": told[0],
                     "sizes": collections.deque([(t, told[1])]), "wins": collections.deque([(t, win)])}
        out = dict(geo, name=now["name"], wave_hz=now["wave_hz"], b=now["b"], c=told[0] * told[1], win=win,
                   light=r["agree"] if now["flow"] else r["light"], light_flat=0.0 if now["flow"] else other,
                   by_daisies=by_daisies, by_light=by_light, locked=by_daisies or by_light, flow=now["flow"],
                   others=[] if now["flow"] or geo.get("flow") else geo.get("others", []),
                   X=L["X"], Y=L["Y"], inner=L["inner"], **now["how"])
        out.update({k: r[k] for k in ("PX", "PY", "kind", "used", "got", "made", "chance", "chance_max", "seen")})
        return out

    FIT_PX = 64            # the redraw-judged search works on a picture this size
    MIN_LIGHT = 0.2        # ... and counts as a match from this NCC, and MARGIN past the
                           # best of the other shapes tried (what a wrong answer gets)

    def _led_ring(self):
        """The lamp's LEDs as the water will show them, measured once from
        the silent dish: (their angles, one LED's width along the ring, mm).
        The meniscus hides a stretch of the ring in flat water, but the
        lamp goes on behind it, so a gap much wider than the LEDs' spacing
        is filled at that spacing. The meniscus squeezes an LED towards the
        wall, not along it, so its width along the ring is its true size."""
        L = self.lamp or {}
        if "led_ring" in L:
            return L["led_ring"]
        out = (None, 2.0 * self.LED_MM)
        leds = L.get("leds")
        if leds and len(leds) >= 3:
            a = np.sort(np.array([a0 for a0, r0 in leds]) % (2 * math.pi))
            gaps = np.diff(np.r_[a, a[0] + 2 * math.pi])
            step = float(np.median(gaps))
            angles = list(a)
            for a0, gap in zip(a, gaps):
                k = int(round(gap / step))
                if gap > 1.6 * step and k >= 2:
                    angles += [a0 + gap * j / k for j in range(1, k)]
            width = out[1]
            light = L.get("measured")
            if light is not None:
                n = light.shape[0]
                c = (n - 1) / 2.0
                Rw = self.WATER * n / 2.0
                r_ring = float(np.median([r0 for a0, r0 in leds])) * Rw
                th = np.linspace(-math.pi, math.pi, 7200, endpoint=False).astype(np.float32)
                prof = np.zeros_like(th)
                for dr in range(-4, 5):
                    xs, ys = c + (r_ring + dr) * np.cos(th), c + (r_ring + dr) * np.sin(th)
                    prof = np.maximum(prof, cv2.remap(np.asarray(light, np.float32), xs[None], ys[None],
                                                      cv2.INTER_LINEAR)[0])
                spans = []
                for a0, r0 in leds:
                    i = int(np.argmin(np.abs(np.angle(np.exp(1j * (th - a0))))))
                    p = prof[np.arange(i - 200, i + 201) % len(th)]
                    if p.max() <= 0:
                        continue
                    half, j = 0.5 * p.max(), int(np.argmax(p))
                    lo, hi = j, j
                    while lo > 0 and p[lo] > half:
                        lo -= 1
                    while hi < len(p) - 1 and p[hi] > half:
                        hi += 1
                    spans.append((hi - lo) * (2 * math.pi / len(th)) * r_ring * self.radius_mm / Rw)
                if spans:
                    width = float(np.median(spans))
            out = (np.array(angles), width)
        L["led_ring"] = out
        return out

    LED_DASHES = False     # draw each LED (dashes) or the lamp as a smooth ring: the
                           # dashes' angles don't yet line up with the camera's

    def _led_light(self, phi):
        """How much LED light lies at angle phi on the lamp's ring (0..1)."""
        if not self.LED_DASHES:
            return np.ones(np.shape(phi), np.float32)
        L = self.lamp or {}
        table = L.get("led_table")
        if table is None:
            angles, width = self._led_ring()
            if angles is None:
                table = np.ones(3600, np.float32)
            else:
                sig = width / 2.355 / max(self._ring_mm(), 1.0)
                th = np.linspace(-math.pi, math.pi, 3600, endpoint=False)
                table = np.zeros(3600)
                for a0 in angles:
                    d = np.angle(np.exp(1j * (th - a0)))
                    table += np.exp(-0.5 * (d / sig) ** 2)
                table = np.minimum(table, 1.0).astype(np.float32)
            L["led_table"] = table
        i = ((np.asarray(phi) + math.pi) * (3600 / (2 * math.pi))).astype(np.int64) % 3600
        return table[i]

    def _lit(self, b, c, win, size, bright=20.0):
        """The camera's picture of water c (0..1, size px across), as the
        optics make it: each place lit for the share of the exposure in
        which it sees an LED. Over the exposure the slope there swings from
        win[0] to win[1] of its top, so what the place sees moves along a
        straight line; the stretches of that line on the lamp's ring come
        from a quadratic's roots, and the LED light there from the angle."""
        n = self.WORK
        mm_s = self.radius_mm / (self.WATER * size / 2.0)
        cs = (size - 1) / 2.0
        vx = (self.LEVER_MM * (b["Gx"] @ c)).reshape(n, n).astype(np.float32)
        vy = (self.LEVER_MM * (b["Gy"] @ c)).reshape(n, n).astype(np.float32)
        if size != n:
            vx, vy = cv2.resize(vx, (size, size)), cv2.resize(vy, (size, size))
        yy, xx = np.mgrid[:size, :size].astype(np.float32)
        px, py = (xx - cs) * mm_s, (yy - cs) * mm_s
        a, z = win
        ring, w = self._ring_mm(), 0.5 * self._led_ring()[1]
        if z - a < 1e-6:                       # one instant
            qx, qy = px + a * vx, py + a * vy
            on = np.abs(np.hypot(qx, qy) - ring) < w
            return on * self._led_light(np.arctan2(qy, qx))
        A = vx * vx + vy * vy
        B = 2 * (px * vx + py * vy)
        P2 = px * px + py * py
        still = A < 1e-12

        def roots(r):                          # when it is inside the circle of radius r
            C = P2 - r * r
            disc = B * B - 4 * A * C
            sq = np.sqrt(np.maximum(disc, 0))
            A2 = 2 * np.maximum(A, 1e-12)
            lo = np.where(still, np.where(C < 0, -np.inf, np.inf), np.where(disc > 0, (-B - sq) / A2, np.inf))
            hi = np.where(still, np.where(C < 0, np.inf, -np.inf), np.where(disc > 0, (-B + sq) / A2, -np.inf))
            return lo, hi
        o1, o2 = roots(ring + w)
        i1, i2 = roots(ring - w)
        # on the ring = inside the outer circle, not inside the inner one:
        # the stretch before the inner circle and the stretch after it
        s1a, s1b = np.maximum(a, o1), np.minimum(np.minimum(z, o2), i1)
        s2a, s2b = np.maximum(np.maximum(a, o1), i2), np.minimum(z, o2)
        s2b = np.where(np.isinf(i1) & (i1 > 0), -np.inf, s2b)
        tau = 0.0
        for sa, sb in ((s1a, s1b), (s2a, s2b)):
            L = np.clip(sb - sa, 0, None)
            mid = np.where(L > 0, 0.5 * (np.clip(sa, a, z) + np.clip(sb, a, z)), 0.0)
            tau = tau + L * self._led_light(np.arctan2(py + mid * vy, px + mid * vx))
        return 1.0 - np.exp(-bright * tau / (z - a))

    def _lit_redraw(self, b, c, win=(-1.0, 1.0)):
        """The redraw, laid on the silent dish's floor, at the shown size."""
        glow = self._lit(b, c, win, self.SHOW)
        floor = np.minimum(self.lamp["floor_show"], self.lamp["fleck"])
        return np.clip(floor + (255.0 - floor) * glow, 0, 255).astype(np.uint8)

    def _light_map(self, g, size):
        """This picture's light (0..1) against its own floor. The camera's
        exposure drifts between sessions, so the floor's level is taken from
        the picture itself: the darkest tenth of it, as a share of the
        silent floor, is bare floor."""
        cam = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA)
        floor = cv2.resize(self.lamp["floor_show"], (size, size), interpolation=cv2.INTER_AREA)
        inw = self._water_mask(size) > 0
        ratio = cv2.GaussianBlur(cam, (0, 0), 1.0) / np.maximum(cv2.GaussianBlur(floor, (0, 0), 1.0), 1.0)
        gain = float(np.percentile(ratio[inw], 10))
        return np.clip((cam - gain * floor) / np.maximum(255.0 - gain * floor, 1.0), 0, 1), inw

    def _light_ncc(self, light, inw, w, size):
        s = 1.5 * size / 128.0
        o = cv2.GaussianBlur(light.astype(np.float32), (0, 0), s)[inw]
        m = cv2.GaussianBlur(np.asarray(w, np.float32), (0, 0), s)[inw]
        o, m = o - o.mean(), m - m.mean()
        den = math.sqrt(float((o @ o) * (m @ m)))
        return float(o @ m) / den if den > 0 else 0.0

    def _optics_refine(self, b, starts, light, inw):
        """The water judged by the exact redraw against the camera's light:
        each start (a direction in the shapes) tried at every height and
        part of the swing, the best kept. Returns (c, window, match, and the
        best match of the starts unlike it: what a wrong answer gets)."""
        size = light.shape[0]
        amps = np.geomspace(0.02, 3.0, 16)
        best = (-2.0, None, (-1.0, 1.0))
        each = []
        for u in starts:
            nu = float(np.sqrt(u @ u))
            if not nu > 0:
                continue
            u = u / nu
            top = -2.0
            for A in amps:
                for win in ((-1.0, 1.0), (0.2, 1.0), (-1.0, -0.2)):
                    v = self._light_ncc(light, inw, self._lit(b, A * u, win, size), size)
                    top = max(top, v)
                    if v > best[0]:
                        best = (v, A * u, win)
            each.append((u, top))
        if best[1] is None:
            return None, (-1.0, 1.0), best[0], 0.0
        ub = best[1] / float(np.sqrt(best[1] @ best[1]))
        others = [top for u, top in each if abs(float(u @ ub)) < 0.5]
        null = max(others) if others else 0.0
        v, c, win = best
        for f_ in (0.8, 0.9, 1.0, 1.12, 1.25):
            for w_ in self._windows():
                v2 = self._light_ncc(light, inw, self._lit(b, f_ * c, w_, size), size)
                if v2 > v:
                    v, best = v2, (v2, f_ * c, w_)
        return best[1], best[2], best[0], null

    def _geo_reading(self, geo, g, t, hz):
        S = self.SHOW
        mm_s = self.radius_mm / (self.WATER * S / 2.0)
        cs = (S - 1) / 2.0

        def at(x, y):
            return int(round(x / mm_s + cs)), int(round(y / mm_s + cs))
        cam = np.clip(cv2.resize(g, (S, S), interpolation=cv2.INTER_AREA), 0, 255).astype(np.uint8)
        camera = cv2.cvtColor(cam, cv2.COLOR_GRAY2RGB)
        for w, x, y, rho in geo["daisies"]:
            cv2.circle(camera, at(x, y), max(2, int(round(rho / mm_s)) + 1), (255, 70, 70), 1)
        b, c = geo["b"], geo["c"]
        win = geo.get("win", (-1.0, 1.0))
        PX, PY, used = geo["PX"], geo["PY"], geo["used"]
        H = self._geo
        votes = self._lock_votes or [geo["locked"]]
        locked = 2 * sum(votes) >= len(votes)          # most of the recent looks
        if (H is not None and H["band"] == geo["name"] and H["shape"] is not None
                and len(H["shape"]) == len(c) and t - self._geo_t <= self.HOLD_S):
            # what is shown is what is held: one look's height and part of
            # the swing are a guess the next look may undo
            top = float(np.percentile([sz for _, sz in H["sizes"]], 90))
            c = H["shape"] / max(float(np.sqrt(H["shape"] @ H["shape"])), 1e-12) * top
            wins = [w_ for _, w_ in H.get("wins", [])]
            if wins:
                win = max(set(wins), key=wins.count)
            PX, PY, kind = self._level_points(b, c)
            pin = np.hypot(PX, PY) < self.INNER * self.radius_mm
            PX, PY = PX[pin], PY[pin]
            used = np.zeros(len(PX), bool)
            if "X" in geo:
                used = self._match(geo["X"][geo["inner"]], geo["Y"][geo["inner"]], PX, PY,
                                   0.12 * 2 * math.pi / b["k"])[1]
        if geo.get("flow"):
            redraw = cv2.cvtColor(self._flow_picture(b, c, S), cv2.COLOR_GRAY2RGB)
        else:
            redraw = cv2.cvtColor(self._lit_redraw(b, c, win), cv2.COLOR_GRAY2RGB)
        for x, y, hit in zip(PX, PY, used):
            cv2.circle(redraw, at(x, y), 3, (80, 230, 120) if hit else (90, 200, 255), 1)
        held = (self._held_shapes(b, H["shape"], H["sizes"])
                if H is not None and H["band"] == geo["name"] and t - self._geo_t <= self.HOLD_S else [])
        eq = self.equation(held, hz, wave_hz=geo["wave_hz"])
        got, seen, made, chance = geo["got"], geo["seen"], geo["made"], geo["chance"]
        daisy_txt = (f"its level points fall on {got} of the {seen} daisies the camera sees (chance: {chance:.0f})"
                     if seen else "no daisies in the picture")
        light_txt = (f"its streaks run as the camera's {geo['light']:.2f} (random water: 0)" if geo.get("flow") else
                     f"its redraw matches the camera's light {geo['light']:.2f} (other shapes: {geo['light_flat']:.2f})")
        if locked:
            head = "locked: " + (daisy_txt + "; " + light_txt if geo["by_daisies"] else light_txt + "; " + daisy_txt)
        else:
            head = "looking: " + light_txt + "; " + daisy_txt
        lam = 2 * math.pi / b["k"]
        lines = [head]
        if geo.get("flow"):
            band = (f"water at {geo['wave_hz']:g} Hz, {lam:.1f} mm waves (read from the picture: x{geo['kf']:.2f} of"
                    f" Faraday's k); symmetry {geo['nfold']}-fold ({geo['nscore']:.2f})"
                    + (f", mirror at {math.degrees(geo['alpha']):.0f}° ({geo['mscore']:.2f})" if geo["mirrored"] else ""))
        else:
            band = (f"water at {geo['wave_hz']:g} Hz ({'half the drive' if geo['name'] == 'half' else 'the drive'}),"
                    f" {lam:.1f} mm waves")
        for o in geo.get("others", []):
            band += f"; at {o['wave_hz']:g} Hz it would show {o['made']} daisies (the camera: {seen})"
        lines.append(band)
        if eq:
            lines.append(eq)
            for m, nn, A, ang, k, share in held[:4]:
                if share >= 0.05:
                    what = "rings" if m == 0 else f"{2 * m} lobes"
                    lines.append(f"({m},{nn}) {what}: {A * 1000:.0f} µm, turned {ang:.0f}°, {share:.0%} of the water")
        lines.append(f"red: the camera's daisies; green: the equation's that fall on one, blue: its others;"
                     f" heights assume the lamp {self.LEVER_MM:.0f} mm up")
        return {"t": t, "hz": hz, "wave_hz": geo["wave_hz"], "match": geo["light"],
                "score": (f"daisies {got}/{seen} (chance {chance:.0f})" + (f" streaks {geo['light']:.2f}" if geo.get("flow") else "")
                          if geo["by_daisies"] or not geo["by_light"] or geo.get("flow")
                          else f"light {geo['light']:.2f} (others {geo['light_flat']:.2f})"),
                "flat": geo["light_flat"], "locked": locked, "held": held, "coef": c,
                "names": b["names"], "camera": camera, "redraw": redraw, "lines": lines,
                "equation": eq, "mixed": False, "daisies": len(geo["daisies"]),
                "status": "Vision: " + head + ("  |  " + eq if eq else "")}


    # ── the flow read: symmetry, streaks, daisies, every shape at one wavelength ──
    # The streaks are flow lines of the water's shape. While the swing
    # grows, the place that shows one LED moves as dx/ds = -(1 + sDH)^-1 D
    # grad(eta); where the water is strongly curved that is the direction of
    # H^-1 grad(eta), a Newton step towards the nearest level point. So the
    # streaks run into the daisies, and their directions, measured all over
    # the picture, say the shape of the water in thousands of places.
    # The shapes: inside the dish any standing wave of one wavelength is a
    # sum of J_m(k r) cos/sin(m theta) over every m (the wall only decides
    # which wavelengths ring); the wavelength is read from the picture near
    # the Faraday one, and the picture's own turn and mirror symmetry says
    # which m and which angles are allowed.
    FLOW_K = (0.88, 0.92, 0.96, 1.0, 1.04, 1.08, 1.12)   # wavelengths tried, as shares of Faraday's k
    STREAK_MIN = 0.35      # streak directions agreeing this well (and daisies at least chance) lock it
    _flow = None           # what the flow read holds: its wavelength, symmetry, shape

    def _symmetry(self, g):
        """The picture's turn symmetry (n-fold) and mirror line: the picture
        turned by 360/n, or mirrored, compared with itself."""
        n0 = g.shape[0]
        Rw0, c0 = self.WATER * n0 / 2.0, (n0 - 1) / 2.0
        blur = cv2.GaussianBlur(np.asarray(g, np.float32), (0, 0), n0 / 260.0)
        rs = np.linspace(0.12, 0.82, 120) * Rw0
        th = np.linspace(0, 2 * math.pi, 720, endpoint=False)
        P = cv2.remap(blur, (c0 + rs[:, None] * np.cos(th)).astype(np.float32),
                      (c0 + rs[:, None] * np.sin(th)).astype(np.float32), cv2.INTER_LINEAR)
        P = P - P.mean(1, keepdims=True)
        E = float((P * P).sum()) or 1.0
        turn = {m: float((P * np.roll(P, 720 // m, 1)).sum() / E) for m in range(2, 13)}
        nfold = max(turn, key=turn.get) if max(turn.values()) > 0.15 else 1
        mir = np.array([float((P * P[:, (2 * a - np.arange(720)) % 720]).sum() / E) for a in range(0, 360, 2)])
        alpha = math.radians(2 * int(np.argmax(mir)) / 2.0)
        return nfold, turn.get(nfold, 0.0), alpha, float(mir.max())

    def _streaks(self, g):
        """The picture's streak directions on the fit's grid: (x, y of the
        direction, how strongly one direction holds there)."""
        n0, n = g.shape[0], self.WORK
        a = cv2.GaussianBlur(np.asarray(g, np.float32), (0, 0), 1.0)
        gx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)

        def pool(M):
            return cv2.resize(cv2.GaussianBlur(M, (0, 0), n0 / n * 0.8), (n, n), interpolation=cv2.INTER_AREA)
        Txx, Tyy, Txy = pool(gx * gx), pool(gy * gy), pool(gx * gy)
        c2, s2 = Txx - Tyy, 2 * Txy
        tr = Txx + Tyy + 1e-6
        phi = 0.5 * np.arctan2(s2, c2)
        return -np.sin(phi), np.cos(phi), np.hypot(c2, s2) / tr * np.sqrt(tr)

    def _helmholtz(self, k, nfold, alpha, mirrored):
        """Every shape J_m(k r) cos/sin(m (theta - alpha)) the symmetry allows
        (m a multiple of n; only the mirror-even ones when mirrored), as a
        basis like _basis's: unit RMS height, slopes and curvatures."""
        key = (round(k, 4), nfold, round(alpha, 3), mirrored, round(self.radius_mm, 3))
        cache = self.__dict__.setdefault("_hcache", collections.OrderedDict())
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        n = self.WORK
        R = self.radius_mm
        mmw = R / (self.WATER * n / 2.0)
        cg = (n - 1) / 2.0
        yy, xx = np.mgrid[:n, :n].astype(np.float64)
        X, Y = (xx - cg) * mmw, (yy - cg) * mmw
        r, th = np.hypot(X, Y), np.arctan2(Y, X)
        water = r < R
        cols, names = [], []
        for m in range(0, int(k * R) + 5):
            if m % nfold:
                continue
            J = special.jv(m, k * r)
            for o in ((0,) if (m == 0 or mirrored) else (0, 1)):
                phi = J * (np.cos(m * (th - alpha)) if o == 0 else np.sin(m * (th - alpha)))
                nm = math.sqrt(float(np.mean(phi[water] ** 2))) or 1.0
                cols.append(np.where(water, phi / nm, 0.0))
                names.append((m, 0, o, k))
        Phi = np.stack(cols, -1)
        Gx, Gy = np.gradient(Phi, mmw, axis=1), np.gradient(Phi, mmw, axis=0)
        K = Phi.shape[-1]
        b = {"names": names, "k": k, "kR": k * R, "alpha": alpha, "nfold": nfold, "mirrored": mirrored,
             "Phi": Phi.reshape(n * n, K).astype(np.float32), "Gx": Gx.reshape(n * n, K).astype(np.float32),
             "Gy": Gy.reshape(n * n, K).astype(np.float32),
             "Hxx": np.gradient(Gx, mmw, axis=1).reshape(n * n, K).astype(np.float32),
             "Hxy": np.gradient(Gx, mmw, axis=0).reshape(n * n, K).astype(np.float32),
             "Hyy": np.gradient(Gy, mmw, axis=0).reshape(n * n, K).astype(np.float32),
             "pairs": {(m, 0): (i, next((j for j, nm in enumerate(names) if nm[0] == m and nm[2] == 1), None))
                       for i, (m, nn, o, kk) in enumerate(names) if o == 0},
             "lever": self.LEVER_MM / mmw}
        cache[key] = b
        while len(cache) > 24:
            cache.popitem(last=False)
        return b

    def _flow_fit(self, b, c, T, idx, Dg, Dw, iters=15):
        """Gauss-Newton on the streak directions (sign-free: the sine of the
        angle between) and the slope at the daisies, the size of c held at 1."""
        Tx, Ty, Wv = T
        M = {kk: b[kk][idx].astype(np.float64) for kk in ("Gx", "Gy", "Hxx", "Hxy", "Hyy")}
        sW = np.sqrt(Wv)
        pull = 0.3 * math.sqrt(len(idx) / max(len(Dw), 1))

        def rj(c):
            gx_, gy_ = M["Gx"] @ c, M["Gy"] @ c
            hxx, hxy, hyy = M["Hxx"] @ c, M["Hxy"] @ c, M["Hyy"] @ c
            dx, dy = hyy * gx_ - hxy * gy_, -hxy * gx_ + hxx * gy_
            ddx = hyy[:, None] * M["Gx"] + gx_[:, None] * M["Hyy"] - hxy[:, None] * M["Gy"] - gy_[:, None] * M["Hxy"]
            ddy = -hxy[:, None] * M["Gx"] - gx_[:, None] * M["Hxy"] + hxx[:, None] * M["Gy"] + gy_[:, None] * M["Hxx"]
            L = np.sqrt(dx * dx + dy * dy + 1e-18)
            u = dx * Ty - dy * Tx
            du = ddx * Ty[:, None] - ddy * Tx[:, None]
            dL = (dx[:, None] * ddx + dy[:, None] * ddy) / L[:, None]
            J1 = sW[:, None] * (du / L[:, None] - (u / L ** 2)[:, None] * dL)
            typ = math.sqrt(float(np.mean(gx_ ** 2 + gy_ ** 2)) + 1e-18)
            r2 = pull * Dw * (Dg @ c) / typ
            return np.r_[sW * u / L, r2], np.vstack([J1, pull * Dw[:, None] * Dg / typ])
        c = c / (np.linalg.norm(c) or 1.0)
        r, J = rj(c)
        cost, lam = float(r @ r), 1e-2
        for _ in range(iters):
            H, gv = J.T @ J, J.T @ r
            for _try in range(6):
                c2 = c - np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-12), gv)
                c2 /= np.linalg.norm(c2) or 1.0
                r2, J2 = rj(c2)
                if float(r2 @ r2) < cost:
                    c, r, J, cost, lam = c2, r2, J2, float(r2 @ r2), max(lam / 3, 1e-6)
                    break
                lam *= 5
            else:
                break
        return c

    @staticmethod
    def _streak_agree(b, c, T, idx):
        Tx, Ty, Wv = T
        gx_, gy_ = b["Gx"][idx] @ c, b["Gy"][idx] @ c
        hxx, hxy, hyy = b["Hxx"][idx] @ c, b["Hxy"][idx] @ c, b["Hyy"][idx] @ c
        dx, dy = hyy * gx_ - hxy * gy_, -hxy * gx_ + hxx * gy_
        L = np.hypot(dx, dy) + 1e-18
        return float((Wv * (2 * ((dx * Tx + dy * Ty) / L) ** 2 - 1)).sum() / max(Wv.sum(), 1e-12))

    def _flow_read(self, g, hz, t, Dz, out):
        """The water from the flow read, or None when the picture has too
        little to go on (few daisies and weak streaks)."""
        R = self.radius_mm
        n = self.WORK
        nfold, nscore, alpha, mscore = self._symmetry(g)
        F = self._flow
        if F is not None and F.get("nfold") == nfold:        # the mirror line held, not jittered
            d = math.atan2(math.sin(nfold * 2 * (alpha - F["alpha"])), math.cos(nfold * 2 * (alpha - F["alpha"])))
            alpha = F["alpha"] + 0.3 * d / (2 * nfold)
        alpha = round(alpha / math.radians(2)) * math.radians(2)
        mirrored = mscore > 0.2
        tx, ty, w = self._streaks(g)
        mmw = R / (self.WATER * n / 2.0)
        cg = (n - 1) / 2.0
        yy, xx = np.mgrid[:n, :n]
        rr = np.hypot((xx - cg) * mmw, (yy - cg) * mmw)
        use = rr < 0.8 * R
        if not use.any() or w[use].mean() <= 0:
            return None
        w = w * use / w[use].mean()
        idx = np.flatnonzero(use.ravel())
        T = (tx.ravel()[idx], ty.ravel()[idx], w.ravel()[idx])
        kF = 2 * math.pi / faraday.faraday_mm(hz, self.depth_mm)
        if F is not None and F.get("locked_t", -1e9) > t - self.HOLD_S and F.get("hz") == hz:
            i = min(range(len(self.FLOW_K)), key=lambda j: abs(self.FLOW_K[j] - F["kf"]))
            kfs = self.FLOW_K[max(0, i - 1): i + 2]
        else:
            kfs = self.FLOW_K
        W, X, Y, RHO = Dz.T if len(Dz) else (np.zeros(0),) * 4
        inner = np.hypot(X, Y) < self.INNER * R
        seen = int(inner.sum())
        rng = np.random.default_rng(0)
        rr2 = self.INNER * R * np.sqrt(rng.uniform(0, 1, (30, seen)))
        th2 = rng.uniform(0, 2 * math.pi, (30, seen))
        best = None
        for kf in kfs:
            b = self._helmholtz(kF * kf, nfold, alpha, mirrored)
            K = len(b["names"])
            starts = []
            if len(Dz) >= 3:
                Gx, Gy, Hxx, Hxy, Hyy = self._rows_at(b, X, Y, ("Gx", "Gy", "Hxx", "Hxy", "Hyy"))
                A = (Hxx.T * W) @ Hxx + 2 * (Hxy.T * W) @ Hxy + (Hyy.T * W) @ Hyy
                C = (Gx.T * W) @ Gx + (Gy.T * W) @ Gy
                V = np.linalg.eigh(A / b["k"] ** 4 - self.LEVEL_PULL * C / b["k"] ** 2)[1]
                starts += [V[:, -j] for j in range(1, min(3, V.shape[1]) + 1)]
                Dg = np.vstack([Gx, Gy])
                Dw = np.sqrt(np.r_[W, W] / max(W.mean(), 1e-9))
            else:
                Dg, Dw = np.zeros((0, K)), np.zeros(0)
            if F is not None and F.get("shape") is not None and len(F["shape"]) == K and F.get("key") == (kf, nfold, mirrored):
                starts.append(F["shape"])
            if not starts:
                for m_, i_ in sorted(((nm[0], i) for i, nm in enumerate(b["names"])))[:4]:
                    e = np.zeros(K)
                    e[i_] = 1.0
                    starts.append(e)
            for s0 in starts:
                c = self._flow_fit(b, s0, T, idx, Dg, Dw)
                agree = self._streak_agree(b, c, T, idx)
                PX, PY, kind = self._level_points(b, c)
                pin = np.hypot(PX, PY) < self.INNER * R
                got, used, chance, chance_max = 0, np.zeros(int(pin.sum()), bool), 0.0, 0
                if seen:
                    tol = 0.12 * 2 * math.pi / b["k"]
                    got, used = self._match(X[inner], Y[inner], PX[pin], PY[pin], tol)
                    tries = [self._match(rr2[i] * np.cos(th2[i]), rr2[i] * np.sin(th2[i]), PX[pin], PY[pin], tol)[0]
                             for i in range(30)]
                    chance, chance_max = float(np.mean(tries)), int(max(tries))
                ev = 2.0 * (got - chance) / max(int(pin.sum()) + seen, 1) + max(0.0, agree)
                if best is None or ev > best["ev"]:
                    best = {"ev": ev, "b": b, "c": c, "kf": kf, "agree": agree, "PX": PX[pin], "PY": PY[pin],
                            "kind": kind[pin], "used": used, "got": got, "made": int(pin.sum()),
                            "chance": chance, "chance_max": chance_max, "seen": seen}
        if best is None:
            return None
        b, c = best["b"], best["c"]
        # its height: from the dark discs of the daisies it explains (the
        # lamp's ring comes into view at LEVER * curvature * disc radius)
        if seen and best["got"]:
            Hxx, Hxy, Hyy = self._rows_at(b, X, Y, ("Hxx", "Hxy", "Hyy"))
            kap = np.sqrt(np.abs((Hxx @ c) * (Hyy @ c) - (Hxy @ c) ** 2)) + 1e-12
            ring_in = self._ring_mm() - 0.5 * self._led_ring()[1]
            amp = float(np.median(ring_in / (self.LEVER_MM * RHO) / kap))
        elif F is not None and F.get("amp"):
            amp = F["amp"]
        else:
            amp = 0.3
        c = c * amp
        by_daisies = best["got"] >= 4 and best["got"] > best["chance_max"]
        by_streaks = best["agree"] >= self.STREAK_MIN and best["got"] >= best["chance"]
        locked = by_daisies or by_streaks
        Fn = {"nfold": nfold, "alpha": alpha, "mirrored": mirrored, "kf": best["kf"], "hz": hz, "amp": amp,
              "key": (best["kf"], nfold, mirrored), "shape": best["c"],
              "locked_t": t if locked else (F or {}).get("locked_t", -1e9), "nscore": nscore, "mscore": mscore}
        self._flow = Fn
        out.update(name="flow", wave_hz=hz / 2.0, b=b, c=c, win=(-1.0, 1.0), PX=best["PX"], PY=best["PY"],
                   kind=best["kind"], used=best["used"], got=best["got"], made=best["made"], chance=best["chance"],
                   chance_max=best["chance_max"], seen=best["seen"], light=best["agree"], light_flat=0.0,
                   by_daisies=by_daisies, by_light=by_streaks, locked=locked, others=[], flow=True,
                   nfold=nfold, nscore=nscore, alpha=alpha, mscore=mscore, mirrored=mirrored, kf=best["kf"])
        if seen:
            out.update(X=X, Y=Y, inner=inner)
        return out

    def _flow_picture(self, b, c, size):
        """The water's own streaks: noise drawn along the flow lines of its
        equation (the directions the camera's streaks would take)."""
        n = self.WORK
        gx, gy, hxx, hxy, hyy = [(b[k] @ c).reshape(n, n) for k in ("Gx", "Gy", "Hxx", "Hxy", "Hyy")]
        dx, dy = hyy * gx - hxy * gy, -hxy * gx + hxx * gy
        L = np.hypot(dx, dy) + 1e-18
        DX = cv2.resize((dx / L).astype(np.float32), (size, size))
        DY = cv2.resize((dy / L).astype(np.float32), (size, size))
        noise = getattr(self, "_flow_noise", None)
        if noise is None or noise.shape[0] != size:
            rng = np.random.default_rng(7)
            noise = cv2.resize(rng.random((size // 2, size // 2)).astype(np.float32), (size, size))
            self._flow_noise = noise
        ys, xs = np.mgrid[:size, :size].astype(np.float32)
        acc = noise.copy()
        for sgn in (1.0, -1.0):
            px, py = xs.copy(), ys.copy()
            sx = sy = None
            for step in range(12):
                ux = cv2.remap(DX, px, py, cv2.INTER_LINEAR)
                uy = cv2.remap(DY, px, py, cv2.INTER_LINEAR)
                if sx is None:
                    sx, sy = ux * sgn, uy * sgn
                else:
                    fl = np.sign(ux * sx + uy * sy + 1e-9)
                    sx, sy = ux * fl, uy * fl
                px, py = px + 1.0 * sx * size / 200.0, py + 1.0 * sy * size / 200.0
                acc += cv2.remap(noise, px, py, cv2.INTER_LINEAR)
        lo, hi = np.percentile(acc, (2, 98))
        pic = np.clip((acc - lo) / max(hi - lo, 1e-9), 0, 1)
        cs = (size - 1) / 2.0
        inside = np.hypot(xs - cs, ys - cs) < self.WATER * size / 2.0
        return (255 * pic * inside).astype(np.uint8)

    # ── per picture ──
    def update(self, crop, drive_hz, amplitude, t, view=None, mixed=False):
        """`crop`: the camera's grey picture, square, centred on the mask, as
        wide as the mask (any resolution). Returns the latest reading."""
        if self._new_radius is not None:
            self.radius_mm, self._new_radius = self._new_radius, None
            self._bases = {}
            self._forget()
            if self.lamp is not None:
                self._lamp_light(self.lamp)
        if view != self.view:
            self._reset(view)
        g = np.asarray(crop, dtype=np.float32)
        if g.ndim == 3:
            g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
        # The definition holds its last value between looks (and while music
        # plays): the finder fell back to another reading whenever this one
        # was a few seconds old, the two disagreed (0.05 against 1.00 on
        # 12-08) and the bar flipped. With the tone off the water is flat: 0.
        if self.cover is not None:
            if amplitude <= 0 and not mixed:
                self.cover = (t, float(drive_hz), 0.0)
            elif abs(self.cover[1] - float(drive_hz)) < 1e-6:
                self.cover = (t, self.cover[1], self.cover[2])
        if amplitude <= 0 and not mixed:
            if self._off_since is None:
                self._off_since = t
            if t - self._off_since >= self.QUIET_S:
                if self._silent and self._silent[-1].shape != g.shape:
                    self._silent = []
                self._silent.append(g)
                self._silent = self._silent[-self.SILENT_LOOKS:]
                if len(self._silent) >= self.SILENT_LOOKS and (self.lamp is None or t - self._lamp_t > 10.0):
                    self.lamp = self._measure_lamp(np.mean(self._silent, axis=0))
                    self._lamp_t = t
            return self.latest
        self._off_since = None
        if self.lamp is None or not drive_hz or g.shape[0] != self.lamp["n"]:
            return self.latest
        if "blurred" not in self.lamp or self.lamp.get("radius_mm") != self.radius_mm:
            self._lamp_light(self.lamp)
        if mixed:
            self.latest = dict(self.latest or {}, mixed=True, t=t)
            return self.latest
        if self._hz is None or abs(drive_hz - self._hz) > 1e-6:
            self._forget()
            self._hz = float(drive_hz)
        # The daisies, on their own slower clock: while the camera shows
        # them they are the read, and the redraw fit below rests.
        if t - self._daisy_t >= self.DAISY_S:
            self._daisy_t = t
            geo = self._geo_read(g, float(drive_hz), t)
            if geo["b"] is not None:
                geo = self._settle(geo, g, float(drive_hz), t)
                self._lock_votes = ((self._lock_votes or []) + [bool(geo["locked"])])[-6:]
                if geo["locked"]:
                    self._geo_t = t
                if geo["locked"] or len(geo["daisies"]) >= 3 or t - self._geo_t <= self.HOLD_S:
                    self._geo_latest = self._geo_reading(geo, g, t, float(drive_hz))
                    self._geo_seen_t = t
        if self._geo_latest is not None and t - self._geo_seen_t <= self.HOLD_S:
            self.latest = self._geo_latest
            return self.latest
        if t - self._last_t < self.EVERY_S:
            return self.latest
        self._last_t = t
        b = self._basis(drive_hz)
        N = len(b["names"])
        if N == 0:
            return self.latest
        # This picture's light: brighter than the floor's brightest flecks,
        # inside the water, taken at full resolution (a thin glint shrunk
        # first would fade below the flecks, and the steel rim would not).
        lit = np.clip(g - self.lamp["fleck"], 0, None) * self._water_mask(g.shape[0])
        lightw = cv2.resize(lit, (self.WORK, self.WORK), interpolation=cv2.INTER_AREA)
        fit = b["fit"]
        obs = {s: cv2.GaussianBlur(lightw, (0, 0), s)[fit] for s in self.BLURS}
        # Where to start: the water held, the last picture's, or (lost) the
        # best single shape found in this picture; each with the part of the
        # swing its exposure fits best.
        coarse = self.BLURS[0]
        starts = []
        for base in (self._good, self._c):
            if base is not None and len(base) == N and float(base @ base) > 0:
                starts.append(base)
        searched = False
        if self._good is None and t - self._last_search >= self.RELOCK_S:
            self._last_search = t
            found = self._search(b, obs)
            searched = True
            if found is not None:
                starts.append(found)
        best = (self._cost(b, np.zeros(N), obs, coarse, self._swing((1.0, 1.0))), np.zeros(N), (1.0, 1.0))
        for c0 in starts:
            win = self._best_window(b, c0, obs, coarse)
            cost = self._cost(b, c0, obs, coarse, self._swing(win))
            if cost < best[0]:
                best = (cost, c0, win)
        _, c, win = best
        if not float(c @ c) > 0:
            win = (0.6, 1.0)
        sv = self._swing(win)
        for blur, iters in zip(self.BLURS, self.ITERS):
            c = self._gauss_newton(b, c, obs, blur, iters, sv)
        # Judged one step short of the finest blur: a real glint is a lit
        # patch whose edges the lamp and the exposure soften.
        judge = self.BLURS[-2]
        win = self._best_window(b, c, obs, judge)
        sv = self._swing(win)
        match = self._ncc(b, c, obs, judge, sv)
        flat = self._ncc(b, np.zeros(N), obs, judge, sv)
        # Locked only when the redraw really matches: better than flat
        # water's by MARGIN, and a match in its own right (a web of glints
        # beats a flat redraw by chance, a few spots in the right half).
        locked = match - flat >= self.MARGIN and match >= self.MIN_MATCH
        if locked:
            self._locked_t = t
        self._c = c
        self._win = win
        # the water's size at the top of the swing reached in this picture
        size = float(np.sqrt(c @ c)) * max(abs(win[0]), abs(win[1]))
        if locked:
            self._good = c
            self._sizes.append((t, size))
            while self._sizes and t - self._sizes[0][0] > self.HOLD_S:
                self._sizes.popleft()
            # The held shape: the direction of the numbers. Half a swing
            # later the water is the same shape upside down, so each picture
            # is turned to agree with what is held before it counts.
            top = self._top()
            if size > 0 and size >= 0.4 * top:
                u = c / float(np.sqrt(c @ c))
                if self._shape is None or len(self._shape) != len(u):
                    self._shape = u
                else:
                    if float(u @ self._shape) < 0:
                        u = -u
                    self._shape = self._shape + self.HOLD * (u - self._shape)
        else:
            if self._good is not None and t - self._last_search >= self.RELOCK_S:
                self._good = None              # lost: search from the picture next time
        self.latest = self._reading(b, c, match, flat, locked, g, lit, t, searched)
        return self.latest

    def _water_mask(self, n):
        m = getattr(self, "_mask_cache", None)
        if m is None or m.shape[0] != n:
            c = (n - 1) / 2.0
            yy, xx = np.mgrid[:n, :n].astype(np.float32)
            m = (np.hypot(xx - c, yy - c) < self.WATER * n / 2.0).astype(np.float32)
            self._mask_cache = m
        return m

    # ── the answer ──
    def _top(self):
        """The top of the swing: a picture catches the water anywhere in its
        swing, so the size it shows is at most this (the larger sizes
        of the recent matching pictures)."""
        if not self._sizes:
            return 0.0
        return float(np.percentile([sz for _, sz in self._sizes], 90))

    def _held_shapes(self, b, u=None, sizes=None):
        """[(m, n, height at the top of the swing, angle, k, share)],
        biggest first. Angles are where a crest points, folded so that the
        shape and its upside-down copy (half a swing later) read the same."""
        if u is None:
            u, top = self._shape, self._top()
        else:
            top = float(np.percentile([sz for _, sz in sizes], 90)) if sizes else 0.0
        if u is None or len(u) != len(b["names"]):
            return []
        norm = float(np.sqrt(u @ u)) or 1.0
        out = []
        for (m, nn), (ic, is_) in b["pairs"].items():
            ac = float(u[ic]) / norm
            as_ = float(u[is_]) / norm if is_ is not None else 0.0
            frac = math.hypot(ac, as_)
            ang = ((math.degrees(math.atan2(as_, ac) / m) + math.degrees(b.get("alpha", 0.0))) % (180.0 / m)
                   if m else 0.0)
            k = b["names"][ic][3]
            out.append((m, nn, top * frac, ang, k, frac * frac))
        out.sort(key=lambda s: -s[2])
        return out

    def equation(self, shapes=None, hz=None, top=4, wave_hz=None):
        """The water's equation from the held shapes: each shape's height
        (the top of its swing), its Bessel function and its angle, all
        rocking at the water's frequency (half the drive's, unless read
        otherwise)."""
        if shapes is None:
            L = self.latest or {}
            shapes, hz, wave_hz = L.get("held", []), L.get("hz"), L.get("wave_hz")
        keep = [s for s in shapes if s[5] >= 0.05][:top]
        if not keep or not hz:
            return None
        parts = []
        for m, nn, A, ang, k, share in keep:
            turn = f" cos {m}(θ{-ang:+.0f}°)" if m else ""
            parts.append(f"{A * 1000:.0f} µm·J{m}({k:.3f}r){turn}")
        return "η = [" + " + ".join(parts) + f"] · cos(2π·{(wave_hz or hz / 2):g}·t + φ)"

    def _reading(self, b, c, match, flat, locked, g, lit, t, searched):
        # What it holds is shown only while it has matched recently: an old
        # answer is not the water now.
        held = self._held_shapes(b) if t - self._locked_t <= self.HOLD_S else []
        S = self.SHOW
        lamp = self.lamp
        # The redraw at the shown size: the slope from the fit's grid, the
        # light moved by it at each instant of the exposure, added up and
        # clipped as the camera clips, laid on the floor.
        n = self.WORK
        dx = (b["Gx"] @ c).reshape(n, n).astype(np.float32)
        dy = (b["Gy"] @ c).reshape(n, n).astype(np.float32)
        lev = self.LEVER_MM * (S * self.WATER / 2.0) / self.radius_mm
        dx = cv2.resize(dx, (S, S), interpolation=cv2.INTER_LINEAR) * lev
        dy = cv2.resize(dy, (S, S), interpolation=cv2.INTER_LINEAR) * lev
        yy, xx = np.mgrid[:S, :S].astype(np.float32)
        sv = self._swing(getattr(self, "_win", (1.0, 1.0)))
        acc = 0.0
        for s in sv:
            acc = acc + cv2.remap(lamp["show"], xx + float(s) * dx, yy + float(s) * dy, cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT)
        glow = 1.0 - np.exp(-self.BRIGHT / 255.0 * acc / len(sv))
        floor = np.minimum(lamp["floor_show"], lamp["fleck"])
        redraw = np.clip(floor + (255.0 - floor) * glow, 0, 255).astype(np.uint8)
        camera = np.clip(cv2.resize(g, (S, S), interpolation=cv2.INTER_AREA), 0, 255).astype(np.uint8)
        hz = self._hz
        eq = self.equation(held, hz)
        if locked:
            head = f"locked: the redraw matches the camera {match:.2f} (flat water {flat:.2f})"
        else:
            head = (f"looking for the pattern: best redraw {match:.2f}, flat water {flat:.2f}"
                    + (" (searched every shape)" if searched else ""))
        lines = [head]
        if eq:
            lines.append(eq)
            for m, nn, A, ang, k, share in held[:4]:
                if share < 0.05:
                    continue
                what = "rings" if m == 0 else f"{2 * m} lobes"
                lines.append(f"({m},{nn}) {what}: {A * 1000:.0f} µm, turned {ang:.0f}°, {share:.0%} of the water")
        elif not held:
            lines.append("no shape held yet")
        ring = (f"{lamp['count']} LEDs at {lamp['ring_r']:.2f} of the water"
                + (" (squeezed into arcs by the meniscus)" if lamp.get("arcs") else "")
                if lamp.get("leds") else f"{lamp['count']} bright spots (no ring of LEDs found)")
        lines.append(f"lamp from the silent dish: {ring}; heights assume it {self.LEVER_MM:.0f} mm up")
        return {"t": t, "hz": hz, "match": match, "flat": flat, "locked": locked,
                "held": held, "coef": c, "names": b["names"], "camera": camera, "redraw": redraw,
                "lines": lines, "equation": eq, "mixed": False,
                "status": "Vision: " + head + ("  |  " + eq if eq else "")}

    def status(self):
        if self.lamp is None:
            return "Vision: waiting for the silent dish (tone off a couple of seconds) to measure the lamp"
        L = self.latest
        if L is None:
            return "Vision: lamp measured; waiting for waves"
        if L.get("mixed"):
            return "Vision: more than one tone is playing; not read"
        return L["status"]

"""The water's surface, measured: synthetic schlieren with the dish floor's
own texture.

The camera does not see the water's height. Through the water it sees the
floor, shifted where the surface slopes: a point of the floor appears moved
by  d = h (1 - 1/n) * slope  (h the water's depth, n = 1.333), the same law
cymatic_sim.Camera draws with (Moisy, Rabaud & Salsac 2009, "free-surface
synthetic schlieren"). Jeff's 73 mm dish has a random scatter of bright
flecks on its floor (seen 2026-12-04 on a snapshot of the calm dish); the
older dish in the 11-24 photo had printed lines. Flecks are the better
target: they shift visibly in both directions.

  1. The silent dish (drive off) is averaged: the reference picture. Where
     its texture is strong, a shift can be measured; where it is bare, not.
  2. Each picture is tracked against it, place by place (OpenCV's dense
     DIS optical flow, at half resolution: the flecks are 10-30 px, a shift
     1-3 px). The shift is the slope, both components. Where the lamp's
     glints or caustics change the picture so much that the tracked
     reference no longer matches, the place counts for less.
  3. The shapes this dish allows at the Faraday wavelength (J_m(k r)
     cos/sin m(theta), within 10% of the wave law's k, each 1 mm RMS) are
     fitted to the measured slope, both components. The fit IS the reading:
     the height map, and each shape the water is making with its size and
     its angle. Robust: a misread place is a big miss at one place, not a
     shape, and counts less.
  4. Checked against luck: the same slope moved a third of the dish over,
     fitted on the same points and weights.

Watch-only: nothing here steers the drive. The height scale assumes the
texture lies at the bottom of the water; anything else scales every height
by the same factor and changes no shape or angle.
"""
import collections
import math
import threading
import traceback

import cv2
import numpy as np
from scipy import special

import faraday

N_WATER = 1.333


class Surface:
    INNER = 0.87        # of the mask: out to the water's edge (0.97 of the water)
    WATER = 0.90        # the water's share of the mask's width (as faraday.py)
    GRID = 72           # fit points across the dish (on a square grid, inside INNER)
    BAND = 0.10         # the shapes fitted: within this of the Faraday wavenumber
    SILENT_LOOKS = 6    # silent frames averaged for the reference
    MIN_CONF = 0.35     # a place counts once its confidence reaches this
    EVERY_S = 0.3       # one reading at most this often
    WORK = 430          # the tracking runs at about this many pixels across

    def __init__(self, dish_mm=40.0, depth_mm=5.0):
        self.radius_mm = float(dish_mm) / 2.0
        self.depth_mm = float(depth_mm)
        self._bases = {}
        self._last_t = -1e9
        self._dis = None
        self._reset(None)

    # ── the dish's size and the view ──
    def set_dish_mm(self, dish_mm, tolerance=0.05):
        if not dish_mm or dish_mm <= 0 or abs(float(dish_mm) / (2.0 * self.radius_mm) - 1.0) < tolerance:
            return False
        self.radius_mm = float(dish_mm) / 2.0
        self._bases = {}
        self._sizes = {}
        return True

    def _reset(self, view):
        self.view = view
        self._silent = []
        self.ref = None
        self.latest = None
        self._sizes = {}

    # ── the reference and the tracking ──
    def _work(self, g):
        """The picture at working size, 8-bit (what the tracker takes)."""
        n = g.shape[0]
        f = max(1, int(round(n / self.WORK)))
        m = n // f
        w = cv2.resize(g, (m, m), interpolation=cv2.INTER_AREA) if f > 1 else g
        return np.clip(w, 0, 255).astype(np.uint8), f

    def _make_ref(self, mean):
        img, f = self._work(mean)
        gx = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        tex = cv2.GaussianBlur(gx * gx + gy * gy, (0, 0), 4.0)
        conf0 = np.clip(tex / (np.median(tex) + 1e-6), 0.0, 1.0)
        # The camera's own noise between silent looks: what a still floor
        # differs by from itself (for judging the tracked match).
        looks = [self._work(s)[0].astype(np.float32) for s in self._silent]
        noise = float(np.median(np.abs(looks[-1] - looks[0]))) * 1.4826 + 1.0
        if self._dis is None:
            self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        return {"n": mean.shape[0], "img": img, "f": f, "conf0": conf0.astype(np.float32),
                "noise": noise, "texture": float(np.median(tex))}

    def _track(self, g):
        """Shift of the floor from the silent reference, place by place
        (full-resolution px, x right, y down) and how far to trust it."""
        ref = self.ref
        cur, f = self._work(g)
        flow = self._dis.calc(ref["img"], cur, None)                   # ref -> cur, work px
        m = cur.shape[0]
        yy, xx = np.mgrid[:m, :m].astype(np.float32)
        back = cv2.remap(cur, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        resid = cv2.GaussianBlur(np.abs(back - ref["img"].astype(np.float32)), (0, 0), 3.0)
        match = np.clip(1.0 - resid / (4.0 * ref["noise"] + 1e-6), 0.0, 1.0)
        conf = ref["conf0"] * match
        return flow[..., 0] * f, flow[..., 1] * f, conf

    # ── the dish's shapes, as slope ──
    def _basis(self, drive_hz, n, scale=1.0):
        """Points of the fit (inside INNER, on a GRID x GRID lattice, in the
        working picture's pixels) and the slope of every allowed shape there,
        x components above y components, each shape scaled to 1 mm RMS
        height over the water (as cymatic_sim's). `scale` != 1: the shapes a
        dish that much bigger would allow."""
        key = (round(drive_hz, 2), n, round(self.radius_mm, 3), round(scale, 3))
        b = self._bases.get(key)
        if b is not None:
            return b
        R = self.radius_mm
        Rs = R * scale
        kF = 2.0 * math.pi / faraday.faraday_mm(drive_hz, self.depth_mm)
        kR = kF * Rs
        modes = []
        for m in range(int(kR * (1 + self.BAND)) + 3):
            for nn, j in enumerate(special.jnp_zeros(m, int(kR / math.pi) + 4), start=1):
                if abs(j / kR - 1.0) <= self.BAND:
                    modes.append((m, nn, float(j)))
        g = np.linspace(-1.0, 1.0, self.GRID)
        X, Y = np.meshgrid(g, g)
        inside = np.hypot(X, Y) < self.INNER
        mask_r_mm = R / self.WATER
        x, y = X[inside] * mask_r_mm, Y[inside] * mask_r_mm
        r = np.hypot(x, y)
        th = np.arctan2(y, x)
        water = r < R
        cx, cy, names = [], [], []
        for m, nn, j in modes:
            kk = j / Rs
            J = special.jv(m, kk * r)
            dJ = kk * special.jvp(m, kk * r)
            Jr = np.where(r > 1e-9, J / np.maximum(r, 1e-9), 0.5 * kk if m == 1 else 0.0)
            for orient in ((0,) if m == 0 else (0, 1)):
                ang = np.cos(m * th) if orient == 0 else np.sin(m * th)
                dang = -m * np.sin(m * th) if orient == 0 else m * np.cos(m * th)
                norm = math.sqrt(float(np.mean((J * ang)[water] ** 2))) or 1.0
                d_r, d_t = dJ * ang / norm, Jr * dang / norm
                cx.append(d_r * np.cos(th) - d_t * np.sin(th))
                cy.append(d_r * np.sin(th) + d_t * np.cos(th))
                names.append((m, nn, orient, kk, norm))
        A = (np.vstack([np.stack(cx, axis=1), np.stack(cy, axis=1)]) if cx
             else np.zeros((2 * len(x), 0)))
        px = ((X[inside] + 1.0) * 0.5 * (n - 1)).astype(np.float32)
        py = ((Y[inside] + 1.0) * 0.5 * (n - 1)).astype(np.float32)
        b = {"A": A, "names": names, "px": px, "py": py, "inside": inside, "kR": kR}
        self._bases[key] = b
        return b

    def _fit(self, A, d, w):
        """Weighted least squares, then a few passes that let points far
        off the fitted shapes count less (Tukey's biweight on the scatter):
        a misread place or a glint is a big miss at one place, not a shape."""
        lam = 1e-3 * float(np.mean(A ** 2)) * A.shape[0]
        ww = w.copy()
        for _ in range(4):
            sw = np.sqrt(ww)
            Aw, dw = A * sw[:, None], d * sw
            a = np.linalg.solve(Aw.T @ Aw + lam * np.eye(A.shape[1]), Aw.T @ dw)
            res = d - A @ a
            live = w > 0
            if live.sum() < 10:
                break
            scale = 1.4826 * float(np.median(np.abs(res[live]))) + 1e-12
            u = res / (4.685 * scale)
            ww = w * np.where(np.abs(u) < 1.0, (1.0 - u ** 2) ** 2, 0.0)
        kept = ww > 0
        tot = float(np.sum(w[kept] * d[kept] ** 2)) + 1e-30
        return a, 1.0 - float(np.sum(w[kept] * (d[kept] - A[kept] @ a) ** 2)) / tot, ww

    @staticmethod
    def _fit_fixed(A, d, w):
        """Plain weighted least squares with the weights as given (no
        trimming of its own): how the luck check is fitted, on the very
        points and weights the real fit kept."""
        sw = np.sqrt(w)
        Aw, dw = A * sw[:, None], d * sw
        lam = 1e-3 * float(np.mean(A ** 2)) * A.shape[0]
        a = np.linalg.solve(Aw.T @ Aw + lam * np.eye(A.shape[1]), Aw.T @ dw)
        return 1.0 - float(np.sum((dw - Aw @ a) ** 2)) / (float(np.sum(dw ** 2)) + 1e-30)

    # ── per picture ──
    def update(self, crop, drive_hz, amplitude, t, view=None, mixed=False):
        """`crop`: the camera's grey picture (full resolution), square,
        centred on the mask, as wide as the mask. Returns the latest reading."""
        if view != self.view:
            self._reset(view)
        g = np.asarray(crop, dtype=np.float32)
        if g.ndim == 3:
            g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
        n_full = g.shape[0]
        if amplitude <= 0 and not mixed:
            if self.ref is None or self.ref["n"] != n_full:
                self._silent.append(g)
                self._silent = self._silent[-self.SILENT_LOOKS:]
                if len(self._silent) >= self.SILENT_LOOKS:
                    self.ref = self._make_ref(np.mean(self._silent, axis=0))
            return self.latest
        if self.ref is None or self.ref["n"] != n_full or not drive_hz or t - self._last_t < self.EVERY_S:
            return self.latest
        self._last_t = t
        u, v, conf = self._track(g)
        n = conf.shape[0]
        px_per_mm = (n_full / 2.0) * self.WATER / self.radius_mm
        shift = self.depth_mm * (1.0 - 1.0 / N_WATER)          # mm of apparent shift per unit slope
        # the picture shows the floor at x + shift * slope: the floor's content
        # moves by -shift * slope
        sx = -u / px_per_mm / shift
        sy = -v / px_per_mm / shift
        b = self._basis(drive_hz, n)
        P = (b["px"][:, None], b["py"][:, None])
        dx = cv2.remap(sx.astype(np.float32), *P, cv2.INTER_LINEAR)[:, 0]
        dy = cv2.remap(sy.astype(np.float32), *P, cv2.INTER_LINEAR)[:, 0]
        c = cv2.remap(conf.astype(np.float32), *P, cv2.INTER_LINEAR)[:, 0]
        wp = np.where(c >= self.MIN_CONF, c ** 2, 0.0)
        d, w = np.concatenate([dx, dy]), np.concatenate([wp, wp])
        cover = float(np.mean(c >= self.MIN_CONF))
        if b["A"].shape[1] == 0 or w.sum() <= 0 or cover < 0.2:
            self.latest = {"t": t, "hz": drive_hz, "cover": cover, "explained": None, "shapes": []}
            return self.latest
        a, explained, kept = self._fit(b["A"], d, w)
        # Luck: the same measured slope moved a third of the dish over and a
        # sixth down, where it cannot line up with the dish's round shapes,
        # fitted on exactly the points and weights the real fit kept (so it
        # cannot throw out its own bad points). A wrong-size dish is no test:
        # a wall shape of a 25% bigger dish has nearly the same curve near
        # the wall.
        sh = max(1, self.GRID // 3)
        moved = []
        for comp in (dx, dy):
            full = np.zeros(b["inside"].shape); full[b["inside"]] = comp
            moved.append(np.roll(np.roll(full, sh, axis=1), sh // 2, axis=0)[b["inside"]])
        luck = self._fit_fixed(b["A"], np.concatenate(moved), kept) if kept.sum() > 0 else 0.0
        # each shape: size (mm RMS over the water) and angle (where a crest points)
        by = {}
        for (m, nn, orient, kk, norm), coef in zip(b["names"], a):
            by.setdefault((m, nn), [0.0, 0.0])[orient] = float(coef)
        shapes = []
        for (m, nn), (ac, as_) in by.items():
            size = math.hypot(ac, as_)
            ang = math.degrees(math.atan2(as_, ac) / m) if m else 0.0
            shapes.append((m, nn, size, ang))
        total = sum(s[2] ** 2 for s in shapes) + 1e-30
        # Too little to see: a standing wave passes through flat twice a
        # swing, and a picture taken then shows almost nothing. Judged by the
        # water's own running size, not a set level.
        steady_total = math.sqrt(sum(self._sizes.values())) if self._sizes else None
        faint = steady_total is not None and math.sqrt(total) < 0.4 * steady_total
        shapes = sorted(shapes, key=lambda s: -s[2])
        if not faint and explained > luck:
            # exposure and timing swing each picture's size: keep a running mean square
            for m, nn, size, ang in shapes:
                s0 = self._sizes.get((m, nn), size ** 2)
                self._sizes[(m, nn)] = s0 + 0.2 * (size ** 2 - s0)
        steady = sorted(((m, nn, math.sqrt(v)) for (m, nn), v in self._sizes.items()), key=lambda s: -s[2])
        self.latest = {
            "map": None,
            "t": t, "hz": drive_hz, "cover": cover, "explained": explained, "luck": luck, "faint": faint,
            "shapes": [(m, nn, size, ang, size ** 2 / total) for m, nn, size, ang in shapes[:8]],
            "steady": steady[:8], "coef": a, "names": b["names"], "kR": b["kR"], "n_shapes": len(by),
            "shift_px": float(np.median(np.hypot(u, v)[conf >= self.MIN_CONF])) if (conf >= self.MIN_CONF).any() else 0.0,
        }
        self.latest["map"] = self.height_map(96)
        return self.latest

    def height_map(self, size=160):
        """The fitted surface on a size x size grid over the mask (mm; NaN
        outside the water). The shapes on the grid are worked out once per
        set of shapes and kept: each map is then one matrix product."""
        L = self.latest
        if not L or L.get("explained") is None or L.get("names") is None:
            return None
        key = (tuple(L["names"]), size, round(self.radius_mm, 3))
        cache = getattr(self, "_maps", None)
        if cache is None or cache[0] != key:
            R = self.radius_mm
            g = np.linspace(-1.0, 1.0, size) * R / self.WATER
            X, Y = np.meshgrid(g, g)
            r, th = np.hypot(X, Y), np.arctan2(Y, X)
            cols = []
            for (m, nn, orient, kk, norm) in L["names"]:
                ang = np.cos(m * th) if orient == 0 else np.sin(m * th)
                cols.append((special.jv(m, kk * r) * ang / norm).ravel())
            out = r.ravel() > R
            self._maps = cache = (key, np.stack(cols, axis=1), out)
        eta = cache[1] @ np.asarray(L["coef"])
        eta[cache[2]] = np.nan
        return eta.reshape(size, size)

    def status(self):
        L = self.latest
        if self.ref is None:
            return "Surface: waiting for the silent dish (tone off) to learn the floor"
        if L is None:
            return "Surface: the silent floor is learned; waiting for waves"
        if L.get("explained") is None:
            return f"Surface: the floor can't be tracked over most of the dish (readable {L['cover']:.0%})"
        word = ("the wave is passing through flat" if L.get("faint") else
                "the water is making these shapes" if L["explained"] > L["luck"] + 0.15
                else "no better than luck")
        top = ", ".join(f"({m},{nn}) {s * 1000:.0f} um at {a:+.0f} deg"
                        for m, nn, s, a, share in L["shapes"][:3])
        return (f"Surface: {word} (slope explained {L['explained']:.0%}, luck {L['luck']:.0%}, "
                f"readable {L['cover']:.0%}, floor moved {L.get('shift_px', 0):.1f} px)  |  {top}")


class Background:
    """The surface on its own thread: the finder hands over each picture and
    carries on; if the reading fails it says so once and stops."""

    def __init__(self, surface):
        self.surface = surface
        self.error = None
        self._frames = collections.deque(maxlen=2)
        self._wake = threading.Event()
        threading.Thread(target=self._run, daemon=True, name="cymatic-surface").start()

    def update(self, crop, drive_hz, amplitude, t, view=None, mixed=False):
        if self.error is None and crop is not None:
            self._frames.append((np.array(crop, copy=True), drive_hz, amplitude, t, view, mixed))
            self._wake.set()
        return self.surface.latest

    def _run(self):
        while True:
            self._wake.wait()
            self._wake.clear()
            while self._frames:
                frame = self._frames.popleft()
                try:
                    self.surface.update(*frame)
                except Exception:
                    self.error = traceback.format_exc()
                    print("  [SURFACE] stopped on an error (the finder is not affected):\n" + self.error)
                    return

    def set_dish_mm(self, dish_mm):
        return self.surface.set_dish_mm(dish_mm)

    @property
    def latest(self):
        return self.surface.latest

    def height_map(self, size=160):
        return self.surface.height_map(size)

    def status(self):
        if self.error is not None:
            return "Surface: stopped on an error (see the log)"
        return self.surface.status()

"""Reads cymatic pictures and writes the equation of the water in them.

A search in the spirit of PySR, but its vocabulary is physics, not + x sin.
The only pieces it may build with are what the water allows at this drive
frequency f:

  the dish's own shapes    J_m(k r) cos(m (theta - psi)), k one of the dish's
                           allowed wavenumbers (J_m'(k R) = 0) near the
                           water-wave law's k for half the drive frequency
  rocking at half          cos(pi f t + phi): the Faraday pattern swings at
                           f/2, every shape in it locked to the drive
  edge rings               J_0(k r) cos(2 pi f t + chi): the wall's rings, at
                           the drive frequency itself, k from the same law at f

So every equation it can write is already physical. The search decides which
shapes, how tall, turned how far, and where in the swing:

  eta = sum_i A_i J_m(k r) cos(m (theta - psi_i)) cos(pi f t + phi)
      + sum_j B_j J_0(k_j r) cos(2 pi f t + chi_j)

How it judges an equation: it redraws the pictures the camera would take of
that water (the rig's lamp, measured from the silent dish, bent by the
water's slope, over each exposure) and compares them with the real ones. It
reads a short burst of frames, because one picture can't tell a small wave at
the top of its swing from a big one passing through flat; a few frames a
known time apart can. Simpler wins: a piece is added only when it clearly
improves the redraw. And it must beat the same pictures scrambled (same
brightness spectrum, no structure), or it says no shape stands out rather
than inventing one.

The lamp enters only through the redraw, so a different lamp must give the
same equation for the same water.

Run:  python3 equation_finder.py --hz 30
      (makes cymatics with cymatic_sim.py, reads them, shows both)
"""
import argparse
import math

import cv2
import numpy as np
from scipy import optimize

import cymatic_sim as sim


class Equation:
    """faraday: [(m, n, k, A, psi)] with phase phi (at f/2);
    edge: [(n, k, B, chi)] (at f). Times are from the first frame's start."""

    def __init__(self, hz, faraday, phi, edge, score, exposure_ms):
        self.hz, self.faraday, self.phi, self.edge = hz, faraday, phi, edge
        self.score, self.exposure_ms = score, exposure_ms

    @property
    def terms(self):
        return self.faraday

    def text(self):
        if not self.faraday:
            return "no shape stands out: flat water or unreadable"
        parts = []
        for (m, n, k, A, psi) in self.faraday:
            ang = f" · cos({m}(θ - {math.degrees(psi):.0f}°))" if m else ""
            parts.append(f"{A * 1000:.0f} µm · J{m}({k:.3f}·r){ang}")
        s = "η = [" + " + ".join(parts) + f"] · cos(2π·{self.hz / 2:g}·t + {self.phi:.2f})"
        for (n, k, B, chi) in self.edge:
            s += f"\n    + {B * 1000:.1f} µm · J0({k:.3f}·r) · cos(2π·{self.hz:g}·t + {chi:.2f})"
        return s

    def plain(self):
        if not self.faraday:
            return "no shape stands out"
        s = ", ".join(f"shape ({m},{n}) {A * 1000:.0f} µm turned {math.degrees(psi):.0f}°"
                      for (m, n, k, A, psi) in self.faraday)
        if self.edge:
            s += "; edge rings " + ", ".join(f"{B * 1000:.1f} µm" for (n, k, B, chi) in self.edge)
        return s

    def faraday_height(self, t):
        """The first shape's height (signed) at time t."""
        if not self.faraday:
            return 0.0 * np.asarray(t)
        return self.faraday[0][3] * np.cos(math.pi * self.hz * np.asarray(t) + self.phi)


class Finder:
    """Knows the rig (lamp, lamp height, exposure, dish) and the frequency;
    find(pictures, frame_gap) turns a burst of frames into an Equation."""

    COARSE, FINE = 3.0, 1.5          # blur (grid cells) for searching and polishing

    def __init__(self, lamp, hz, radius=20.0, depth=5.0, lamp_height=200.0, exposure_ms=10.0,
                 brightness=10.0, grid=128, band=0.15):
        self.lamp, self.hz = lamp, float(hz)
        self.H, self.exposure_ms = float(lamp_height), float(exposure_ms)
        # The vocabulary: the dish's shapes for this frequency. The Dish
        # object is used only for its shapes; its physics is not run.
        d = sim.Dish(hz, radius=radius, depth=depth, grid=grid, band=band)
        self.d = d
        pairs, edges = {}, []
        for i, (m, n, k, o, kind) in enumerate(d.modes):
            if kind == "faraday":
                pairs.setdefault((m, n, k), [None, None])[o] = i
            else:
                edges.append((n, k, i))
        self.shapes = [(m, n, k, ic, is_) for (m, n, k), (ic, is_) in sorted(pairs.items())]
        self.edges = edges
        cam = sim.Camera(lamp, lamp_height, exposure_ms, brightness=brightness)
        cam._prepare(d)
        self._light = cv2.cvtColor(cam._light, cv2.COLOR_BGR2GRAY)
        s = cam._s
        fx, fy = lamp.to_px(d.x, d.y)
        self._bx, self._by = fx * s, fy * s
        self._mm = self.H * lamp.px_per_mm * s          # slope -> light-image pixels
        floor = cv2.remap(cam._floor, self._bx, self._by, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT)
        self.floor = cv2.cvtColor(floor, cv2.COLOR_BGR2GRAY)
        self.inside = d.r < 0.97 * d.radius
        self.frame_starts = [0.0]
        # Instants per exposure when redrawing: enough for the frequency (24
        # per drive period), half that while searching.
        self.fine = max(6, math.ceil(self.exposure_ms / 1000.0 * self.hz * 24))
        self.coarse = max(4, math.ceil(self.fine / 2))

    # ── the pieces' slopes ──
    def _grid2(self, a):
        return a.reshape(self.d.grid, self.d.grid)

    def _shape_slope(self, m, n, psi):
        for (mm, nn, k, ic, is_) in self.shapes:
            if (mm, nn) == (m, n):
                d = self.d
                c, s = math.cos(m * psi), math.sin(m * psi)
                gx = c * d.dx[ic] + (s * d.dx[is_] if is_ is not None else 0)
                gy = c * d.dy[ic] + (s * d.dy[is_] if is_ is not None else 0)
                return self._grid2(gx), self._grid2(gy)
        raise KeyError((m, n))

    def _edge_slope(self, n):
        for (nn, k, i) in self.edges:
            if nn == n:
                return self._grid2(self.d.dx[i]), self._grid2(self.d.dy[i])
        raise KeyError(n)

    # ── redrawing ──
    def _light_at(self, sx, sy):
        return cv2.remap(self._light, self._bx + self._mm * sx.astype(np.float32),
                         self._by + self._mm * sy.astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    def redraw(self, faraday, phi, edge=(), samples=6, frames=None):
        """The light the camera would catch from this water (floor removed),
        for each frame, averaged over its exposure, clipped as the camera
        clips. Returns a list, one image per frame."""
        far = [(A, self._shape_slope(m, n, psi)) for (m, n, k, A, psi) in faraday]
        edg = [(B, chi, self._edge_slope(n)) for (n, k, B, chi) in edge]
        starts = self.frame_starts if frames is None else [self.frame_starts[i] for i in frames]
        out = []
        for t0 in starts:
            acc = np.zeros_like(self.floor)
            for j in range(samples):
                t = t0 + (j + 1) * self.exposure_ms / 1000.0 / samples
                sw = math.cos(math.pi * self.hz * t + phi)
                sx = np.zeros_like(self.floor)
                sy = np.zeros_like(self.floor)
                for A, (gx, gy) in far:
                    sx = sx + A * sw * gx
                    sy = sy + A * sw * gy
                for B, chi, (gx, gy) in edg:
                    e = B * math.cos(2 * math.pi * self.hz * t + chi)
                    sx = sx + e * gx
                    sy = sy + e * gy
                acc += self._light_at(sx, sy)
            out.append(np.clip(self.floor + acc / samples, 0, 255) - self.floor)
        return out

    # ── comparing ──
    def observed(self, picture):
        """The light in a camera picture (BGR, any size, the simulation's
        framing: 1.12 x the wall radius each side), floor removed."""
        g = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g = cv2.resize(g, (self.d.grid, self.d.grid), interpolation=cv2.INTER_AREA)
        return np.clip(g - self.floor, 0, None)

    def _ncc(self, a, b, blur):
        a = cv2.GaussianBlur(a, (0, 0), blur)[self.inside]
        b = cv2.GaussianBlur(b, (0, 0), blur)[self.inside]
        a = a - a.mean()
        b = b - b.mean()
        den = math.sqrt(float((a * a).sum() * (b * b).sum()))
        return float((a * b).sum() / den) if den > 0 else 0.0

    def _score(self, obs, models, blur):
        return float(np.mean([self._ncc(o, m, blur) for o, m in zip(obs, models)]))

    # ── searching ──
    AMPS = np.geomspace(0.003, 2.0, 30)

    def _shape_search(self, obs0, angles=24, keep=1):
        """Which shape, turned how far, how steep at one instant: every
        allowed shape x angle x height against the first frame. Returns the
        best (score, terms); with keep > 1, the best `keep` different shapes
        as a list."""
        per_shape = []
        for (m, n, k, ic, is_) in self.shapes:
            best = (-2.0, None)
            psis = [0.0] if m == 0 else np.linspace(0, 2 * math.pi / m, angles, endpoint=False)
            for psi in psis:
                gx, gy = self._shape_slope(m, n, psi)
                for sg in ((1.0, -1.0) if m == 0 else (1.0,)):
                    for A in self.AMPS:
                        model = np.clip(self.floor + self._light_at(sg * A * gx, sg * A * gy), 0, 255) - self.floor
                        sc = self._ncc(obs0, model, self.COARSE)
                        if sc > best[0]:
                            best = (sc, [(m, n, k, sg * A, psi)])
            per_shape.append(best)
        per_shape.sort(key=lambda b: b[0], reverse=True)
        return per_shape[:keep] if keep > 1 else (per_shape[0] if per_shape else (-2.0, None))

    def _swing(self, obs, faraday, edge=(), phases=16, scales=(0.6, 10.0)):
        """Where in its swing the water was, and how tall it really is: every
        point of the swing, and heights from scales[0] to scales[1] times the
        current guess, against all the frames."""
        best = (-2.0, faraday, 0.0)
        for phi in np.linspace(0, 2 * math.pi, phases, endpoint=False):
            for scale in np.geomspace(scales[0], scales[1], 12):
                ff = [(m, n, k, A * scale, psi) for (m, n, k, A, psi) in faraday]
                sc = self._score(obs, self.redraw(ff, phi, edge, samples=self.coarse), self.FINE)
                if sc > best[0]:
                    best = (sc, ff, phi)
        return best[1], best[2], best[0]

    def _edge_search(self, obs, faraday, phi, base_score):
        """The wall's rings: tried for each edge shape, kept if they help."""
        edge = []
        score = base_score
        for (n, k, i) in self.edges:
            best = (score, None)
            for B in np.geomspace(0.5e-3, 60e-3, 10):
                for chi in np.linspace(0, 2 * math.pi, 8, endpoint=False):
                    sc = self._score(obs, self.redraw(faraday, phi, edge + [(n, k, B, chi)],
                                                      samples=self.coarse),
                                     self.FINE)
                    if sc > best[0]:
                        best = (sc, (n, k, B, chi))
            if best[1] is not None and best[0] - score > 0.01:
                edge.append(best[1])
                score = best[0]
        return edge

    def _refine(self, obs, faraday, phi, edge):
        """Polish every number together against the full redraw (Nelder-Mead)."""
        x0 = [phi]
        for (m, n, k, A, psi) in faraday:
            x0 += [math.log(abs(A)), psi]
        for (n, k, B, chi) in edge:
            x0 += [math.log(B), chi]
        signs = [math.copysign(1.0, t[3]) for t in faraday]
        nf = len(faraday)

        def unpack(x):
            ff = [(m, n, k, signs[i] * math.exp(x[1 + 2 * i]), x[2 + 2 * i])
                  for i, (m, n, k, A, psi) in enumerate(faraday)]
            ee = [(n, k, math.exp(x[1 + 2 * nf + 2 * j]), x[2 + 2 * nf + 2 * j])
                  for j, (n, k, B, chi) in enumerate(edge)]
            return ff, x[0], ee

        def cost(x):
            ff, ph, ee = unpack(x)
            return -self._score(obs, self.redraw(ff, ph, ee, samples=self.fine), self.FINE)

        res = optimize.minimize(cost, x0, method="Nelder-Mead",
                                options=dict(maxiter=200 * len(x0), xatol=1e-3, fatol=1e-4))
        ff, ph, ee = unpack(res.x)
        clean = []
        for (m, n, k, A, psi) in ff:
            if m and A < 0:
                A, psi = -A, psi + math.pi / m
            if m:
                psi = psi % (2 * math.pi / m)
            clean.append((m, n, k, A, psi))
        return clean, ph % (2 * math.pi), ee, -res.fun

    def scrambled(self, obs, seed=0):
        """A frame with its structure destroyed: same brightness spectrum,
        random phases."""
        rng = np.random.default_rng(seed)
        F = np.fft.fft2(obs * self.inside)
        sc = np.real(np.fft.ifft2(np.abs(F) * np.exp(2j * math.pi * rng.random(obs.shape))))
        sc = (sc - sc.min()) * self.inside
        return sc.astype(np.float32) * (obs[self.inside].mean() / max(sc[self.inside].mean(), 1e-9))

    def find(self, pictures, times=None, max_shapes=2, gain=0.04, stand_out=0.15):
        """Frames (BGR pictures) taken at `times` (seconds; each exposure's
        start, from the first) -> (Equation, report). The frames should catch
        the water at different points of its swing: a camera whose frame rate
        isn't locked to the drive does that over a few seconds."""
        if not isinstance(pictures, (list, tuple)):
            pictures = [pictures]
        self.frame_starts = list(times) if times is not None else [0.0] * len(pictures)
        obs = [self.observed(p) for p in pictures]
        report = {}
        # A quick look at every frame; shapes ranked by their mean score.
        tally = {}
        for o in obs:
            for sc, terms in self._shape_search(o, keep=len(self.shapes)):
                key = terms[0][:2]
                tally.setdefault(key, [0.0, terms])[0] += sc / len(obs)
        firsts = sorted(((v[0], v[1]) for v in tally.values()), key=lambda r: r[0], reverse=True)[:4]
        sc1 = firsts[0][0]
        sc_scr, _ = self._shape_search(self.scrambled(obs[0]), angles=12)
        # Flat water redraws as the lamp's dots alone. A shape only counts if
        # it explains the pictures clearly better than that, and better than
        # the same picture scrambled; otherwise nothing is invented.
        flat = float(np.mean([self._ncc(o, m, self.COARSE)
                              for o, m in zip(obs, self.redraw([], 0.0, samples=1))]))
        report.update(first_search=sc1, scrambled=sc_scr, flat=flat,
                      stands_out=min(sc1 - sc_scr, sc1 - flat))
        if firsts[0][1] is None or report["stands_out"] < stand_out:
            return Equation(self.hz, [], 0.0, [], sc1, self.exposure_ms), report
        # Like PySR's population: a few candidate shapes are carried on, and
        # the full redraw over every frame decides between them.
        swung = sorted((self._swing(obs, f) for _, f in firsts), key=lambda r: r[2], reverse=True)
        best = None
        for far, phi, sw in swung:
            # The wall's rings bend the light too: find them and the swing in
            # turn, each given the other, then polish everything together.
            edge = []
            for _ in range(2):
                edge = self._edge_search(obs, far, phi, sw)
                far, phi, sw = self._swing(obs, far, edge, scales=(0.4, 2.5))
            cand = self._refine(obs, far, phi, edge)
            report[f"candidate ({far[0][0]},{far[0][1]})"] = cand[3]
            if best is None or cand[3] > best[3]:
                best = cand
        far, phi, edge, score = best
        # The winner's swing, searched closely: a big wave caught near flat
        # and a small one near its top differ only in how the frames smear.
        best_sw = (-2.0, far, phi)
        for ph in np.linspace(0, 2 * math.pi, 36, endpoint=False):
            for scale in np.geomspace(0.25, 2.5, 16):
                ff = [(m, n, k, A * scale, psi) for (m, n, k, A, psi) in far]
                sc = self._score(obs, self.redraw(ff, ph, edge, samples=self.coarse), self.FINE)
                if sc > best_sw[0]:
                    best_sw = (sc, ff, ph)
        cand = self._refine(obs, best_sw[1], best_sw[2], edge)
        if cand[3] > score:
            far, phi, edge, score = cand
        report["one_shape"] = score
        while len(far) < max_shapes:
            used = {(t[0], t[1]) for t in far}
            best = (score, None)
            for (m, n, k, ic, is_) in self.shapes:
                if (m, n) in used:
                    continue
                psis = [0.0] if m == 0 else np.linspace(0, 2 * math.pi / m, 12, endpoint=False)
                for psi in psis:
                    for frac in np.geomspace(0.05, 1.0, 8):
                        ff = far + [(m, n, k, frac * abs(far[0][3]), psi)]
                        sc = self._score(obs, self.redraw(ff, phi, edge, samples=self.coarse), self.FINE)
                        if sc > best[0]:
                            best = (sc, ff)
            if best[1] is None:
                break
            f2, ph2, e2, s2 = self._refine(obs, best[1], phi, edge)
            report[f"{len(f2)}_shapes"] = s2
            if s2 - score < gain:
                break                                       # simpler wins
            far, phi, edge, score = f2, ph2, e2, s2
        report["stands_out"] = min(score - sc_scr, score - flat)
        return Equation(self.hz, far, phi, edge, score, self.exposure_ms), report


# ── trying it on the simulation, where the true equation is known ──
SPREAD = (0.0, 0.0137, 0.0391, 0.0712, 0.0953, 0.1269)   # frame starts (s): different
                                                         # points of any swing


def burst_with_truth(dish, camera, times=SPREAD):
    """Take pictures of a simulated dish at `times` as a camera would, and
    record the truth while they are taken: the strongest shape (m, n), its
    angle, and its height at each instant of each exposure (with the time
    from the first frame's start)."""
    m_, n_, _ = dish.strongest(1)[0]
    idx = [i for i, md in enumerate(dish.modes) if md[0] == m_ and md[1] == n_ and md[4] == "faraday"]
    t_start = dish.t
    seen, states = [], []
    real_advance = dish.advance

    def advance(seconds):
        real_advance(seconds)
        seen.append(dish.t - t_start)
        states.append(dish.q.copy())
    pics = []
    for f, t in enumerate(times):
        if f:
            real_advance(t - (dish.t - t_start))
        dish.advance = advance
        try:
            pics.append(camera.expose(dish))
        finally:
            del dish.advance
    q = np.array(states)
    a_c = q[:, idx[0]]
    a_s = q[:, idx[1]] if len(idx) > 1 else np.zeros(len(q))
    i_big = int(np.argmax(np.hypot(a_c, a_s)))
    psi = (math.atan2(a_s[i_big], a_c[i_big]) / m_) % (2 * math.pi / m_) if m_ else 0.0
    heights = a_c * math.cos(m_ * psi) + a_s * math.sin(m_ * psi) if m_ else a_c
    return pics, dict(m=m_, n=n_, psi=psi, times=np.array(seen), heights=heights,
                      swing=dish.strongest(1)[0][2])


def water_error(eq, tr):
    """How far the found water is from the true water during the pictures:
    RMS height difference over every exposure instant, as a share of the true
    RMS height (a shape upside down is the same shape turned, so the closer
    sign counts); and the angle difference in degrees, folded by symmetry."""
    if not eq.faraday:
        return 1.0, 180.0
    m = tr["m"]
    period = 2 * math.pi / m if m else 2 * math.pi
    d = (eq.faraday[0][4] - tr["psi"]) % period
    flip = 1.0
    if m and min(d, period - d) > period / 4:
        d = (d - period / 2) % period
        flip = -1.0
    ang = math.degrees(min(d, period - d))
    true_h = tr["heights"]
    found = eq.faraday_height(tr["times"])
    scale = max(float(np.sqrt(np.mean(true_h ** 2))), 1e-9)
    err = min(np.sqrt(np.mean((s * flip * found - true_h) ** 2)) for s in (1.0, -1.0)) / scale
    return float(err), ang


def demo(hz, drive_mult, seconds, seed, frames=6, show=True, save=None):
    lamp = sim.Lamp()
    dish = sim.Dish(hz, seed=seed)
    dish.drive_g = drive_mult * dish.onset_g()
    dish.advance(seconds)
    cam = sim.Camera(lamp)
    times = SPREAD[:frames]
    pics, tr = burst_with_truth(dish, cam, times)
    finder = Finder(lamp, hz)
    eq, rep = finder.find(pics, times)
    err, ang = water_error(eq, tr)
    print(f"made by the physics at {hz:g} Hz, {drive_mult:g} x onset: shape ({tr['m']},{tr['n']}) "
          f"turned {math.degrees(tr['psi']):.0f}°, swing {tr['swing'] * 1000:.0f} µm")
    print("found:", eq.text())
    print(f"       {eq.plain()}")
    print(f"       redraw match {eq.score:.2f} (scrambled best {rep['scrambled']:.2f}); "
          f"height error {err:.0%}, angle off {ang:.1f}°")
    if save or show:
        obs = finder.observed(pics[0])
        red = finder.redraw(eq.faraday, eq.phi, eq.edge, samples=12, frames=[0])[0] if eq.faraday \
            else np.zeros_like(obs)
        S = 320

        def tile(img):
            img = np.clip(img, 0, 255).astype(np.uint8)
            return cv2.resize(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), (S, S), interpolation=cv2.INTER_NEAREST)
        both = np.hstack([cv2.resize(pics[0], (S, S), interpolation=cv2.INTER_AREA), tile(obs), tile(red)])
        if save:
            cv2.imwrite(save, both)
        if show:
            import matplotlib.pyplot as plt
            fig = plt.figure("Equation finder", figsize=(12, 5.6))
            ax = fig.add_axes([0.01, 0.27, 0.98, 0.66])
            ax.imshow(cv2.cvtColor(both, cv2.COLOR_BGR2RGB))
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title("the cymatic   |   its light   |   redrawn from the equation it wrote", fontsize=10)
            fig.text(0.02, 0.03, f"true: shape ({tr['m']},{tr['n']}) turned {math.degrees(tr['psi']):.0f}°\n"
                     + "found: " + eq.text() + f"\nheight error {err:.0%}, angle off {ang:.1f}°",
                     fontsize=9, family="monospace")
            plt.show()
    return eq, rep, tr


def main(argv=None):
    ap = argparse.ArgumentParser(description="Read cymatics and write their equation.")
    ap.add_argument("--hz", type=float, default=30.0)
    ap.add_argument("--drive", type=float, default=1.3, help="x this frequency's onset")
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", default=None)
    ap.add_argument("--no-window", action="store_true")
    a = ap.parse_args(argv)
    demo(a.hz, a.drive, a.seconds, a.seed, a.frames, show=not a.no_window, save=a.save)


if __name__ == "__main__":
    main()

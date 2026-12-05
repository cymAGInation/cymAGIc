"""Analysis by synthesis: the cymatic written as a formula, checked against
the picture, by an analyzer that improves its own constants. Unsupervised:
nothing is labelled, no pictures are kept, nothing is forecast.

THE FORMULA
At drive frequency f the water's surface is a sum of the dish's modes whose
wavenumber sits at the Faraday wavenumber (modes.py):

    eta(r, theta) = sum_i  a_i  J_m(k_mn r) cos(m (theta - theta_i))

The camera sees light reflected off the slope of that surface, the same for
a crest and a trough, so to first order the picture is the slope squared:

    picture  ~  |grad eta|^2  =  sum_ij  C_ij  (grad psi_i . grad psi_j)

which is LINEAR in the products C_ij = a_i a_j. So the mode content of a
picture is found by ordinary least squares, with no search: fit the picture
with the products of the allowed modes' slopes, read the amplitudes a_i and
the angles theta_i back out of C. An edge-wave term (the wall's waves at the
drive frequency, the same all the way round) and a smooth shading term stand
beside them.

HOW IT KNOWS HOW WELL IT IS DOING
"Rebuilt" is the share of the picture (beyond smooth shading) the formula
reproduces. Any set of a couple of hundred smooth functions rebuilds some of
any picture, so the same fit is also made with the SAME modes at the WRONG
size: every water radius from 0.70 to 1.06 of the mask is tried, and the
middle of those results is what wrong-sized modes rebuild. The gap between
the two is the score: how much better the dish's own modes
explain the picture than modes that could not be standing in it.

HOW IT IMPROVES ITSELF
The formula rests on constants nobody measured: how much of the mask the
water fills, and where the pattern's centre is. A mode fitted at the wrong
size or off-centre is the wrong mode. The analyzer holds its current
constants (the champion). As it watches, it surveys every radius and every
centre in range, a slice per look, and keeps a running map of the score
each would have had. Whenever the map's best differs from the champion, the
best becomes the challenger and the two analyse the same FRESH looks; the
challenger takes over only if it is reliably better on water it was not
chosen from. (Small steps from the current constants were tried first and
settled on a wrong radius that looked good locally; the survey is what
finds the right one.) The dish, in other words, teaches the analyzer its
own size and centre, and "how well am I doing" goes up only when the water
says so.

On the rig's screenshots (2026-11-13), before any tuning: the half-formed
60 Hz pattern was rebuilt 40% (wrong-sized modes 24%), the full 75 Hz one
48% (37%), the 30 Hz rings 13% (4%), and all three scored best at the same
water radius, 0.86-0.89 of the mask. Allowing more modes rebuilt more of
every picture and scored WORSE, as it should. A "perfect" 60 Hz picture and
a full 30 Hz one were not captured: the formula is a first-order one.
"""
import collections
import math
import threading
import traceback

import cv2
import numpy as np
from scipy import special

import faraday
import modes

RES = 96
HALF = RES / 2.0
INNER = 0.74 * HALF          # inside the lamp's ring of reflections
RHO = np.round(np.arange(0.70, 1.061, 0.02), 2)     # water radius as a share of the mask: every size tried
SHIFT = 6                                           # the centre is looked for this far from the mask's (px)
SHIFTS = [(dx, dy) for dx in range(-SHIFT, SHIFT + 1) for dy in range(-SHIFT, SHIFT + 1)]


def _grid(dx, dy):
    yy, xx = np.mgrid[:RES, :RES].astype(np.float64)
    c = (RES - 1) / 2.0
    ex, ey = xx - c - dx, yy - c - dy
    r = np.hypot(ex, ey)
    inside = r < INNER
    return r[inside], np.arctan2(ey, ex)[inside], inside


class Basis:
    """The formula's building blocks for one frequency and one set of
    constants, orthogonalised once so a picture is analysed by a projection."""

    def __init__(self, drive_hz, rho, dx, dy, tol, radius_mm, depth_mm, keep_columns=False):
        rr, tt, self.inside = _grid(dx, dy)
        rs = np.maximum(rr, 1e-6)
        # The outer quarter of the fitted disc counts for less and less: next
        # to the lamp's ring the reflections wobble with the water, and a
        # wall-hugging mode (large m, n = 1) will happily "explain" that
        # wobble. On the rig's pictures, unweighted, such modes took most of
        # the mode content of patterns that plainly sit in the middle.
        self.w = np.clip((INNER - rr) / (0.25 * INNER), 0.0, 1.0)
        water_px = rho * HALF
        self.kR, self.allowed = modes.dish_modes(drive_hz, radius_mm, depth_mm, tol=tol)
        # The ten nearest the Faraday wavenumber: at high frequencies the
        # list grows, and with it the fit's power to rebuild anything.
        self.allowed = self.allowed[:10]
        grads, self.labels = [], []
        for m, n, j in self.allowed:
            k = j / water_px
            jm, djm = special.jv(m, k * rr), k * special.jvp(m, k * rr)
            parts = [(djm, np.zeros_like(rr), 0)] if m == 0 else [
                (djm * np.cos(m * tt), -(m / rs) * jm * np.sin(m * tt), 0),
                (djm * np.sin(m * tt), (m / rs) * jm * np.cos(m * tt), 1)]
            for gr, gt, which in parts:
                # Unit mean-square slope, so C_ii is that mode's slope energy.
                norm = math.sqrt(float(np.mean(self.w ** 2 * (gr * gr + gt * gt)))) + 1e-12
                grads.append((gr / norm, gt / norm))
                self.labels.append((m, n, which))
        cols, self.pairs = [], []
        for i in range(len(grads)):
            for j2 in range(i, len(grads)):
                cols.append(grads[i][0] * grads[j2][0] + grads[i][1] * grads[j2][1])
                self.pairs.append((i, j2))
        self.n_modes = len(grads)
        self.col_of = {pair: c for c, pair in enumerate(self.pairs)}
        # Which functions belong to which mode (one for m = 0, two otherwise).
        self.funcs_of = collections.defaultdict(list)
        for fi, (m, n, _which) in enumerate(self.labels):
            self.funcs_of[(m, n)].append(fi)
        mm_per_px = radius_mm / water_px
        k_edge = 2.0 * math.pi / (faraday.edge_mm(drive_hz, depth_mm) / mm_per_px)
        cols.append(special.jv(1, k_edge * rr) ** 2)          # the wall's rings
        x = rr / INNER
        # Smooth shading, not pattern: a level, a tilt either way, a bowl.
        shade = [np.ones_like(rr), x * np.cos(tt), x * np.sin(tt), x ** 2, x ** 4]
        a = np.stack(cols + shade, axis=1) * self.w[:, None]
        q, self.r = np.linalg.qr(a)
        self.q = q.astype(np.float32)
        self.q_shade = np.linalg.qr(np.stack(shade, axis=1) * self.w[:, None])[0].astype(np.float32)
        self.w = self.w.astype(np.float32)
        self.n_cols = a.shape[1]
        self.shade_cols = list(range(a.shape[1] - len(shade), a.shape[1]))
        self.edge_col = len(self.pairs)
        self.a = a.astype(np.float32) if keep_columns else None
        self.gram = (a.T @ a) if keep_columns else None

    # ── the formula, one mode at a time ──
    def _explained(self, cols, b):
        g = self.gram[np.ix_(cols, cols)]
        coef = np.linalg.lstsq(g, b[cols], rcond=1e-10)[0]
        return float(b[cols] @ coef), coef

    def greedy(self, picture, steps=4):
        """Build the formula a mode at a time: at each step add the mode (or
        the edge waves) that rebuilds the most more of the picture, with its
        products with the modes already chosen. Returns [(what, gain,
        angle)], what = (m, n) or "edge", gain = the share of the picture
        (beyond smooth shading) it added, and the total rebuilt."""
        y = picture[self.inside].astype(np.float64) * self.w
        b = self.a.T.astype(np.float64) @ y
        total = float(y @ y)
        have = list(self.shade_cols)
        ss, _ = self._explained(have, b)
        beyond = total - ss + 1e-12
        chosen, funcs, out = [], [], []
        candidates = list(self.funcs_of) + ["edge"]
        for _ in range(steps):
            best = None
            for cand in candidates:
                if cand in chosen:
                    continue
                if cand == "edge":
                    new = [self.edge_col]
                else:
                    mine = self.funcs_of[cand]
                    new = [self.col_of[(min(i, j2), max(i, j2))] for i in mine for j2 in mine if i <= j2]
                    new += [self.col_of[(min(i, j2), max(i, j2))] for i in mine for j2 in funcs]
                got, _ = self._explained(have + new, b)
                if best is None or got > best[0]:
                    best = (got, cand, new)
            if best is None:
                break
            got, cand, new = best
            out.append([cand, (got - ss) / beyond, None])
            chosen.append(cand)
            have += new
            ss = got
            if cand != "edge":
                funcs += self.funcs_of[cand]
        # Angles, from the joint fit of everything chosen.
        _, coef = self._explained(have, b)
        at = {c: v for c, v in zip(have, coef)}
        for item in out:
            cand = item[0]
            if cand != "edge" and cand[0] >= 1:
                i, j2 = self.funcs_of[cand]
                cc, ss2, cs = at[self.col_of[(i, i)]], at[self.col_of[(j2, j2)]], 0.5 * at[self.col_of[(i, j2)]]
                item[2] = (math.degrees(0.5 * math.atan2(2.0 * cs, cc - ss2)) / cand[0]) % (180.0 / cand[0])
        return [tuple(i) for i in out], (ss - (total - beyond)) / beyond

    def shares(self, ys):
        """Rebuilt share for many pictures at once: ys is (pixels, n),
        already cut to the inner disc."""
        ys = ys * self.w[:, None]
        total = np.einsum("ij,ij->j", ys, ys)
        shade = self.q_shade.T @ ys
        fit = self.q.T @ ys
        beyond = total - np.einsum("ij,ij->j", shade, shade)
        left = total - np.einsum("ij,ij->j", fit, fit)
        return 1.0 - left / (beyond + 1e-9)

    def rebuilt(self, picture):
        """(share of the picture beyond smooth shading that the formula
        reproduces, the fitted coefficients)."""
        y = picture[self.inside].astype(np.float32)
        proj = (self.q.T @ (y * self.w)).astype(np.float64)
        return float(self.shares(y[:, None])[0]), proj

    def content(self, proj):
        """The mode content from a fit: [(m, n, share of the slope energy,
        angle in degrees or None)], strongest first, the edge waves' share
        of the fitted energy, and how much of the Faraday part is ONE
        standing wave (1 = all modes locked together)."""
        coef = np.linalg.solve(self.r, proj)
        c = np.zeros((self.n_modes, self.n_modes))
        for (i, j2), v in zip(self.pairs, coef[:len(self.pairs)]):
            c[i, j2] = c[j2, i] = v if i == j2 else 0.5 * v
        # A real surface gives a positive-semidefinite C; the fit's negative
        # part is noise and model error.
        w, v = np.linalg.eigh(c)
        w = np.clip(w, 0.0, None)
        # Modes standing together give a C of rank one (rank two if they are
        # out of step); what the fit puts beyond that is noise and what the
        # formula leaves out, and it is not counted as mode content.
        keep = np.argsort(w)[-2:]
        c = (v[:, keep] * w[keep]) @ v[:, keep].T
        total = float(np.trace(c)) + 1e-12
        out, i = [], 0
        while i < self.n_modes:
            m, n, _which = self.labels[i]
            if m == 0:
                out.append((m, n, float(c[i, i]) / total, None))
                i += 1
            else:
                cc, ss, cs = c[i, i], c[i + 1, i + 1], c[i, i + 1]
                angle = math.degrees(0.5 * math.atan2(2.0 * cs, cc - ss)) / m
                out.append((m, n, float(cc + ss) / total, angle % (180.0 / m)))
                i += 2
        out.sort(key=lambda t: -t[2])
        edge = max(float(coef[len(self.pairs)]), 0.0)
        return out, edge / (edge + total), float(w.max()) / (float(w.sum()) + 1e-12)


class Synthesis:
    LOOK_S = 0.5             # one look: this long of frames at one drive, averaged
    TRIAL = 12               # looks a challenger is compared over, at most
    TOL = 0.06               # how far from the Faraday wavenumber a mode may sit

    def __init__(self, dish_mm=40.0, depth_mm=5.0):
        self.radius_mm, self.depth_mm = dish_mm / 2.0, depth_mm
        self.tried, self.kept = 0, 0
        self._rng = np.random.default_rng(0)
        self.drive = None
        self._bases = {}
        self._details = {}
        self._reset_view(None)

    def _reset_view(self, view):
        """A moved mask: where the water sits in it must be learned again."""
        self.view = view
        self.silent, self.silent_n = None, 0
        self.champion = (int(np.argmin(np.abs(RHO - 0.90))), 0, 0)    # (radius index, dx, dy)
        self._forget_survey()
        self.latest = None

    def _forget_survey(self):
        self._buf = None
        self.survey = np.full((len(RHO), len(SHIFTS)), np.nan)
        self.null = np.full((len(RHO), len(SHIFTS)), np.nan)      # the same survey of scrambled looks
        self._null_best = collections.deque(maxlen=60)
        self._slice = 0
        self.challenger, self._diffs = None, []

    # ── building blocks for this frequency, one size at a time ──
    def _warming(self, drive_hz):
        """Build at most one missing size per frame (a few hundredths of a
        second each), so the finder's loop never stalls. True while any is
        missing."""
        if self.drive is None or abs(self.drive - drive_hz) > 0.05:
            self.drive = drive_hz
            self._bases = {}
            self._details = {}
            self._forget_survey()
        for i, rho in enumerate(RHO):
            if i not in self._bases:
                self._bases[i] = Basis(drive_hz, float(rho), 0.0, 0.0, self.TOL,
                                       self.radius_mm, self.depth_mm)
                return True
        return False

    def _detail(self, drive_hz, i):
        """The building blocks of one size with their columns kept, for the
        mode-at-a-time formula (two are held: the champion's and a wrong one)."""
        d = self._details.get(i)
        if d is None:
            d = self._details[i] = Basis(drive_hz, float(RHO[i]), 0.0, 0.0, self.TOL,
                                         self.radius_mm, self.depth_mm, keep_columns=True)
            while len(self._details) > 3:
                self._details.pop(next(iter(self._details)))
        return d

    def _picture(self, look):
        """The look minus the silent dish. Not filtered: the formula's
        building blocks are not, and filtering one side of a fit and not the
        other spreads a mode's energy onto its neighbours. Slow shading is a
        term of the fit instead."""
        return (look - self.silent).astype(np.float32)

    def _scramble(self, pic):
        f = np.fft.fft2(pic)
        phase = np.angle(np.fft.fft2(self._rng.normal(size=pic.shape)))    # a real picture's phases: symmetric
        return np.real(np.fft.ifft2(np.abs(f) * np.exp(1j * phase))).astype(np.float32)

    def _centred(self, pic, dx, dy):
        """The picture moved so a pattern centred (dx, dy) from the mask's
        centre sits on the building blocks' centre."""
        if dx == 0 and dy == 0:
            return pic
        m = np.float32([[1, 0, -dx], [0, 1, -dy]])
        return cv2.warpAffine(pic, m, (RES, RES), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    def _sizes(self, pic, dx, dy):
        """Rebuilt share at every water radius, for one centre."""
        inside = self._bases[0].inside
        y = self._centred(pic, dx, dy)[inside].astype(np.float32)[:, None]
        return np.array([float(self._bases[i].shares(y)[0]) for i in range(len(RHO))])

    # ── per frame ──
    _new_radius = None       # a size handed over from another thread, applied on the next frame

    def set_dish_mm(self, dish_mm, tolerance=0.05):
        """A new water diameter (mm), measured from the pattern by the
        finder's size readout. Applied at the start of the next frame (this
        runs on its own thread): every size's building blocks are made again.
        True when it will change."""
        if not dish_mm or dish_mm <= 0 or abs(float(dish_mm) / (2.0 * self.radius_mm) - 1.0) < tolerance:
            return False
        self._new_radius = float(dish_mm) / 2.0
        return True

    def update(self, crop, drive_hz, amplitude, t, view=None, mixed=False):
        if self._new_radius is not None:
            self.radius_mm, self._new_radius = self._new_radius, None
            self.drive = None                 # rebuilds the bases at the new size
            self._bases, self._details = {}, {}
            self._forget_survey()
        if view != self.view:
            self._reset_view(view)
        g = np.asarray(crop, dtype=np.float32)
        if g.shape != (RES, RES):
            g = cv2.resize(g, (RES, RES), interpolation=cv2.INTER_AREA)
        amplitude, drive_hz = float(amplitude), float(drive_hz or 0.0)
        if amplitude <= 0 and not mixed:
            self.silent_n += 1
            self.silent = g.copy() if self.silent is None else \
                self.silent + (g - self.silent) / min(self.silent_n, 40)
            self._buf = None
            return self.latest
        if self.silent is None or self.silent_n < 8 or mixed or drive_hz <= 0:
            return self.latest
        if self._warming(drive_hz):
            self._buf = None
            return self.latest
        buf = self._buf
        if buf is None or abs(buf[1] - amplitude) > 1e-9 or t - buf[3] > 1.0:
            buf = self._buf = [t, amplitude, [], t]
        buf[2].append(g)
        buf[3] = t
        if t - buf[0] < self.LOOK_S or len(buf[2]) < 2:
            return self.latest
        pic = self._picture(np.mean(buf[2], axis=0))
        self._buf = None

        # The champion's analysis of this look, and what wrong sizes rebuild.
        ri, dx, dy = self.champion
        sizes = self._sizes(pic, dx, dy)
        wrong = float(np.median(sizes))
        share = float(sizes[ri])

        # The survey: one radius, every centre, each look. Scores are kept
        # against this look's own wrong-size level so slices from different
        # looks can be compared.
        gi = self._slice
        self._slice = (self._slice + 1) % len(RHO)
        inside = self._bases[0].inside
        ys = np.stack([self._centred(pic, sx, sy)[inside] for sx, sy in SHIFTS], axis=1).astype(np.float32)
        got = self._bases[gi].shares(ys) - wrong
        old = self.survey[gi]
        self.survey[gi] = np.where(np.isnan(old), got, old + 0.5 * (got - old))

        # The scrambled twin: the same look with every spatial frequency
        # kept at its strength and given a random phase, so it has the
        # look's texture and none of its structure. It goes through the same
        # survey. The best the scrambled survey reaches is what this much
        # searching finds in a picture with no modes in it at all.
        twin = self._scramble(pic)
        t_wrong = float(np.median(self._sizes(twin, 0, 0)))
        ts = np.stack([self._centred(twin, sx, sy)[inside] for sx, sy in SHIFTS], axis=1).astype(np.float32)
        t_got = self._bases[gi].shares(ts) - t_wrong
        t_old = self.null[gi]
        self.null[gi] = np.where(np.isnan(t_old), t_got, t_old + 0.5 * (t_got - t_old))
        if not np.isnan(self.null).any():
            self._null_best.append(float(np.max(self.null)))

        # The trial: challenger and champion on the same fresh look.
        if self.challenger is not None:
            ci, cx, cy = self.challenger
            c_sizes = self._sizes(pic, cx, cy)
            self._diffs.append((float(c_sizes[ci]) - float(np.median(c_sizes))) - (share - wrong))
            if len(self._diffs) >= 4:
                d = np.asarray(self._diffs)
                z = float(d.mean()) / (float(d.std(ddof=1)) / math.sqrt(d.size) + 1e-9)
                better = d.mean() > 0.003 and z > (3.0 if d.size < self.TRIAL else 2.0)
                if better or z < -2.0 or d.size >= self.TRIAL:
                    self.tried += 1
                    if better:
                        self.champion = self.challenger
                        self.kept += 1
                        ri, dx, dy = self.champion
                        sizes, wrong, share = c_sizes, float(np.median(c_sizes)), float(c_sizes[ci])
                    else:
                        # Not proven: the survey's memory of it was too kind.
                        self.survey[ci, SHIFTS.index((cx, cy))] = share - wrong - 0.01
                    self.challenger, self._diffs = None, []
        elif not np.isnan(self.survey).any():
            bi, bs = np.unravel_index(int(np.argmax(self.survey)), self.survey.shape)
            best = (int(bi), SHIFTS[bs][0], SHIFTS[bs][1])
            mine = self.survey[ri, SHIFTS.index((dx, dy))]
            # Its constants are only ever learned from water it can read:
            # the survey's best must itself stand out from the scrambled
            # twins. Flat or churning water has a "best" size and centre
            # too (the top of the noise), and following that would unlearn
            # what a clear pattern taught.
            readable = False
            if len(self._null_best) >= 8:
                nb = np.asarray(self._null_best)
                readable = self.survey[bi, bs] > float(nb.mean()) + self.STANDS_OUT * (float(nb.std()) + 0.005)
            if readable and best != self.champion and self.survey[bi, bs] > mine + 0.005:
                self.challenger, self._diffs = best, []

        # The formula, a mode at a time. A step is kept only while it adds
        # more than the same step adds with wrong-sized modes: that is what
        # any mode-shaped function would have added by chance.
        centred = self._centred(pic, dx, dy)
        wi = (ri + len(RHO) // 2) % len(RHO)            # a size well away from the champion's
        mine, _all = self._detail(drive_hz, ri).greedy(centred)
        chance, _c = self._detail(drive_hz, wi).greedy(centred)
        formula = []
        for (what, gain, angle), (_w, c_gain, _a) in zip(mine, chance):
            if gain <= c_gain:
                break
            formula.append((what, gain, angle, c_gain))
        # Does it stand out from its scrambled twins? The champion's place
        # in the survey against the best the scrambled survey reached, in
        # units of how much that best moves from look to look.
        stands = None
        if len(self._null_best) >= 8 and not np.isnan(self.survey).any():
            nb = np.asarray(self._null_best)
            mine_now = float(self.survey[ri, SHIFTS.index((dx, dy))])
            stands = (mine_now - float(nb.mean())) / (float(nb.std()) + 0.005)
        self.latest = dict(
            stands_out=stands,
            rebuilt=share, wrong=wrong, score=share - wrong,
            formula=formula, kR=self._bases[ri].kR,
            constants=dict(rho=float(RHO[ri]), dx=dx, dy=dy),
            tried=self.tried, kept=self.kept,
            surveyed=float(np.mean(~np.isnan(self.survey))))
        return self.latest

    STANDS_OUT = 3.0         # this many of the scrambled best's own swings above it

    def formula(self):
        s = self.latest
        if s is None:
            return ""
        if s["stands_out"] is None:
            return "checking against scrambled pictures"
        if s["stands_out"] < self.STANDS_OUT or not s["formula"]:
            return "no mode of the dish stands out"
        parts = []
        for what, gain, angle, _chance in s["formula"]:
            name = "edge waves" if what == "edge" else f"({what[0]},{what[1]})"
            parts.append(name + ("" if angle is None else f" at {angle:.0f}\u00b0") + f" [{100 * gain:.0f}%]")
        return " + ".join(parts)

    def status(self):
        s = self.latest
        if s is None:
            return "Analysis: waiting for the silent dish, then a pattern"
        k = s["constants"]
        if s["surveyed"] < 1.0:
            return f"Analysis: surveying its own size and centre ({100 * s['surveyed']:.0f}%)"
        tuned = (f"self-tuned: water {k['rho']:.2f} of mask, centre {k['dx']:+d},{k['dy']:+d} "
                 f"({s['kept']} of {s['tried']} changes kept)")
        if s["stands_out"] is None:
            return f"Analysis: checking against scrambled pictures  |  {tuned}"
        if s["stands_out"] < self.STANDS_OUT or not s["formula"]:
            return (f"Analysis: no mode of the dish stands out: the formula does no better on this picture "
                    f"than on the same picture scrambled ({s['stands_out']:+.1f}, {self.STANDS_OUT:.0f} needed)"
                    f"  |  {tuned}")
        return (f"Analysis: surface = {self.formula()}"
                f"  |  beats its scrambled twin by {s['stands_out']:.1f} ({self.STANDS_OUT:.0f} needed)"
                f"  |  {tuned}")

class Background:
    """The analyzer on its own thread. The finder's loop hands over each
    frame (shrunk; a fraction of a millisecond) and carries on; the fitting,
    which can take a few tenths of a second when a new frequency's building
    blocks are made, never holds a camera frame up. If the analyzer falls
    behind it skips frames, and if it fails it says so once and stops: an
    analysis bug cannot take the finder down."""

    def __init__(self, analyzer):
        self.analyzer = analyzer
        self.error = None
        self._frames = collections.deque(maxlen=40)
        self._wake = threading.Event()
        threading.Thread(target=self._run, daemon=True, name="cymatic-analysis").start()

    def update(self, crop, drive_hz, amplitude, t, view=None, mixed=False):
        if self.error is None:
            g = np.asarray(crop, dtype=np.float32)
            if g.shape != (RES, RES):
                g = cv2.resize(g, (RES, RES), interpolation=cv2.INTER_AREA)
            self._frames.append((g, drive_hz, amplitude, t, view, mixed))
            self._wake.set()
        return self.analyzer.latest

    def _run(self):
        while True:
            self._wake.wait()
            self._wake.clear()
            while self._frames:
                frame = self._frames.popleft()
                try:
                    self.analyzer.update(*frame)
                except Exception:
                    self.error = traceback.format_exc()
                    print("  [ANALYSIS] stopped on an error (the finder is not affected):\n" + self.error)
                    return

    @property
    def latest(self):
        return self.analyzer.latest

    def set_dish_mm(self, dish_mm):
        return self.analyzer.set_dish_mm(dish_mm)

    def status(self):
        if self.error is not None:
            return "Analysis: stopped on an error (see the log)"
        return self.analyzer.status()

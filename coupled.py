"""The dish's modes as coupled amplitude equations, learned live from the
water: from which drive each shape forms, down to which drive it holds once
formed, how fast it moves, and which shapes push which others out.
Watch-only. Nothing is labelled and nothing is kept but numbers.

This is the liquid-network idea from the first chat, built from the dish's
own equations instead of anonymous weights. A liquid time-constant neuron
changes at a rate set by its input and by the other neurons. So does a mode
of a vibrated dish, and its "weights" are physical constants.

THE EQUATIONS
Each allowed mode i (modes.py: a Bessel mode J_m(k r) cos(m theta) whose
wavenumber lies near the Faraday wavenumber) has a size n_i = |A_i|^2. Near
threshold the fluid equations of a shaken surface reduce to

    dn_i/dt = 2 c_i n_i (a - a_i - sum_j G_ij n_j - H_i n_i^2)

    a      the drive amplitude
    a_i    the drive at which mode i grows out of flat water: its onset
    G_ij   how much mode j raises the drive mode i needs (> 0: j pushes i
           out). G_ii is the mode's own saturation. When G_ii < 0 the mode,
           once formed, helps itself: it forms at a_i but holds down to
           a_i - G_ii^2 / (4 H_i). That band is the dish's hysteresis.
    H_i    the next saturation term, which caps a self-helping mode
    c_i    how fast it moves (1/c_i is its time scale)

THE BRANCH: WHAT A SETTLED PATTERN SAYS
A pattern settled at drive a sits where the bracket is zero:

    a = a_i + G_ii n_i + H_i n_i^2 + sum_(j != i) G_ij n_j

So every hold in which the mode stood and settled is one point on its branch
a(n), and a straight-line fit through those points is the branch. Its lowest
point is the lowest drive at which the pattern can stand: the drive it holds
down to. If the branch only rises from n = 0 there is no hysteresis, and that
drive is also where it forms.

WHY THE ONSET IS NOT FITTED
When G_ii < 0 the part of the branch between its lowest point and n = 0 is
unstable. The water never sits there, so no picture shows it, and a fit's
value at n = 0 is a guess. (The first version of this file fitted it anyway
and reported a confident onset of 0.172 with no hysteresis on a synthetic
dish whose truth was 0.220 holding to 0.185.) So the onset comes from what
the water did: the highest drive at which flat water stayed flat for a whole
hold, and the lowest at which it formed. Near onset growth is slow (critical
slowing), so "stayed flat" means "stayed flat that long", and it says how
long.

HOW FAST
After a step, how fast ln n moves against how far the drive sits from the
branch gives c: the mode's own time scale. That is the dish saying how long
to wait for its answer.

SELF-CHECK
The branch is refitted with the drives shuffled among its points; it is not
reported unless the true drives explain the sizes far better than shuffled
ones. Error bars are bootstrapped over the points.

WHAT THE CAMERA GIVES
Reflected light is the same for a crest and a trough, so mode m shows in the
picture as angular order 2m (modes.py), and its coefficient there is a fixed
radial profile times |A|^2. n_i is the projection onto that profile, as the
square root of its excess power over the silent dish's frame-to-frame noise,
in units of that noise. Two modes together also light m_i + m_j and
|m_i - m_j|, the edge waves times a mode light order m, and a strong mode's
echo lights 4m: a mode whose order 2m is one of those on a look is not read on
that look.

Assumed, and possibly off: the picture is slope squared (full patterns turn
into caustics, synthesis.py's frontier); the mask is centred on the dish;
the water fills 0.9 of the crop; one mode per m (the n nearest the Faraday
wavenumber).
"""
import math

import cv2
import numpy as np
from scipy import special

import modes


class Coupled:
    RES = 192
    NR, NT = 64, 256
    INNER = 0.87            # of the crop's half width: out to 0.97 of the water's radius.
                            # modes.py stops at 0.74 to keep out the lamp's ring of
                            # reflections, but a high-m mode lives at the wall: at 32 Hz,
                            # (7,1) keeps 99% of its picture outside 0.82 of the radius.
                            # The lamp's ring is still, and the silent dish takes it out.
    LOOK_S = 0.5            # one look: this long of frames at one drive, averaged
    GAP_S = 1.5             # two looks farther apart than this are not a rate
    HOLDS = 150             # holds kept per frequency
    SETTLE_S = 3.0          # after a step, this long before a pattern counts as settled
    FLAT_S = 6.0            # a hold this long with no pattern counts as "stayed flat"
    BOOT = 40
    DRIFT = 0.15            # ln n may move this much across a settled stretch
    NEAR = 0.7              # the branch's lowest point counts if within this share of the lowest settled size
    LOW_SD = 0.015          # the branch's lowest drive is reported when this sure
    MAX_MODES = 10
    MAX_FREQS = 12
    PRESENT = 3.0           # a mode is present above this, in noise units
    SHUFFLES = 5
    STANDS_OUT = 0.5        # true drives must leave under half the shuffled error
    SILENT_N = 8
    KEEP_SILENT = 40        # silent-dish residuals kept to measure each mode's noise
    WATER = 0.9             # the water's radius, as a share of the crop's half width

    def __init__(self, dish_mm=40.0, depth_mm=5.0, seed=0):
        self.radius_mm = dish_mm / 2.0
        self.depth_mm = depth_mm
        self.rng = np.random.default_rng(seed)
        rr = (np.arange(self.NR) + 0.5) / self.NR * self.INNER * (self.RES / 2.0)
        tt = np.arange(self.NT) * 2.0 * math.pi / self.NT
        c = (self.RES - 1) / 2.0
        self._mx = (c + rr[:, None] * np.cos(tt)[None, :]).astype(np.float32)
        self._my = (c + rr[:, None] * np.sin(tt)[None, :]).astype(np.float32)
        self._rr = rr
        self._modes = {}
        self._reset(None)

    def _reset(self, view):
        self.view = view
        self.silent, self.silent_n = None, 0
        self.quiet = []           # the silent dish's own frame-to-frame residuals (FFT over angle)
        self._noise = {}          # per frequency: each tracked mode's noise power
        self.buf = None
        self.freqs = {}
        self.latest = None
        self._text = "Coupled modes: waiting for the silent dish"

    # ── the picture ──
    def _polar(self, crop):
        g = np.asarray(crop, dtype=np.float32)
        if g.shape != (self.RES, self.RES):
            g = cv2.resize(g, (self.RES, self.RES), interpolation=cv2.INTER_AREA)
        hp = g - cv2.GaussianBlur(g, (0, 0), self.RES / 8.0)
        return cv2.remap(hp, self._mx, self._my, cv2.INTER_LINEAR)

    def _coef(self, polar):
        return (np.fft.rfft(polar, axis=1) / self.NT).astype(np.complex64)

    def _profiles(self, ms):
        """Each mode's picture across the radius at order 2m. The slope
        squared of J_m(k r) cos(m theta) is, at order 2m,
            ((k J_m'(k r))^2 - (m J_m(k r) / r)^2) / 2 * cos(2 m theta),
        so the order-2m coefficient of the picture is that profile times
        |A|^2, with one phase at every radius. Projecting onto it reads the
        mode where it is strong (high m lives near the wall) and not the
        noise where it is not."""
        rr = self._rr
        Rw = self.WATER * self.RES / 2.0
        out = []
        for m, n in ms:
            k = special.jnp_zeros(m, n)[-1] / Rw
            x = k * rr
            prof = (k * special.jvp(m, x)) ** 2 - (m * special.jv(m, x) / rr) ** 2
            w = prof * rr
            out.append(w / (np.sqrt(np.sum(w * w)) + 1e-12))
        return np.array(out)                                   # (modes, NR)

    def modes_for(self, drive_hz):
        """The tracked modes at this drive: one per m >= 1, the n nearest
        the Faraday wavenumber, nearest first."""
        key = round(float(drive_hz), 1)
        if key not in self._modes:
            _kR, allowed = modes.dish_modes(drive_hz, self.radius_mm, self.depth_mm)
            seen, out = set(), []
            for m, n, _j in allowed:
                if m >= 1 and m not in seen and 2 * m < self.NT // 2:
                    seen.add(m)
                    out.append((m, n))
            out = out[:self.MAX_MODES]
            self._modes[key] = (out, self._profiles(out) if out else None)
        return self._modes[key]

    def _read_modes(self, coef, ms, prof):
        """Each mode's power: the order-2m coefficient projected onto its profile."""
        q = np.array([2 * m for m, _n in ms])
        return np.abs(np.einsum("ir,ri->i", prof, coef[:, q])) ** 2

    def _noise_for(self, freq):
        """Each mode's power on the silent dish, frame to frame: its noise."""
        key = round(float(freq), 1)
        if key not in self._noise:
            ms, prof = self.modes_for(freq)
            self._noise[key] = np.mean([self._read_modes(c, ms, prof) for c in self.quiet], axis=0)
        return self._noise[key]

    # ── per frame ──
    def update(self, crop, drive_hz, amplitude, t, view=None, mixed=False):
        if view != self.view:
            self._reset(view)
        pol = self._polar(crop)
        if amplitude <= 0 and not mixed:
            self.silent_n += 1
            if self.silent is None:
                self.silent = pol
            else:
                if self.silent_n > self.SILENT_N:
                    self.quiet.append(self._coef(pol - self.silent))
                    del self.quiet[:-self.KEEP_SILENT]
                    self._noise = {}
                self.silent = self.silent + (pol - self.silent) / min(self.silent_n, 40)
            self.buf = None
            return self.latest
        if len(self.quiet) < 8 or not drive_hz or mixed or amplitude <= 0:
            self.buf = None
            return self.latest
        freq, amp = float(drive_hz), float(amplitude)
        ms, prof = self.modes_for(freq)
        if not ms:
            return self.latest
        p = self._read_modes(self._coef(pol - self.silent), ms, prof)
        b = self.buf
        if b is None or abs(b["amp"] - amp) > 1e-9 or abs(b["freq"] - freq) > 0.05 or t - b["t1"] > 0.5:
            b = self.buf = dict(freq=freq, amp=amp, t0=t, t1=t, sum=np.zeros_like(p), k=0)
        b["sum"] += p
        b["k"] += 1
        b["t1"] = t
        if t - b["t0"] >= self.LOOK_S and b["k"] >= 3:
            self.buf = None
            self._look(freq, amp, 0.5 * (b["t0"] + t), b["sum"] / b["k"])
        return self.latest

    # ── one look ──
    def _state(self, freq):
        key = round(freq, 1)
        s = self.freqs.get(key)
        if s is None:
            if len(self.freqs) >= self.MAX_FREQS:
                del self.freqs[min(self.freqs, key=lambda k: self.freqs[k]["used"])]
            s = self.freqs[key] = dict(key=key, modes=self.modes_for(freq)[0], holds=[], hold=None,
                                       fits={}, stale=set(), used=0.0)
        return s

    def _confounded(self, ms, n):
        """For each mode: is its order 2m also lit by something else on this look?"""
        present = [i for i in range(len(ms)) if n[i] > self.PRESENT]
        out = np.zeros(len(ms), bool)
        for k, (mk, _nk) in enumerate(ms):
            q = 2 * mk
            for i in present:
                if i == k:
                    continue
                mi = ms[i][0]
                if mi == q:                                    # edge waves x mode i
                    out[k] = True
                if 2 * mi == mk and n[i] > n[k]:               # mode i's echo at 4 m_i
                    out[k] = True
                for j in present:
                    if j <= i or j == k:
                        continue
                    mj = ms[j][0]
                    if mi + mj == q or abs(mi - mj) == q:      # modes i and j together
                        out[k] = True
        return out

    def _look(self, freq, amp, t, power):
        s = self._state(freq)
        s["used"] = t
        ms = s["modes"]
        if not ms:
            return
        noise = self._noise_for(freq)
        n = np.sqrt(np.clip(power / np.maximum(noise, 1e-12) - 1.0, 0.0, None))
        bad = self._confounded(ms, n)
        on = (n > self.PRESENT) & ~bad
        # Holds: runs of looks at one drive. A hold remembers how the water
        # stood when it began (the last look before it, if there was one).
        h = s["hold"]
        if h is None or abs(h["a"] - amp) > 1e-9 or t - h["t1"] > self.GAP_S:
            before = None
            if h is not None:
                self._close(s, h)
                if t - h["t1"] <= self.GAP_S:
                    before = h["looks"][-1]
            h = s["hold"] = dict(a=amp, t0=t, t1=t, looks=[], before=before)
        h["looks"].append((t, n, on))
        h["t1"] = t
        self.latest = self._read(s, amp, n, on, bad)

    def _close(self, s, h):
        """A hold has ended: what each mode did in it."""
        looks = h["looks"]
        if not looks:
            return
        t = np.array([lk[0] for lk in looks])
        n = np.array([lk[1] for lk in looks])
        on = np.array([lk[2] for lk in looks])
        start = h["before"][2] if h["before"] is not None else on[0]
        end = on[-3:].mean(axis=0) >= 0.66
        rec = dict(a=h["a"], t0=h["t0"], dur=h["t1"] - h["t0"], start=start, end=end,
                   settled=np.full(n.shape[1], np.nan), others=None)
        # Settled, per mode: present without a break for SETTLE_S, then the
        # looks after that, and not still drifting (first third vs last).
        for i in range(n.shape[1]):
            if not on[-1, i]:
                continue
            k = len(on) - 1
            while k > 0 and on[k - 1, i]:
                k -= 1
            since = t[k] if (k > 0 or not start[i]) else h["t0"] - self.SETTLE_S
            sel = (t >= since + self.SETTLE_S) & on[:, i]
            if sel.sum() < 3:
                continue
            v = n[sel, i]
            third = max(1, len(v) // 3)
            if abs(math.log(np.median(v[-third:]) / np.median(v[:third]))) > self.DRIFT:
                continue
            rec["settled"][i] = float(np.median(v))
        # How long the water took: from the step to a mode's first look, or
        # to the start of the run of looks without it that the hold ended on.
        rec["took"] = np.full(n.shape[1], np.nan)
        for i in range(n.shape[1]):
            if not start[i] and end[i]:
                rec["took"][i] = t[np.argmax(on[:, i])] - h["t0"]
            elif start[i] and not end[i]:
                k = len(on) - 1
                while k > 0 and not on[k - 1, i]:
                    k -= 1
                rec["took"][i] = t[k] - h["t0"]
        if np.isfinite(rec["settled"]).any():
            rec["others"] = np.median(n[-max(3, len(n) // 2):], axis=0)
        s["holds"].append(rec)
        del s["holds"][:-self.HOLDS]
        s["stale"] = set(range(n.shape[1]))             # refit lazily, one mode per look

    # ── what the holds say, per mode ──
    def _analyse(self, s, i):
        holds = list(s["holds"])
        N = len(s["modes"])
        out = dict(points=0)
        # What the water did: formed, stayed flat, held, died.
        formed = [h["a"] for h in holds if not h["start"][i] and h["end"][i]]
        took = {}
        for h in holds:
            if np.isfinite(h["took"][i]):
                took.setdefault(("forms" if h["end"][i] else "dies", round(h["a"], 4)), []).append(h["took"][i])
        flat = [(h["a"], h["dur"]) for h in holds
                if not h["start"][i] and not h["end"][i] and h["dur"] >= self.FLAT_S]
        held = [h["a"] for h in holds if h["start"][i] and h["end"][i] and h["dur"] >= self.SETTLE_S]
        died = [h["a"] for h in holds if h["start"][i] and not h["end"][i]]
        if formed:
            hi = min(formed)
            below = [(a, d) for a, d in flat if a < hi]
            lo = max(below) if below else None
            out["forms"] = (lo, hi)            # ((drive, how long it stayed flat) or None, drive)
            v = took.get(("forms", round(hi, 4)))
            out["forms_took"] = float(np.median(v)) if v else None
        if held:
            hi = min(held)
            below = [a for a in died if a < hi]
            out["dies"] = (max(below) if below else None, hi)
            v = took.get(("dies", round(max(below), 4))) if below else None
            out["dies_took"] = float(np.median(v)) if v else None
        # The branch: one point per hold where the mode stood and settled.
        pts = [h for h in holds if np.isfinite(h["settled"][i])]
        out["points"] = len(pts)
        drives = {round(h["a"], 4) for h in pts}
        out["drives"] = len(drives)
        if len(pts) < 4 or len(drives) < 3:
            return out
        a = np.array([h["a"] for h in pts])
        nn = np.array([h["others"] for h in pts])            # (P, N)
        ni = np.array([h["settled"][i] for h in pts])
        nn[:, i] = ni
        # A coupling is fitted only where the other mode stood in enough of the
        # points to show it; points with a mode too rare to fit are left out,
        # since the push they carry would bend the branch.
        lit = nn > self.PRESENT
        others = [j for j in range(N) if j != i and lit[:, j].sum() >= max(4, 0.25 * len(pts))]
        rare = [j for j in range(N) if j != i and j not in others]
        keep = ~lit[:, rare].any(axis=1) if rare else np.ones(len(pts), bool)
        if keep.sum() < 4 or len({round(v, 4) for v in np.array([h["a"] for h in pts])[keep]}) < 3:
            return out
        pts = [h for h, k in zip(pts, keep) if k]
        nn, ni = nn[keep], ni[keep]
        a = a[keep]
        out["points"] = len(pts)
        scale = max(float(ni.max()), 1e-9)
        x = ni / scale
        X = np.column_stack([np.ones(len(pts)), x, x * x] + [nn[:, j] / scale for j in others])
        lam = np.array([1e-6, 1e-6, 1e-6] + [1e-2] * len(others))   # couplings: none unless shown

        def fit(y, rows):
            A = X[rows].T @ X[rows] + np.diag(lam)
            return np.linalg.solve(A, X[rows].T @ y[rows])

        def lowest(th):
            """The branch's lowest drive with the other modes away, and where."""
            b0, b1, b2 = th[0], th[1], th[2]
            if b2 > 0 and b1 < 0:
                xv = -b1 / (2 * b2)
                return b0 - b1 * b1 / (4 * b2), xv
            return b0, 0.0

        allrows = np.arange(len(pts))
        th = fit(a, allrows)
        e = a - X @ th
        rss = float(e @ e)
        shuf = []
        for _ in range(self.SHUFFLES):
            ys = self.rng.permutation(a)
            es = ys - X @ fit(ys, allrows)
            shuf.append(float(es @ es))
        ratio = rss / max(float(np.median(shuf)), 1e-12)
        did = np.unique(np.round(a, 4), return_inverse=True)[1]
        boots = []
        for _ in range(self.BOOT):
            rows = self.rng.integers(0, len(pts), len(pts))
            if np.count_nonzero(np.bincount(did[rows])) < 3:
                continue
            boots.append(lowest(fit(a, rows))[0])
        low, xv = lowest(th)
        sd = float(np.std(boots)) if len(boots) >= 10 else float("inf")
        out.update(low=low, low_sd=sd, at_n=xv * scale, ratio=ratio, sub=bool(xv > 0),
                   coeffs=th, others=others, scale=scale)
        # Reported only when settled points sit near the branch's lowest
        # drive: below them it is a guess (see WHY THE ONSET IS NOT FITTED).
        near = (not out["sub"]) or xv * scale >= self.NEAR * float(ni.min())
        out["pinned"] = bool(near)
        out["ready"] = bool(ratio < self.STANDS_OUT and sd <= self.LOW_SD and near)
        return out

    # ── what it says about now ──
    def _read(self, s, amp, n, on, bad):
        ms = s["modes"]
        out = []
        refreshed = False
        for i, (m, nn) in enumerate(ms):
            f = s["fits"].get(i)
            if f is None or (i in s["stale"] and not refreshed):
                f = s["fits"][i] = self._analyse(s, i)
                s["stale"].discard(i)
                refreshed = True
            d = dict(name=f"({m},{nn})", m=m, n=float(n[i]), present=bool(on[i]), mixed=bool(bad[i]))
            d.update(f)
            if f.get("ready") and f.get("others"):
                th, sc = f["coeffs"], f["scale"]
                push = [(th[3 + k] * n[j] / sc, j) for k, j in enumerate(f["others"]) if on[j]]
                top = max(push, default=(0.0, None))
                if top[1] is not None and top[0] > 0.005:
                    d["pushed_by"] = (f"({ms[top[1]][0]},{ms[top[1]][1]})", top[0])
            out.append(d)
        return dict(freq=s["key"], amp=amp, modes=out)

    # ── words ──
    def describe(self, d, amp):
        parts = []
        fm = d.get("forms")
        if fm is not None:
            lo, hi = fm
            parts.append((f"flat {lo[1]:.0f} s at {lo[0]:.3f}, " if lo else "")
                         + f"forms at {hi:.3f}"
                         + (f" in {d['forms_took']:.1f} s" if d.get("forms_took") is not None else ""))
        dz = d.get("dies")
        if dz is not None:
            lo, hi = dz
            parts.append(f"holds at {hi:.3f}" + (f", dies at {lo:.3f}" if lo else "")
                         + (f" in {d['dies_took']:.1f} s" if lo and d.get("dies_took") is not None else ""))
        if d.get("ready"):
            if d["sub"]:
                parts.append(f"branch bottoms out at {d['low']:.3f}±{d['low_sd']:.3f}")
            else:
                parts.append(f"branch: no hysteresis, stands from {d['low']:.3f}±{d['low_sd']:.3f}")
        if d.get("pushed_by"):
            parts.append(f"pushed by {d['pushed_by'][0]} (+{d['pushed_by'][1]:.3f})")
        if not parts:
            return f"{d['name']} seen" if d["present"] else None
        return f"{d['name']} " + ", ".join(parts) + f" [{'on' if d['present'] else 'off'}]"

    def status(self):
        s = self.latest
        if s is None:
            return self._text
        parts = [p for p in (self.describe(d, s["amp"]) for d in s["modes"]) if p]
        if not parts:
            return f"Coupled modes {s['freq']:.0f} Hz: no mode above the noise"
        return f"Coupled modes {s['freq']:.0f} Hz, drive {s['amp']:.3f}: " + "; ".join(parts)

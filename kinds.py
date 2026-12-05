"""Kinds: the dish's own categories of pattern, found by clustering while it
runs. Watch-only: nothing is labelled, no pictures are kept, nothing steers.

WHAT IS CLUSTERED
Each look is described by where its energy sits: in which ring of the dish
(BANDS bands from the centre out) and at which angular order (how many times
it repeats around). That is the picture with the silent dish taken away
(kept here), unwrapped around the mask's centre, Fourier-transformed around,
and only the size of each order kept. The mask's centre, not a tracked
one: the dish's modes are centred on the dish and the mask marks the dish,
so a few pixels' error in setting it smears every look the same way, which
does no harm to telling kinds apart. A tracked centre does: modes.py's
(slow by design) lagged seconds behind a switch or a burst of chaos, and a
centre searched afresh each look (least lopsided) jumped by several pixels
between looks of one pattern on Jeff's pictures; either moved a pattern's
reading as far as a different pattern, and split it into several kinds. Dropping the phase makes the reading the same however the
pattern is turned, and the shares are normalised so the reading is about
the shape, not how strong it is: a kind is a kind of pattern, and how well
formed it is is read separately (the Faraday definition, logged per kind).
Order 1 is left out: it is the picture being off-centre, not the pattern.
The shares are square-rooted, so distances between looks are Hellinger
distances (0 = the same, 1.41 = nothing in common).

A look is the frames of EVERY_S at one unchanged drive, averaged: single
frames flicker with the strobe beat.

HOW FAR IS "ANOTHER KIND"
The water sets it. Two looks in a row at the same drive differ only by the
water's own restlessness and the camera's noise. The spread of those
differences (SPREAD_Q of the last few hundred) is the distance below which
two looks cannot be told apart. A look farther than that from every kind
starts a new kind; a look within it joins the nearest and nudges its
average. Two kinds whose averages drift within it become one, under the
older number. Nothing else is chosen: no number of kinds, no bins.

WHAT IT KEEPS
Per kind: its average reading, how many looks, the frequencies and drive
amplitudes it appeared at, the Faraday definition range it was seen with,
and which kind followed it (the start of reading a kind by what it leads
to, not only by how it looks). Running averages and counts only, in bounded
memory, forgotten when the mask moves. All of it is plain numbers, lists and
dicts, so a new version of this file loaded into the running finder
(live.py) can carry on from it.

THE PHYSICS CHECK
At the frequency a kind was seen at most, modes.py lists the dish's allowed
modes. A kind whose strongest order is the signature of one of them (order
2m for mode m, or m1 + m2 / |m1 - m2| for two together) is explained by
the physics. The share of kinds explained is the check: clustering and
physics agreeing with nobody labelling either.
"""
import collections

import cv2
import numpy as np

import faraday
import modes


def explain(q, allowed, by_q=None, pairs=True):
    """Which allowed mode, or pair, angular order q is the signature of.

    Only a single mode is evidence. From about 60 Hz up the dish allows so
    many modes that some pair (m1 + m2 or |m1 - m2|) gives nearly every
    order (96% of orders 2-24 at 60 Hz, all of them at 75), so a pair
    "explains" anything; one mode alone gives an order 13-35% of the time."""
    if q == 0:
        return None
    for m, n, _j in allowed:
        if m >= 1 and 2 * m == q:
            return f"({m},{n})"
    for m, n, _j in allowed:
        if m >= 1 and 4 * m == q and by_q is not None and by_q[2 * m] > by_q[q]:
            return f"({m},{n}) again"
    if not pairs:
        return None
    for i, (m1, n1, _a) in enumerate(allowed):
        for m2, n2, _b in allowed[i + 1:]:
            if m1 + m2 == q or abs(m1 - m2) == q:
                return f"({m1},{n1})+({m2},{n2})"
    return None


class Kinds:
    BANDS = 8            # rings of the dish, centre to edge (ModeAnalyzer.NR must divide)
    ORDERS = 24          # angular orders kept; 0 is rings
    EVERY_S = 0.5        # one look
    SPREAD_Q = 0.9       # the water's spread: this quantile of same-drive look differences
    MIN_PAIRS = 20       # same-drive look pairs before any kind is formed
    PAIRS = 400          # same-drive look differences remembered (numbers only)
    STEADY_N = 50        # a kind's average follows about its last STEADY_N looks
    MAX_KINDS = 48       # beyond this the longest-unseen kind is forgotten
    MAX_ONCE = 16        # looks that matched nothing yet; beyond this the oldest goes

    RES = 192            # the crop, as modes.py and faraday.py read it
    NR, NT = 64, 256     # the unwrapped look: radii x angles
    INNER = 0.74         # of the mask radius: inside the lamp's ring of reflections

    def __init__(self, modes_view):
        self.modes = modes_view          # for the dish's size and depth
        self.view = None
        self._reset()

    def _reset(self):
        self.kinds = {}                  # id -> record
        self.next_id = 1
        self.pairs = collections.deque(maxlen=self.PAIRS)
        self.spread = None
        self.latest = None
        self.silent = None               # the silent dish, as the camera sees it (running mean)
        self.silent_n = 0
        self.floor = None                # the silent dish's own energy by (ring, order)
        self.floor_n = 0
        self.faint = 0                   # looks below the floor: nothing to read yet
        self._acc, self._acc_n, self._acc_t0, self._acc_key = None, 0, None, None
        self._prev_look = None           # (reading, drive key, t)
        self._prev_kind = None           # (id, t)
        self._looks = 0
        self._status_cache = None
        self._spec_acc = None            # this look's spatial spectrum, summed over its frames
        self._spec_floor = None          # the silent dish's own spectrum (camera noise)
        self._spec_floor_n = 0
        self.stats = {}                  # Hz -> amplitude bin -> running statistics per reading
        self._hz_looks = {}              # Hz -> looks since the last [PHYSICS] line
        self.survey_latest = {}          # Hz -> the last survey of the formed window
        self.reading_now = None          # the latest look's finer readings

    # ── one frame ──
    def update(self, crop, drive_hz, amplitude, t, view=None, mixed=False, definition=None):
        if view != self.view:
            self.view = view
            self._reset()
        g = np.asarray(crop, dtype=np.float32)
        if g.shape != (self.RES, self.RES):
            g = cv2.resize(g, (self.RES, self.RES), interpolation=cv2.INTER_AREA)
        if amplitude <= 0 and not mixed:
            # The silent dish: kept here, as a picture, so a look can be
            # unwrapped about any centre with the lamp still taken away.
            # Its frames' own scatter is the floor: what the camera and the
            # still water put in every (ring, order) with no pattern at all.
            self.silent_n += 1
            self.silent = g.copy() if self.silent is None else \
                self.silent + (g - self.silent) / min(self.silent_n, 40)
            if self.silent_n >= 2:
                pol, rr = self.unwrap(self.highpass(g - self.silent), (0.0, 0.0))
                e = self.energy(pol, rr)
                self.floor_n += 1
                self.floor = e if self.floor is None else \
                    self.floor + (e - self.floor) / min(self.floor_n, 40)
                sp = self.spectrum(self.highpass(g - self.silent))
                self._spec_floor_n += 1
                self._spec_floor = sp if self._spec_floor is None else \
                    self._spec_floor + (sp - self._spec_floor) / min(self._spec_floor_n, 40)
            self._acc = None
            self._prev_look = None
            return self.latest
        if not drive_hz or self.silent is None or self.silent_n < 8:
            self._acc = None
            return self.latest
        key = (round(float(drive_hz), 2), round(float(amplitude), 4), bool(mixed))
        if self._acc is None or key != self._acc_key:
            self._acc = np.zeros((self.BANDS, self.ORDERS + 1))
            self._spec_acc = None
            self._acc_n, self._acc_t0, self._acc_key = 0, t, key
        hp = self.highpass(g - self.silent)
        self._acc += self.energy(*self.unwrap(hp, (0.0, 0.0)))
        sp = self.spectrum(hp)
        self._spec_acc = sp if self._spec_acc is None else self._spec_acc + sp
        self._acc_n += 1
        if t - self._acc_t0 >= self.EVERY_S and self._acc_n >= 2:
            energy = self._acc / self._acc_n
            spec = self._spec_acc / self._acc_n
            reading = self.reading(energy)
            self._acc = self._spec_acc = None
            finer = self.finer(spec, energy, drive_hz) if not mixed else None
            self.reading_now = finer
            if finer is not None and definition is not None:
                self._tally(drive_hz, amplitude, definition, finer)
            if reading is not None:
                self._look(reading, key, t, drive_hz, amplitude, mixed, definition)
        return self.latest

    # ── finer readings, for inside the formed window ──
    # Faraday's definition counts the Faraday bands against the edge waves'
    # band and nothing else, so energy a pattern pushes into harmonics and
    # broadband when it is overdriven lowers nothing: an oversaturated but
    # still pattern reads as full as the cleanest one (Jeff, 2026-11-15, 45 Hz
    # held at 0.153: definition 0.82, still 1.00, crisp 1.00, and to the eye
    # oversaturated). These readings look at the whole spectrum:
    #   ring       the Faraday ring's share of all the wave energy (1.5-30 mm)
    #   harmonics  energy at twice the ring's wavenumber, over the ring's
    #   width      the ring's spread in log-wavenumber
    #   symmetry   the strongest angular order's share of orders 2-24
    # None is chosen as the answer here. The water picks: inside the formed
    # window, a reading is real where it changes from drive to drive more than
    # it scatters at one drive (one-way analysis of variance over 1%-wide
    # drive bins), and definition is saturated where it does not.
    SPEC_BAND = 1.12        # a band: its spacing /1.12 .. x1.12, as faraday.py
    SPEC_SEARCH = 1.25      # the ring is looked for within this of where physics puts it
    BIN = 1.01              # drive bins 1% wide
    MIN_LOOKS = 3           # looks in a bin before it counts
    FORMED_DEF = 0.6        # the learner's own "plainly formed" mark
    SURVEY_EVERY = 20       # looks at one frequency between surveys
    READINGS = ("ring", "harmonics", "width", "symmetry")

    def spectrum(self, hp):
        """Wave energy by spatial frequency (the 2-D power spectrum of the
        dish's interior, summed over direction), as faraday.py takes it."""
        if getattr(self, "_sbin", None) is None:
            n = self.RES
            yy, xx = np.mgrid[:n, :n].astype(np.float32)
            r = np.hypot(xx - (n - 1) / 2.0, yy - (n - 1) / 2.0) / (n / 2.0)
            self._win = np.clip((self.INNER - r) / 0.08, 0.0, 1.0).astype(np.float32)
            fr = np.hypot(np.fft.fftfreq(n)[None, :], np.fft.fftfreq(n)[:, None])
            self._sbin = np.minimum((fr * n).astype(int), n // 2).ravel()
            self._cyc = np.arange(n // 2 + 1) / float(n)
        power = np.abs(np.fft.fft2(hp * self._win)) ** 2
        return np.bincount(self._sbin, weights=power.ravel(), minlength=self.RES // 2 + 1)

    def finer(self, spec, energy, drive_hz):
        if not drive_hz:
            return None
        # Over the silent dish's own spectrum once it has been seen; before
        # that (a version loaded into a finder already driving) the raw
        # spectrum: at a formed pattern the camera's noise is far below it.
        x = spec if self._spec_floor is None else np.clip(spec - self._spec_floor, 0.0, None)
        cyc = self._cyc
        mm_px = 2.0 * getattr(self.modes, "radius_mm", 20.0) / (self.RES * 0.9)
        f0 = mm_px / (faraday.faraday_mm(drive_hz, getattr(self.modes, "depth_mm", 5.0)) / 2.0)
        look = (cyc > f0 / self.SPEC_SEARCH) & (cyc < f0 * self.SPEC_SEARCH)
        if not look.any() or x[look].max() <= 0:
            return None
        fp = float(cyc[look][int(np.argmax(x[look]))])            # the ring, where the water put it
        band = lambda c: float(x[(cyc > c / self.SPEC_BAND) & (cyc < c * self.SPEC_BAND)].sum())
        ring, harm = band(fp), band(2.0 * fp)
        total = float(x[(cyc > mm_px / 30.0) & (cyc < mm_px / 1.5)].sum())
        near = (cyc > fp / 1.4) & (cyc < fp * 1.4)
        w = x[near]
        if total <= 0 or ring <= 0 or w.sum() <= 0:
            return None
        lc = np.log(cyc[near])
        mu = float((w * lc).sum() / w.sum())
        width = float(np.sqrt((w * (lc - mu) ** 2).sum() / w.sum()))
        e = np.array(energy, dtype=float)
        if self.floor is not None:
            e = np.clip(e - self.floor, 0.0, None)
        by_q = e.sum(axis=0)[2:]
        symmetry = float(by_q.max() / by_q.sum()) if by_q.sum() > 0 else 0.0
        return dict(ring=ring / total, harmonics=harm / ring, width=width, symmetry=symmetry)

    def _tally(self, drive_hz, amplitude, definition, finer):
        if amplitude <= 0:
            return
        hz = int(round(float(drive_hz)))
        b = int(round(np.log(float(amplitude)) / np.log(self.BIN)))
        bins = self.stats.setdefault(hz, {})
        if b not in bins and len(bins) >= 400:
            return
        st = bins.setdefault(b, {"n": 0, "amp": float(amplitude)})
        st["n"] += 1
        for name, v in [("definition", float(definition))] + [(k, finer[k]) for k in self.READINGS]:
            m, m2 = st.get(name, (0.0, 0.0))
            d = v - m
            m += d / st["n"]
            st[name] = (m, m2 + d * (v - m))
        self._hz_looks[hz] = self._hz_looks.get(hz, 0) + 1
        if self._hz_looks[hz] >= self.SURVEY_EVERY:
            self._hz_looks[hz] = 0
            sv = self.survey(hz)
            if sv is not None:
                self.survey_latest[hz] = sv
                print("  [PHYSICS] " + self.survey_text(hz, sv))

    @staticmethod
    def _anova(cells, name):
        """F: how much a reading changes from drive to drive, over how much it
        scatters at one drive."""
        k = len(cells)
        n_all = sum(c["n"] for c in cells)
        grand = sum(c["n"] * c[name][0] for c in cells) / n_all
        msb = sum(c["n"] * (c[name][0] - grand) ** 2 for c in cells) / max(k - 1, 1)
        msw = sum(c[name][1] for c in cells) / max(n_all - k, 1)
        return msb / msw if msw > 0 else float("inf")

    def survey(self, hz):
        """The formed window at this frequency: is definition still telling
        drives apart, and which finer reading does?"""
        cells = sorted((c for c in self.stats.get(hz, {}).values()
                        if c["n"] >= self.MIN_LOOKS and c["definition"][0] >= self.FORMED_DEF),
                       key=lambda c: c["amp"])
        if len(cells) < 3:
            return None
        out = dict(lo=cells[0]["amp"], hi=cells[-1]["amp"], drives=len(cells),
                   looks=sum(c["n"] for c in cells), F={}, peak={}, span={})
        for name in ("definition",) + self.READINGS:
            out["F"][name] = self._anova(cells, name)
            means = [c[name][0] for c in cells]
            i_max, i_min = int(np.argmax(means)), int(np.argmin(means))
            out["peak"][name] = (cells[i_max]["amp"], means[i_max], cells[i_min]["amp"], means[i_min])
            out["span"][name] = (min(means), max(means))
        best = max(self.READINGS, key=lambda r: out["F"][r])
        out["best"] = best if out["F"][best] > max(4.0, out["F"]["definition"]) else None
        return out

    def survey_text(self, hz, sv):
        F = sv["F"]
        d_lo, d_hi = sv["span"]["definition"]
        s = (f"{hz} Hz formed window {sv['lo']:.4f}-{sv['hi']:.4f} ({sv['drives']} drives, {sv['looks']} looks): "
             f"definition {d_lo:.2f}-{d_hi:.2f} (F {F['definition']:.1f})")
        for r in self.READINGS:
            a_max, v_max, a_min, v_min = sv["peak"][r]
            s += f" | {r} max {v_max:.3f}@{a_max:.4f} min {v_min:.3f}@{a_min:.4f} (F {F[r]:.1f})"
        if sv["best"] is None:
            s += " | no finer reading beats definition here yet"
        else:
            a_max, v_max, a_min, v_min = sv["peak"][sv["best"]]
            s += (f" | the water picks {sv['best']} (F {F[sv['best']]:.1f} vs definition {F['definition']:.1f})")
        return s

    # ── the picture, unwrapped ──
    def highpass(self, g):
        return g - cv2.GaussianBlur(g, (0, 0), self.RES / 8.0)

    def unwrap(self, hp, offset):
        """(polar picture NR x NT, radii): unwrapped about the mask's centre
        moved by offset (px)."""
        rr = (np.arange(self.NR) + 0.5) / self.NR * self.INNER * (self.RES / 2.0)
        tt = np.arange(self.NT) * 2.0 * np.pi / self.NT
        c = (self.RES - 1) / 2.0
        mx = (c + offset[0] + rr[:, None] * np.cos(tt)[None, :]).astype(np.float32)
        my = (c + offset[1] + rr[:, None] * np.sin(tt)[None, :]).astype(np.float32)
        return cv2.remap(hp, mx, my, cv2.INTER_LINEAR), rr

    def energy(self, polar, rr):
        """Energy by (ring of the dish, angular order)."""
        c = np.fft.rfft(polar, axis=1)[:, :self.ORDERS + 1] / polar.shape[1]
        p = np.abs(c) ** 2 * rr[:, None]
        p[:, 1:] *= 2.0
        return p.reshape(self.BANDS, -1, self.ORDERS + 1).sum(axis=1)

    def reading(self, energy):
        """The look's shape: its energy over the silent dish's, as shares,
        square-rooted. None when the pattern carries less energy than the
        silent dish's own noise: a faint look is mostly noise, and its
        shares would be the noise's shape, not the pattern's (a pattern
        growing from faint to full would read as several kinds)."""
        e = np.array(energy, dtype=float)
        e[:, 1] = 0.0
        if self.floor is not None:
            noise = np.array(self.floor, dtype=float)
            noise[:, 1] = 0.0
            e = e - noise
            if e.clip(min=0).sum() < noise.sum():
                self.faint += 1
                return None
            e = e.clip(min=0)
        total = e.sum()
        if not np.isfinite(total) or total <= 0:
            return None
        return np.sqrt(e / total).ravel()

    # ── one look ──
    def _look(self, x, key, t, drive_hz, amplitude, mixed, definition):
        prev = self._prev_look
        if prev is not None and prev[1] == key and t - prev[2] <= 3 * self.EVERY_S:
            self.pairs.append(float(np.linalg.norm(x - prev[0])))
        self._prev_look = (x, key, t)
        if len(self.pairs) < self.MIN_PAIRS:
            self.latest = None
            return
        self.spread = float(np.quantile(self.pairs, self.SPREAD_Q))
        nearest, d = self._nearest(x)
        new = nearest is None or d > self.spread
        if new:
            k = self.next_id
            self.next_id += 1
            self.kinds[k] = dict(id=k, proto=x.copy(), n=0, first_t=t, last_t=t,
                                 hz={}, amp=[float(amplitude)] * 2, definition=None,
                                 next={})
            d = 0.0
        else:
            k = nearest
        rec = self.kinds[k]
        rec["n"] += 1
        if not new:
            rec["proto"] += (x - rec["proto"]) / min(rec["n"], self.STEADY_N)
            # How far this kind's own looks stray from its average: near
            # nothing for a still pattern, large for churning water.
            r = rec.get("restless")
            rec["restless"] = float(d) if r is None else \
                r + (float(d) - r) / min(rec["n"] - 1, self.STEADY_N)
        rec["last_t"] = t
        if not mixed:
            f = int(round(float(drive_hz)))
            rec["hz"][f] = rec["hz"].get(f, 0) + 1
        rec["amp"] = [min(rec["amp"][0], float(amplitude)), max(rec["amp"][1], float(amplitude))]
        if definition is not None:
            dv = float(definition)
            rec["definition"] = [dv, dv] if rec["definition"] is None else \
                [min(rec["definition"][0], dv), max(rec["definition"][1], dv)]
        pk = self._prev_kind
        if pk is not None and pk[0] != k and pk[0] in self.kinds and t - pk[1] <= 3 * self.EVERY_S:
            nx = self.kinds[pk[0]]["next"]
            nx[k] = nx.get(k, 0) + 1
        k = self._merge(k)
        self._prev_kind = (k, t)
        self._forget(k)
        self.latest = dict(kind=k, new=new, distance=float(d), spread=self.spread,
                           count=len(self.kinds))
        self._looks += 1

    def _nearest(self, x, skip=None):
        best, bd = None, None
        for k, rec in self.kinds.items():
            if k == skip:
                continue
            d = float(np.linalg.norm(x - rec["proto"]))
            if bd is None or d < bd:
                best, bd = k, d
        return best, bd

    def _merge(self, k):
        """Kinds whose averages came within the water's spread are one kind,
        under the older number."""
        while True:
            other, d = self._nearest(self.kinds[k]["proto"], skip=k)
            if other is None or d > self.spread:
                return k
            keep, gone = min(k, other), max(k, other)
            a, b = self.kinds[keep], self.kinds.pop(gone)
            na, nb = min(a["n"], self.STEADY_N), min(b["n"], self.STEADY_N)
            a["proto"] = (na * a["proto"] + nb * b["proto"]) / max(na + nb, 1)
            ra, rb = a.get("restless"), b.get("restless")
            if ra is None or rb is None:
                a["restless"] = ra if rb is None else rb
            else:
                a["restless"] = (na * ra + nb * rb) / max(na + nb, 1)
            a["n"] += b["n"]
            a["first_t"], a["last_t"] = min(a["first_t"], b["first_t"]), max(a["last_t"], b["last_t"])
            for f, c in b["hz"].items():
                a["hz"][f] = a["hz"].get(f, 0) + c
            a["amp"] = [min(a["amp"][0], b["amp"][0]), max(a["amp"][1], b["amp"][1])]
            if b["definition"] is not None:
                a["definition"] = b["definition"] if a["definition"] is None else \
                    [min(a["definition"][0], b["definition"][0]),
                     max(a["definition"][1], b["definition"][1])]
            for j, c in b["next"].items():
                if j != keep:
                    a["next"][j] = a["next"].get(j, 0) + c
            a["next"].pop(gone, None)
            for rec in self.kinds.values():
                if gone in rec["next"]:
                    c = rec["next"].pop(gone)
                    if rec["id"] != keep:
                        rec["next"][keep] = rec["next"].get(keep, 0) + c
            k = keep

    def _forget(self, current):
        """A kind is something the water does at least twice. A look that
        matched nothing is only a candidate until another lands on it; the
        candidates are kept apart and the oldest goes first, so rare bursts
        of churning water (each look unlike the last) can't push a real
        kind out of the census."""
        def drop(gone):
            del self.kinds[gone]
            for rec in self.kinds.values():
                rec["next"].pop(gone, None)
        once = sorted((r for r in self.kinds.values() if r["n"] < 2 and r["id"] != current),
                      key=lambda r: r["last_t"])
        while len(once) > self.MAX_ONCE:
            drop(once.pop(0)["id"])
        real =[r for r in self.kinds.values() if r["n"] >= 2 and r["id"] != current]
        while len(real) > self.MAX_KINDS:
            gone = min(real, key=lambda r: r["last_t"])
            real.remove(gone)
            drop(gone["id"])

    def established(self):
        return [r for r in self.kinds.values() if r["n"] >= 2]

    # ── reading a kind ──
    def shape(self, rec):
        """(strongest order from 2 up, its share of the energy, where in the
        dish it sits, by-order shares). Order 0, rings, is read on its own
        (by_q[0]): the edge waves and the lamp put energy there in every
        picture, as modes.py found."""
        s = rec["proto"].reshape(self.BANDS, self.ORDERS + 1) ** 2
        by_q = s.sum(axis=0)
        q = int(np.argmax(by_q[2:])) + 2
        band = int(np.argmax(s[:, q]))
        where = ("centre", "middle", "edge")[min(2, band * 3 // self.BANDS)]
        return q, float(by_q[q]), where, by_q

    def physics(self, rec, pairs=False):
        """The allowed mode this kind is the signature of, at the frequency
        it was seen at most; None when no single mode explains it (or, with
        pairs, no pair either) or it was only seen under a chord."""
        if not rec["hz"]:
            return None
        f = max(rec["hz"], key=rec["hz"].get)
        q, _sh, _where, by_q = self.shape(rec)
        return explain(q, self.allowed(f), by_q, pairs=pairs)

    # The dish's allowed modes at a frequency, worked out once per frequency.
    # (Uncached, each was a fresh Bessel-zero search, ~2 ms, several per kind
    # per frame: with 20 kinds the status line alone took 60 ms a frame,
    # starved the drive's audio callback and stalled the finder, 2026-11-15.)
    _modes_cache = None
    _chance_cache = None

    def allowed(self, hz):
        if self._modes_cache is None:
            self._modes_cache = {}
        # Keyed by the dish's size too: it changes when the size readout
        # measures the dish (a 73 mm dish was read as 40 until 11-30).
        radius = float(getattr(self.modes, "radius_mm", 20.0))
        key = (int(round(float(hz))), round(radius, 2))
        if key not in self._modes_cache:
            self._modes_cache[key] = modes.dish_modes(
                key[0], radius, getattr(self.modes, "depth_mm", 5.0))[1]
        return self._modes_cache[key]

    def describe(self, rec):
        q, sh, where, by_q = self.shape(rec)
        why = self.physics(rec) or (self.physics(rec, pairs=True) and
                                    f"pair {self.physics(rec, pairs=True)}?")
        s = (f"#{rec['id']} {q}-fold {100 * sh:.0f}% ({where}) = {why or 'no mode'}, "
             f"rings {100 * by_q[0]:.0f}%; {rec['n']} looks")
        if rec.get("restless") is not None:
            s += f", restless {rec['restless']:.2f}"
        if rec["hz"]:
            lo, hi = min(rec["hz"]), max(rec["hz"])
            s += f" at {lo} Hz" if lo == hi else f" at {lo}-{hi} Hz"
        s += f", amp {rec['amp'][0]:.3f}" + ("" if rec["amp"][1] == rec["amp"][0] else f"-{rec['amp'][1]:.3f}")
        if rec["definition"] is not None:
            s += f", definition {rec['definition'][0]:.2f}-{rec['definition'][1]:.2f}"
        if rec["next"]:
            j = max(rec["next"], key=rec["next"].get)
            s += f", then #{j} ({rec['next'][j]}x)"
        return s

    def chance(self, hz, pairs=False):
        """The share of orders 2..ORDERS that a single allowed mode (or, with
        pairs, a mode or a pair) would explain at this frequency: how often
        a kind would match by luck."""
        if self._chance_cache is None:
            self._chance_cache = {}
        key = (int(round(float(hz))), bool(pairs))
        if key not in self._chance_cache:
            allowed = self.allowed(hz)
            qs = range(2, self.ORDERS + 1)
            self._chance_cache[key] = sum(explain(q, allowed, pairs=pairs) is not None
                                          for q in qs) / len(qs)
        return self._chance_cache[key]

    def matched(self):
        """(kinds a dish mode explains, kinds seen at a frequency, how many
        would match by chance)."""
        seen = [r for r in self.established() if r["hz"]]
        luck = sum(self.chance(max(r["hz"], key=r["hz"].get)) for r in seen)
        return sum(self.physics(r) is not None for r in seen), len(seen), luck

    # The status line is asked for every frame; it only changes when a look
    # closes, so it is rebuilt then and handed back as it is in between.
    _looks = 0
    _status_cache = None

    def status(self):
        key = (self._looks, len(self.pairs), self.silent is None, self.silent_n >= 8)
        if self._status_cache is None or self._status_cache[0] != key:
            self._status_cache = (key, self._status())
        return self._status_cache[1]

    def _status(self):
        if self.silent is None or self.silent_n < 8:
            return "Kinds: waiting for the silent dish"
        if self.spread is None or self.latest is None or self.latest["kind"] not in self.kinds:
            return (f"Kinds: measuring how much the water varies at one drive "
                    f"({len(self.pairs)}/{self.MIN_PAIRS} look pairs)")
        rec = self.kinds[self.latest["kind"]]
        ok, n, luck = self.matched()
        real = len(self.established())
        once = len(self.kinds) - real
        return (f"Kinds: {real} found" + (f" (+{once} seen once)" if once else "")
                + f", the water's spread {self.spread:.2f}"
                f"  |  now {self.describe(rec)}"
                + (" (new)" if self.latest["new"] else "")
                + f"  |  {ok} of {n} match a dish mode (luck alone: {luck:.1f})")

    def table(self):
        rows = sorted(self.established(), key=lambda r: -r["n"])
        once = len(self.kinds) - len(rows)
        return "\n".join(["    " + self.describe(r) for r in rows]
                         + ([f"    (+{once} looks that matched nothing, seen once)"] if once else []))

"""
bit_tuner — find the two frequencies that make the dish a one-bit memory
=======================================================================

To compute with cymatics you need two states the camera can tell apart. Not two
frequencies that both resonate — two frequencies whose PATTERNS are reliably
distinguishable, which is a different and much harder claim.

locks.csv cannot answer this, and it is worth being precise about why, because
the failure is instructive:

  * H1 (the hole count) correlates +0.93 with frequency across the 20–71 Hz
    sweep. Ranking candidate pairs by "H1 gap" therefore just ranks them by
    frequency gap. It looks like a pattern-identity metric and is mostly a
    wavelength readout.

  * 42 Hz was locked three times and recorded H1 = 178, 126, 127. That spread
    is larger than the H1 gap between most candidate pairs in the sweep. The
    WITHIN-class variance swamps the BETWEEN-class separation, so a single-shot
    gap is not evidence of anything.

  * Each lock stores one instantaneous H1 at the moment of lock. One sample per
    class gives no variance estimate at all, so no separability can be computed
    from the file even in principle.

So this module makes the measurement that is missing. It drives the finder to
visit each candidate frequency SEVERAL TIMES, sampling a signature vector every
TDA frame, and then reports a real separability:

    d' = |mean_a - mean_b| / sqrt((var_a + var_b) / 2)

and the bit error rate that implies, BER = Q(d'/2). That is the number that
says whether this rig can hold a bit: d' = 1 is a coin flip dressed up as a
computer (31% error), d' = 4.6 is one error in ten thousand.

Revisiting matters more than dwelling. Sampling one long dwell measures frame
noise; sampling three separate visits also measures the drift between them —
water level, lighting, temperature, the thing that made 42 Hz read 178 once and
126 six minutes later. A readout that survives only within a single dwell is not
a memory, and the variance decomposition here reports both so you can see which
regime you are in.
"""

import json
import math
import time

import numpy as np


# The signature: everything per-frame the finder already computes that could
# plausibly distinguish two standing waves. Which one is the best readout is an
# empirical question — that is the point of measuring all of them and ranking.
CHANNELS = ("n0", "n1", "total_persistence", "regularity",
            "mean_lifespan", "n_triangles")

# Which channels are read straight off the pattern, and which are arithmetic on
# other channels. The distinction is load-bearing for any claim that the WATER
# computed something: mean_lifespan is total_persistence / (n0 + n1), and a
# ratio is a nonlinear function of its inputs whatever the medium did. Test a
# perfectly additive system on it and it reports rich interaction structure --
# contributed entirely by the division, in software, after the fact. So a
# nonlinearity verdict may only rest on DIRECT channels.
DIRECT_CHANNELS = ("n0", "n1", "total_persistence", "regularity", "n_triangles")
DERIVED_CHANNELS = ("mean_lifespan",)


# A channel whose samples never move is a broken sensor, not a perfect bit.
DEGENERATE_SD_FRACTION = 1e-4     # sd below this fraction of the mean is stuck
D_PRIME_CAP = 12.0                # beyond ~12 the BER is below 1e-9 anyway
MIN_SAMPLES = 8                   # per class, before any d' is worth quoting


def _q(x):
    """Gaussian tail Q(x) — the error rate of a threshold detector."""
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def extract_signature(stats):
    """Pull the signature vector out of one TDA frame's stats dict."""
    dl = stats.get("delaunay", {}) or {}
    n0, n1 = stats.get("n0", 0), stats.get("n1", 0)
    tp = stats.get("total_persistence", 0.0)
    nf = n0 + n1
    return {
        "n0": float(n0),
        "n1": float(n1),
        "total_persistence": float(tp),
        "regularity": float(dl.get("regularity", 0.0)),
        "mean_lifespan": float(tp / nf) if nf else 0.0,
        "n_triangles": float(dl.get("n_triangles", 0)),
    }


def extract_rich_signature(stats, n_birth=4, n_life=4):
    """The persistence diagram as a vector, not as five summary scalars.

    This exists because of a hard ceiling: memory capacity cannot exceed the
    number of linearly independent readout features. Verified against a k-tap
    delay line, whose exact capacity is k -- the metric returns k, and never
    more than the feature count. So a 5-scalar signature caps the dish at 5
    steps of usable memory HOWEVER rich the water's dynamics actually are. The
    bottleneck is the measurement, not the medium.

    So bin the diagram instead of summarising it: each homology class is placed
    in a (birth, lifetime) grid and the counts are the features. 4x4 per
    dimension over H0 and H1 is 32 numbers instead of 5, which raises the
    ceiling by the same factor. Birth is normalised per frame, because the
    absolute filtration range drifts with lighting and would otherwise smear
    every bin.

    This is the standard TDA vectorisation (a coarse persistence image). It is
    a FIXED transform -- no parameter is fitted to any task -- so features
    derived this way remain an observation of the pattern rather than a model
    of it.
    """
    out = {}
    for dim, key in ((0, "h0"), (1, "h1")):
        arr = stats.get(key)
        grid = np.zeros((n_birth, n_life), dtype=float)
        if arr is not None and len(arr):
            b = np.asarray(arr[:, 1], dtype=float)
            d = np.asarray(arr[:, 2], dtype=float)
            finite = np.isfinite(b) & np.isfinite(d)
            b, d = b[finite], d[finite]
            if len(b):
                life = d - b
                span = (b.max() - b.min()) or 1.0
                lspan = life.max() or 1.0
                bi = np.clip(((b - b.min()) / span * n_birth).astype(int),
                             0, n_birth - 1)
                li = np.clip((life / lspan * n_life).astype(int),
                             0, n_life - 1)
                for i, j in zip(bi, li):
                    grid[i, j] += 1.0
        for i in range(n_birth):
            for j in range(n_life):
                out[f"h{dim}_b{i}l{j}"] = float(grid[i, j])
    return out


def rich_channels(n_birth=4, n_life=4):
    return tuple(f"h{d}_b{i}l{j}" for d in (0, 1)
                 for i in range(n_birth) for j in range(n_life))


class Visit:
    """One dwell at one frequency: the samples and the conditions."""

    def __init__(self, freq, amp, round_idx):
        self.freq, self.amp, self.round = float(freq), float(amp), int(round_idx)
        self.samples = []          # [dict of channel -> value]
        self.t0 = time.time()

    def add(self, sig):
        self.samples.append(sig)

    def col(self, ch):
        return np.array([s[ch] for s in self.samples], dtype=float)

    def __len__(self):
        return len(self.samples)


class Candidate:
    """One frequency, measured across several visits."""

    def __init__(self, freq):
        self.freq = float(freq)
        self.visits = []
        self.amp = None

    def all_col(self, ch):
        if not self.visits:
            return np.zeros(0)
        return np.concatenate([v.col(ch) for v in self.visits if len(v)]) \
            if any(len(v) for v in self.visits) else np.zeros(0)

    def n_samples(self):
        return sum(len(v) for v in self.visits)

    def variance_split(self, ch):
        """(within-visit var, between-visit var) for this channel.

        If between dominates, the pattern is stable moment to moment but the
        rig drifts between runs — the readout needs recalibrating every session
        rather than a fixed threshold burned in once.
        """
        cols = [v.col(ch) for v in self.visits if len(v) > 1]
        if not cols:
            return 0.0, 0.0
        within = float(np.mean([c.var(ddof=1) for c in cols]))
        means = np.array([c.mean() for c in cols])
        between = float(means.var(ddof=1)) if len(means) > 1 else 0.0
        return within, between


def separability(a: Candidate, b: Candidate, ch):
    """d' on one channel, using the TOTAL variance (within + between visits).

    Using within-visit variance alone would flatter the result exactly the way
    a single dwell does — it reports how steady the pattern is while nothing
    changes, not how reliably you could read the bit tomorrow.
    """
    ca, cb = a.all_col(ch), b.all_col(ch)
    if len(ca) < MIN_SAMPLES or len(cb) < MIN_SAMPLES:
        return None
    va, vb = ca.var(ddof=1), cb.var(ddof=1)
    pooled = math.sqrt((va + vb) / 2.0)
    # A live dish is never noiseless. Variance at or near zero means the
    # measurement is stuck, not that the bit is perfect -- a frozen camera
    # frame or a stalled TDA worker repeats one value and would otherwise
    # report d' in the millions and a bit error rate of exactly zero. Scale
    # the floor to the signal so it works for regularity (order 1) and for
    # n_triangles (order 100) alike.
    scale = max(abs(ca.mean()), abs(cb.mean()), 1e-9)
    degenerate = pooled < DEGENERATE_SD_FRACTION * scale
    pooled = max(pooled, DEGENERATE_SD_FRACTION * scale)
    d = min(abs(ca.mean() - cb.mean()) / pooled, D_PRIME_CAP)
    # Threshold where the two Gaussians cross, weighted by their widths — the
    # actual decision boundary a detector would use, not the naive midpoint.
    sa, sb = math.sqrt(max(va, 1e-12)), math.sqrt(max(vb, 1e-12))
    thr = (ca.mean() * sb + cb.mean() * sa) / (sa + sb)
    return {
        "channel": ch, "d_prime": d, "ber": _q(d / 2.0),
        "degenerate": bool(degenerate),
        "threshold": thr,
        "mean_lo": min(ca.mean(), cb.mean()), "mean_hi": max(ca.mean(), cb.mean()),
        "sd_lo": sa if ca.mean() < cb.mean() else sb,
        "sd_hi": sb if ca.mean() < cb.mean() else sa,
        "n_lo": len(ca), "n_hi": len(cb),
    }


def rank_pair(a: Candidate, b: Candidate, min_spread=1.06):
    """Best single-channel readout for this pair, plus every channel's d'."""
    if min(a.freq, b.freq) <= 0:
        return None
    if max(a.freq, b.freq) / min(a.freq, b.freq) < min_spread:
        return None            # too close: they beat in the water and smear
    chans = [c for c in (separability(a, b, ch) for ch in CHANNELS) if c]
    if not chans:
        return None
    # Prefer an honestly-measured channel over a stuck one, even if the stuck
    # one scores higher -- which it always will.
    live = [c for c in chans if not c["degenerate"]]
    best = max(live or chans, key=lambda c: c["d_prime"])
    return {
        "zero_hz": round(a.freq, 2), "one_hz": round(b.freq, 2),
        "zero_amp": a.amp, "one_amp": b.amp,
        "best": best,
        "channels": sorted(chans, key=lambda c: -c["d_prime"]),
    }


class BitTuner:
    """State machine that drives the finder through the A/B measurement.

    Round-robins the candidates `visits` times. At each stop it waits for the
    amplitude controller to lock, discards `settle_secs` of frames (the water
    is still rearranging and those frames belong to neither symbol), then
    samples for `dwell_secs`.
    """

    SEEK, SETTLE, SAMPLE, DONE = "SEEK", "SETTLE", "SAMPLE", "DONE"

    def __init__(self, freqs, visits=3, dwell_secs=8.0, settle_secs=3.0,
                 min_spread=1.06):
        self.cands = [Candidate(f) for f in sorted(set(round(float(f), 2)
                                                       for f in freqs))]
        self.visits = int(visits)
        self.dwell_secs = float(dwell_secs)
        self.settle_secs = float(settle_secs)
        self.min_spread = float(min_spread)
        self.round = 0
        self.idx = 0
        self.phase = self.SEEK
        self._phase_t = time.time()
        self._visit = None
        self.finished = False

    # ── driving ──
    @property
    def current(self):
        return self.cands[self.idx] if self.idx < len(self.cands) else None

    def target(self):
        """The frequency the finder should be driving right now."""
        c = self.current
        return c.freq if c else None

    def on_locked(self, amp):
        """Controller settled at the current target — start the settle window."""
        if self.phase != self.SEEK:
            return
        c = self.current
        if c is None:
            return
        c.amp = float(amp)
        self._visit = Visit(c.freq, amp, self.round)
        self.phase = self.SETTLE
        self._phase_t = time.time()

    def sample(self, stats):
        """Offer one TDA frame. Ignored unless we are in the sampling window."""
        if self.phase == self.SAMPLE and self._visit is not None:
            self._visit.add(extract_signature(stats))

    def tick(self):
        """Advance. Returns True when the caller should retune to a new target."""
        if self.finished:
            return False
        now = time.time()
        if self.phase == self.SETTLE and now - self._phase_t >= self.settle_secs:
            self.phase = self.SAMPLE
            self._phase_t = now
            return False
        if self.phase == self.SAMPLE and now - self._phase_t >= self.dwell_secs:
            c = self.current
            if c is not None and self._visit is not None and len(self._visit):
                c.visits.append(self._visit)
            self._visit = None
            self.idx += 1
            if self.idx >= len(self.cands):
                self.idx = 0
                self.round += 1
                if self.round >= self.visits:
                    self.phase = self.DONE
                    self.finished = True
                    return False
            self.phase = self.SEEK
            self._phase_t = now
            return True             # retune
        return False

    def progress(self):
        done = self.round * len(self.cands) + self.idx
        return done, self.visits * len(self.cands)

    # ── results ──
    def ranking(self, n=10):
        out = []
        for i in range(len(self.cands)):
            for j in range(i + 1, len(self.cands)):
                r = rank_pair(self.cands[i], self.cands[j], self.min_spread)
                if r:
                    out.append(r)
        out.sort(key=lambda r: -r["best"]["d_prime"])
        return out[:n]

    def drift_report(self):
        rows = []
        for c in self.cands:
            for ch in CHANNELS:
                w, b = c.variance_split(ch)
                if w or b:
                    rows.append({"freq": c.freq, "channel": ch,
                                 "within": w, "between": b,
                                 "drift_share": b / (w + b) if (w + b) > 0 else 0.0})
        return rows

    def save(self, path):
        payload = {
            "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "visits": self.visits, "dwell_secs": self.dwell_secs,
            "candidates": [{"freq": c.freq, "amp": c.amp,
                            "n_visits": len(c.visits), "n_samples": c.n_samples()}
                           for c in self.cands],
            "ranking": self.ranking(n=25),
            "drift": self.drift_report(),
        }
        with open(path, "w") as fh:
            json.dump(payload, fh, indent=2, default=float)
        return payload


def format_ranking(tuner, n=6):
    lines = []
    rows = tuner.ranking(n)
    if not rows:
        return "  no pairs measured yet"
    lines.append(f"  {'ZERO':>8} {'ONE':>8}  {'readout':>17} {'d-prime':>8} "
                 f"{'BER':>9}  threshold")
    lines.append("  " + "-" * 72)
    for r in rows:
        b = r["best"]
        ber = b["ber"]
        ber_s = f"{ber:.2e}" if ber < 1e-3 else f"{ber*100:.1f}%"
        flag = "  [STUCK: no variance -- check the camera]" if b["degenerate"] else ""
        lines.append(f"  {r['zero_hz']:>7.1f}H {r['one_hz']:>7.1f}H  "
                     f"{b['channel']:>17} {b['d_prime']:>8.2f} {ber_s:>9}  "
                     f"{b['threshold']:.3g}{flag}")
    return "\n".join(lines)

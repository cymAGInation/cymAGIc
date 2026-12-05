"""
dish_word — hello world for the cymatic computer
================================================

The opmap addresses. You click coordinate (A,B), it computes one scalar, it
plays one tone. That is a serial lookup table driving a massively parallel
medium one cell at a time, and it throws away the only advantage the water has.

Two counts say why addressing cannot be the shape of this machine:

    8-bit opmap        65,536 (A,B) pairs
    dish               ~50 lockable modes, 20-120 Hz

Off by three orders of magnitude, and not for want of engineering. But the
opmap does not really address 65,536 states either — popcount collapses every
one of those pairs onto 9 spin values. So giving up addressing costs nothing
that was there.

What replaces it is SUPERPOSITION. N modes driven together are held by the dish
as one field, simultaneously, and one camera frame reads the whole thing:

    N drive channels  ->  2^N input states  ->  1 field  ->  1 frame

Three oscillators is an 8-state register made of water. That is the parallelism
— it is in the medium holding a superposition and the readout being a whole
field, not in how many frequencies you can name.

WHAT THIS PROGRAM MEASURES
--------------------------
Hello world for a computer is: write a value, read it back, check it survived.
So this drives all 2^N subsets of a chosen mode set, samples the topological
signature of each, and answers two questions.

  1. CAPACITY — are all 2^N states mutually distinguishable? The weakest pair
     sets the bound. If the worst d' is 0.8, the register does not hold N bits
     no matter how good the best pair looks.

  2. LINEARITY — and this is the one that decides whether it can compute at
     all. Fit the measured signature as an additive model over the input bits:

         y  =  b0 + b1*x1 + b2*x2 + ... + (interaction terms)

     If the additive part explains everything, the machine is a linear encoder.
     A linearly separable function is all you can ever read off it — no XOR,
     no parity, exactly the perceptron limit. If the interaction terms are
     real, and larger than the measurement noise, then XOR is physically
     available and the water is doing something a lookup table was not.

     This is a measurable property of the rig, not a philosophical one, and it
     is the honest gate to put in front of "cymatic computing".
"""

import itertools
import json
import math
import time

import numpy as np

from bit_tuner import (CHANNELS, DIRECT_CHANNELS, DERIVED_CHANNELS, Visit,
                       extract_signature, separability, Candidate, MIN_SAMPLES)


class DriveState:
    """One input word: which modes are on, and the chord that expresses it."""

    def __init__(self, bits, modes):
        # bits[i] is 1 when modes[i] sounds. bits is the WORD being written.
        self.bits = tuple(int(b) for b in bits)
        self.modes = [m for b, m in zip(self.bits, modes) if b]
        self.cand = Candidate(0.0)          # reuses the sampling/variance code
        self.cand.freq = float(self.modes[0][0]) if self.modes else 0.0

    @property
    def label(self):
        return "".join(str(b) for b in self.bits)

    @property
    def partials(self):
        """[(freq, amp), ...] for SineDriver.set_partials. Empty = silence,
        which is the all-zeros word and a real state: the dish at rest is what
        every pattern is read against."""
        return [(f, a) for f, a in self.modes]

    def __repr__(self):
        f = ",".join(f"{m[0]:.0f}" for m in self.modes) or "silence"
        return f"<{self.label}: {f}>"


def all_states(modes, limit=None):
    """Every subset of the mode set, as words, low to high."""
    n = len(modes)
    words = [tuple((i >> k) & 1 for k in range(n)) for i in range(2 ** n)]
    if limit:
        words = words[:limit]
    return [DriveState(w, modes) for w in words]


# ──────────────────────────────────────────────────────────────────────────────
#  Capacity — can the register hold the word?
# ──────────────────────────────────────────────────────────────────────────────

def capacity(states, channel=None):
    """Pairwise separability over every pair of states.

    The MINIMUM matters, not the mean. A register with one confusable pair
    drops a bit, and averaging hides exactly that.
    """
    rows, worst = [], None
    for a, b in itertools.combinations(states, 2):
        chans = [c for c in (separability(a.cand, b.cand, ch)
                             for ch in (CHANNELS if channel is None else [channel]))
                 if c]
        live = [c for c in chans if not c["degenerate"]]
        if not (live or chans):
            continue
        best = max(live or chans, key=lambda c: c["d_prime"])
        r = {"a": a.label, "b": b.label, "channel": best["channel"],
             "d_prime": best["d_prime"], "ber": best["ber"],
             "degenerate": best["degenerate"]}
        rows.append(r)
        if worst is None or r["d_prime"] < worst["d_prime"]:
            worst = r
    return rows, worst


# ──────────────────────────────────────────────────────────────────────────────
#  Linearity — can it compute, or only encode?
# ──────────────────────────────────────────────────────────────────────────────

def design_matrix(words, max_order=None):
    """Columns: intercept, each bit, then every interaction up to max_order.

    An interaction column is the PRODUCT of its bits, which for 0/1 inputs is
    exactly the AND of those bits. So the coefficient on the x1*x2 column is
    literally 'how much does the output change when both are on, beyond what
    each contributes alone' — and that quantity being non-zero is what makes
    XOR readable.
    """
    n = len(words[0])
    terms = [()]                                  # intercept
    order = n if max_order is None else int(max_order)
    for k in range(1, order + 1):
        terms.extend(itertools.combinations(range(n), k))
    X = np.array([[1.0 if not t else float(np.prod([w[i] for i in t]))
                   for t in terms] for w in words], dtype=float)
    return X, terms


def linearity(states, channel):
    """Fit additive-only, then additive+interactions, and compare.

    Returns the share of structure the additive model misses, measured against
    the rig's own noise so 'the residual is big' means something.
    """
    words = [s.bits for s in states]
    y, noise = [], []
    for s in states:
        col = s.cand.all_col(channel)
        if len(col) < MIN_SAMPLES:
            return None
        y.append(col.mean())
        # Standard error of each state's mean — the precision the fit is
        # entitled to expect. Comparing residuals to raw sample sd would call
        # every rig nonlinear.
        noise.append(col.std(ddof=1) / math.sqrt(len(col)))
    y = np.array(y); noise = np.array(noise)
    n = len(words[0])

    X1, _ = design_matrix(words, max_order=1)          # additive only
    if X1.shape[0] <= X1.shape[1]:
        return None
    b1, *_ = np.linalg.lstsq(X1, y, rcond=None)
    r1 = y - X1 @ b1

    Xf, terms = design_matrix(words, max_order=n)      # full, with interactions
    bf, *_ = np.linalg.lstsq(Xf, y, rcond=None)

    var_y = y.var()
    sigma = float(np.sqrt(np.mean(noise ** 2))) or 1e-12
    # Largest interaction coefficient, and the top-order one (the XOR term).
    inter = [(t, bf[i]) for i, t in enumerate(terms) if len(t) >= 2]
    top = [(t, c) for t, c in inter if len(t) == n]
    return {
        "channel": channel,
        "additive_r2": float(1 - r1.var() / var_y) if var_y > 0 else 0.0,
        "residual_rms": float(np.sqrt(np.mean(r1 ** 2))),
        "noise_rms": sigma,
        # How many standard errors of structure the additive model leaves on
        # the table. Above ~3 the interactions are real.
        "residual_sigmas": float(np.sqrt(np.mean(r1 ** 2)) / sigma),
        "max_interaction": max((abs(c) for _t, c in inter), default=0.0),
        "max_interaction_sigmas": float(max((abs(c) for _t, c in inter),
                                            default=0.0) / sigma),
        "top_order_term": (list(top[0][0]), float(top[0][1])) if top else None,
        "top_order_sigmas": float(abs(top[0][1]) / sigma) if top else 0.0,
    }


def xor_verdict(lin, threshold=3.0):
    """Plain-language read of the linearity fit."""
    if lin is None:
        return "not enough samples to judge"
    s = lin["residual_sigmas"]
    if s < 1.0:
        return ("ADDITIVE — the output is a linear function of the input bits. "
                "Only linearly separable functions are readable: no XOR, no "
                "parity. This is an encoder, not a computer.")
    if s < threshold:
        return (f"MARGINAL — {s:.1f}σ of non-additive structure. Suggestive, "
                "but inside the range noise alone could produce. More visits.")
    return (f"NONLINEAR — {s:.1f}σ of structure the additive model cannot "
            "reach. Interaction terms are real, so XOR and parity are "
            "physically available on this rig.")


# ──────────────────────────────────────────────────────────────────────────────
#  The run
# ──────────────────────────────────────────────────────────────────────────────

class WordTuner:
    """Drives every input word into the water and samples what comes back.

    Same shape as BitTuner, but a stop is a CHORD rather than a single tone, so
    the thing being characterised is the register rather than one bit. Words
    are visited round-robin and revisited, for the same reason: sampling one
    long dwell per word measures frame noise and calls drift stability.
    """

    SEEK, SETTLE, SAMPLE, DONE = "SEEK", "SETTLE", "SAMPLE", "DONE"

    def __init__(self, modes, visits=3, dwell_secs=8.0, settle_secs=4.0):
        self.modes = [(float(f), float(a)) for f, a in modes]
        self.states = all_states(self.modes)
        self.visits = int(visits)
        self.dwell_secs = float(dwell_secs)
        self.settle_secs = float(settle_secs)
        self.round = 0
        self.idx = 0
        self.phase = self.SEEK
        self._phase_t = time.time()
        self._visit = None
        self.finished = False

    @property
    def current(self):
        return self.states[self.idx] if self.idx < len(self.states) else None

    def target_partials(self):
        c = self.current
        return c.partials if c else []

    def begin(self):
        """Chord is now being driven — start the settle window."""
        if self.phase != self.SEEK:
            return
        c = self.current
        if c is None:
            return
        self._visit = Visit(c.cand.freq, 0.0, self.round)
        self.phase = self.SETTLE
        self._phase_t = time.time()

    def sample(self, stats):
        if self.phase == self.SAMPLE and self._visit is not None:
            self._visit.add(extract_signature(stats))

    def tick(self):
        """Advance. True means the caller should drive the next word."""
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
                c.cand.visits.append(self._visit)
                c.cand.amp = 0.0
            self._visit = None
            self.idx += 1
            if self.idx >= len(self.states):
                self.idx = 0
                self.round += 1
                if self.round >= self.visits:
                    self.phase = self.DONE
                    self.finished = True
                    return False
            self.phase = self.SEEK
            self._phase_t = now
            return True
        return False

    def progress(self):
        return self.round * len(self.states) + self.idx, \
            self.visits * len(self.states)

    # ── results ──
    def report(self):
        rows, worst = capacity(self.states)
        lins = [l for l in (linearity(self.states, ch) for ch in CHANNELS) if l]
        for l in lins:
            l["direct"] = l["channel"] in DIRECT_CHANNELS
        # The verdict rests only on directly-measured channels. A derived
        # channel is arithmetic, and arithmetic is not the dish computing.
        direct = [l for l in lins if l["direct"]]
        best_lin = max(direct, key=lambda l: l["residual_sigmas"]) if direct else None
        return {"pairs": rows, "worst_pair": worst,
                "linearity": lins, "best_linearity": best_lin}

    def save(self, path, extra=None):
        r = self.report()
        payload = {
            "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "modes": self.modes, "visits": self.visits,
            "dwell_secs": self.dwell_secs,
            "states": [{"word": s.label,
                        "freqs": [m[0] for m in s.modes],
                        "n_visits": len(s.cand.visits),
                        "n_samples": s.cand.n_samples()} for s in self.states],
            **r,
        }
        if extra:
            payload.update(extra)
        with open(path, "w") as fh:
            json.dump(payload, fh, indent=2, default=float)
        return payload


def format_report(tuner):
    r = tuner.report()
    n = len(tuner.modes)
    out = []
    out.append(f"  {n} modes -> {2**n} states: "
               + ", ".join(f"{f:.0f}Hz" for f, _a in tuner.modes))
    out.append("")
    out.append("  CAPACITY — every pair of words must be distinguishable")
    out.append("    (best channel chosen per pair, so this is an upper bound:")
    out.append("     a real decoder must commit to one readout for all words)")
    worst = r["worst_pair"]
    if not worst:
        out.append("    not enough samples")
    else:
        rows = sorted(r["pairs"], key=lambda p: p["d_prime"])
        out.append(f"    {'word':>6} {'word':>6}  {'readout':>17} {'d-prime':>8}")
        out.append("    " + "-" * 42)
        for p in rows[:5]:
            out.append(f"    {p['a']:>6} {p['b']:>6}  {p['channel']:>17} "
                       f"{p['d_prime']:>8.2f}")
        if len(rows) > 5:
            out.append(f"    ... {len(rows)-5} stronger pairs not shown")
        out.append("")
        out.append(f"    weakest pair {worst['a']} vs {worst['b']}: "
                   f"d' = {worst['d_prime']:.2f}  "
                   f"(bit error {worst['ber']*100:.1f}%)")
        bits = n if worst["d_prime"] >= 3.0 else 0
        if bits:
            out.append(f"    -> the register holds {n} bits")
        else:
            out.append(f"    -> does NOT hold {n} bits; the weakest pair is "
                       f"confusable. Use fewer or further-apart modes.")
    out.append("")
    out.append("  LINEARITY — can it compute, or only encode?")
    bl = r["best_linearity"]
    if not bl:
        out.append("    not enough samples")
    else:
        for l in sorted(r["linearity"], key=lambda l: -l["residual_sigmas"]):
            tag = "" if l["direct"] else "   [derived - excluded from verdict]"
            out.append(f"    {l['channel']:>17}  additive R2 {l['additive_r2']:>6.3f}   "
                       f"non-additive {l['residual_sigmas']:>6.1f}σ{tag}")
        out.append("")
        out.append(f"    {xor_verdict(bl)}")
    return "\n".join(out)

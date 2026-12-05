"""
dish_time — what the dish can compute in pulses, and how much of it is usable
=============================================================================

Everything before this treated the water as a lookup table: hold a chord, wait
for it to settle, read the pattern. That costs 12 seconds a symbol and uses
none of what makes the medium interesting. It also caps the state space at 2^N
for N modes.

Driven in PULSES the object is something else entirely — a dynamical system
with memory. The state at time t is not a function of the drive at time t, it
is a function of the drive's whole recent HISTORY, because the water is still
moving from what you did to it a moment ago. That is not a bigger lookup table;
it is a different computational class, and it is the well-trodden one: a
physical reservoir. (A literal bucket of water was made to solve XOR this way.)

It is also the answer to the problem the steady-state test ran into. XOR is not
linearly separable in the inputs, so a static additive readout can never reach
it. But XOR of two TIME-SEPARATED pulses is reachable, if the medium holds the
first pulse long enough to still be present when the second arrives, and mixes
them nonlinearly when it does. Memory plus nonlinearity is the whole recipe.

"INFINITE VARIETY" IS TRUE AND NOT AUTOMATICALLY USEFUL
-------------------------------------------------------
The space of pulse trajectories really is infinite-dimensional. But only three
things make any of it computation, and each is measurable:

  REACHABLE     — can the drive actually put the dish in that state
  DISTINGUISHABLE — can the camera tell those states apart
  REPRODUCIBLE  — does the same input give the same state, twice

Infinite variety with no reproducibility is not a rich computer, it is a noise
source, and the two look identical until you check. So this module measures:

  1. TIMESCALES. Rise time (how long a pattern takes to form) and decay time
     (how long it persists once the drive stops). Rise sets the fastest symbol
     rate; decay sets the memory horizon. Together they turn "infinite
     variety" into a bit rate and a memory depth — concrete numbers.

  2. MEMORY CAPACITY. Drive a random pulse train, then ask how well a LINEAR
     readout of the current pattern reconstructs the input from τ steps ago.
     Summed over τ this is Jaeger's memory capacity: the number of past
     symbols the water is still holding.

  3. NONLINEAR CLASS. Fit that same linear readout to delayed XOR and parity.
     A linear readout cannot compute XOR — so if one succeeds on the dish's
     state, the nonlinearity was supplied physically.

     THE CONTROL MATTERS MORE THAN THE RESULT. The same fit is run against the
     raw input history as features. A linear map of [u(k-1), u(k-2)] cannot do
     XOR, by definition — that is what "not linearly separable" means. If the
     control scores near chance and the dish scores well, the water did it. If
     BOTH score well, the fitting procedure is leaking and the result is void.
     Reported side by side, always, because this is exactly the claim that is
     easiest to fool yourself about.

  4. ECHO STATE PROPERTY. The same input sequence is driven twice. If the two
     state trajectories converge, the dish forgets its initial condition and is
     reproducible. If they diverge, it is chaotic — infinite variety of the
     useless kind, and no readout trained today works tomorrow.
"""

import json
import math
import time

import numpy as np

from bit_tuner import (CHANNELS, DIRECT_CHANNELS, extract_signature,
                       extract_rich_signature, rich_channels)


# ──────────────────────────────────────────────────────────────────────────────
#  Drive protocol
# ──────────────────────────────────────────────────────────────────────────────

class PulseTrain:
    """A clocked binary drive: at each step the mode is on or off.

    The same sequence is repeated `repeats` times. That is not redundancy —
    it is the echo-state test. A reservoir that forgets its initial condition
    produces the same trajectory each pass; one that does not, does not.
    """

    def __init__(self, mode, n_steps=240, step_secs=0.25, repeats=2,
                 duty=1.0, seed=17):
        self.freq, self.amp = float(mode[0]), float(mode[1])
        self.n_steps = int(n_steps)
        self.step_secs = float(step_secs)
        self.repeats = max(1, int(repeats))
        self.duty = float(np.clip(duty, 0.05, 1.0))
        rng = np.random.default_rng(seed)
        self.bits = rng.integers(0, 2, self.n_steps).astype(int)

    @property
    def total_steps(self):
        return self.n_steps * self.repeats

    def bit_at(self, global_step):
        return int(self.bits[global_step % self.n_steps])

    def amp_at(self, global_step, t_in_step):
        """Drive level right now. Duty < 1 makes it a genuine impulse — on for
        the first fraction of the step, off for the rest — which is what
        exposes the decay tail. Duty = 1 is a held level and measures the rise
        only."""
        if not self.bit_at(global_step):
            return 0.0
        return self.amp if t_in_step <= self.step_secs * self.duty else 0.0


class Step:
    """One clock step: the bit driven, and every frame observed during it."""

    __slots__ = ("index", "bit", "t0", "frames")

    def __init__(self, index, bit, t0):
        self.index, self.bit, self.t0 = int(index), int(bit), float(t0)
        self.frames = []          # [(t_rel, signature dict)]

    def add(self, t_rel, sig):
        self.frames.append((float(t_rel), sig))

    def vector(self, channels, read_frac=0.5):
        """State vector for this step: the signature averaged over the LAST
        `read_frac` of the step.

        Reading the whole step would average the transient together with the
        settled part and blur exactly the dynamics being measured. Reading only
        the tail asks 'where did this step leave the dish', which is what the
        next step's response depends on.
        """
        if not self.frames:
            return None
        span = max(t for t, _ in self.frames) or 1e-9
        tail = [s for t, s in self.frames if t >= span * (1.0 - read_frac)]
        use = tail or [s for _t, s in self.frames]
        return np.array([np.mean([s[c] for s in use]) for c in channels],
                        dtype=float)

    def curve(self, channel):
        """(t_rel, value) through the step — the transient itself."""
        if not self.frames:
            return np.zeros(0), np.zeros(0)
        ts = np.array([t for t, _ in self.frames])
        vs = np.array([s[channel] for _t, s in self.frames])
        o = np.argsort(ts)
        return ts[o], vs[o]


# ──────────────────────────────────────────────────────────────────────────────
#  Timescales — the numbers that turn "infinite variety" into a bit rate
# ──────────────────────────────────────────────────────────────────────────────

def _exp_tau(t, y):
    """Time constant of y(t) = A + B*exp(-t/tau), by separable least squares.

    The obvious method -- estimate the asymptote from the tail, then fit a line
    to log|y - y_inf| -- is biased and, worse, fails silently. Measured against
    a known tau of 20 ms observed over a 50 ms window it returned 13.7 ms (32%
    low: over 2.5 time constants the tail has not reached the asymptote, so
    y_inf comes out short and the residual appears to decay too fast). With a
    true tau of 300 ms over the same window it returned 16 ms -- wrong by a
    factor of eighteen, stated with total confidence. Since tau is exactly the
    number that becomes "max symbol rate", that is not a tolerable failure.

    So: scan tau over a grid, and at each one solve for A and B in closed form
    (they enter linearly once tau is fixed). Keep the tau with the smallest
    residual. No asymptote has to be guessed.

    Returns (tau, reason). tau is None when the fit is not identifiable, and
    reason says which way -- a time constant longer than the window you watched
    is not a measurement, and reporting one would be inventing data.
    """
    t = np.asarray(t, dtype=float); y = np.asarray(y, dtype=float)
    if len(t) < 5 or np.std(y) < 1e-12:
        return None, "too few points"
    span = float(t.max() - t.min())
    if span <= 0:
        return None, "zero span"
    grid = np.geomspace(span / 20.0, span * 4.0, 60)
    best = (np.inf, None)
    for tau in grid:
        B = np.exp(-t / tau)
        M = np.column_stack([np.ones_like(B), B])
        try:
            coef, *_ = np.linalg.lstsq(M, y, rcond=None)
        except np.linalg.LinAlgError:
            continue
        res = float(np.sum((y - M @ coef) ** 2))
        if res < best[0]:
            best = (res, tau)
    tau = best[1]
    if tau is None:
        return None, "no fit"
    # At the grid edges the parameter is not identified: too fast for the
    # sampling to resolve, or too slow to have shown any curvature yet.
    if tau >= grid[-1] * 0.99:
        return None, "longer than the observation window"
    if tau <= grid[0] * 1.01:
        return None, "faster than the sampling"
    return float(tau), "ok"


def timescales(steps, channel="n1", n_bins=10):
    """Rise and decay time constants, from transients AVERAGED over transitions.

    Fitting each step separately and taking the median throws away the only
    thing that makes this measurable: there are dozens of transitions and they
    are all the same experiment. Aligning them on the step boundary and
    averaging first cuts the noise by sqrt(N) before any fitting happens, which
    is the difference between a resolvable time constant and "not resolved".

    Only genuine transitions are used. A step whose predecessor carried the
    same bit is already settled and has no transient in it.
    """
    def stack(pairs):
        if len(pairs) < 2:
            return None, None, 0
        span = max((max(t for t, _ in st.frames) for st in pairs if st.frames),
                   default=0.0)
        if span <= 0:
            return None, None, 0
        edges = np.linspace(0.0, span, n_bins + 1)
        acc = [[] for _ in range(n_bins)]
        for st in pairs:
            for t_rel, sig in st.frames:
                b = int(np.clip(np.searchsorted(edges, t_rel) - 1, 0, n_bins - 1))
                acc[b].append(sig[channel])
        ts, ys = [], []
        for i, vals in enumerate(acc):
            if vals:
                ts.append(0.5 * (edges[i] + edges[i + 1]))
                ys.append(float(np.mean(vals)))
        return np.array(ts), np.array(ys), len(pairs)

    rises = [c for p, c in zip(steps, steps[1:])
             if p.bit == 0 and c.bit == 1 and c.frames]
    decays = [c for p, c in zip(steps, steps[1:])
              if p.bit == 1 and c.bit == 0 and c.frames]
    tr, yr, nr = stack(rises)
    td, yd, nd = stack(decays)
    r, r_why = _exp_tau(tr, yr) if tr is not None else (None, "no transitions")
    d, d_why = _exp_tau(td, yd) if td is not None else (None, "no transitions")
    return {
        "rise_tau_s": r, "rise_reason": r_why,
        "decay_tau_s": d, "decay_reason": d_why,
        "n_rise": nr, "n_decay": nd,
        # Rules of thumb, labelled as such: a symbol needs a few time constants
        # to form, and memory lasts a few decay constants.
        "max_symbol_rate_hz": (1.0 / (3.0 * r)) if r else None,
        "memory_horizon_s": (3.0 * d) if d else None,
    }


# ──────────────────────────────────────────────────────────────────────────────
#  Readout fitting — ridge, with a held-out split, because this is the part
#  that is easy to fool yourself with
# ──────────────────────────────────────────────────────────────────────────────

def _fit_eval(X, y, alpha=1e-2, train_frac=0.7):
    """Ridge fit on the first chunk, scored on the last. Returns test R^2.

    Split is by TIME, not shuffled. Shuffling a time series leaks neighbouring
    samples across the split and inflates every score — for a system whose
    whole point is temporal correlation, that would be self-deception.
    """
    n = len(y)
    if n < 20:
        return None
    k = int(n * train_frac)
    Xtr, Xte, ytr, yte = X[:k], X[k:], y[:k], y[k:]
    if len(yte) < 5 or np.std(yte) < 1e-12:
        return None
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < 1e-12] = 1.0
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd
    Xtr = np.hstack([Xtr, np.ones((len(Xtr), 1))])
    Xte = np.hstack([Xte, np.ones((len(Xte), 1))])
    A = Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1])
    try:
        w = np.linalg.solve(A, Xtr.T @ ytr)
    except np.linalg.LinAlgError:
        return None
    pred = Xte @ w
    ss_res = float(np.sum((yte - pred) ** 2))
    ss_tot = float(np.sum((yte - yte.mean()) ** 2))
    if ss_tot <= 0:
        return None
    return 1.0 - ss_res / ss_tot


def memory_capacity(X, u, max_lag=10):
    """MC(tau) for tau = 1..max_lag, and the sum.

    MC(tau) is the test R^2 of reconstructing u(k-tau) from the state at k.
    Negative R^2 means worse than predicting the mean — clipped to 0, since
    'the water remembers a negative amount' is not a thing.
    """
    out, total = [], 0.0
    for lag in range(1, max_lag + 1):
        if lag >= len(u) - 20:
            break
        r2 = _fit_eval(X[lag:], u[:-lag].astype(float))
        v = max(0.0, r2) if r2 is not None else 0.0
        out.append({"lag": lag, "mc": v})
        total += v
    return out, total


def nonlinear_tasks(X, u, max_lag=3):
    """Delayed XOR and parity, on the dish state AND on the input history.

    The control is the point. Features [u(k-1), u(k-2)] cannot linearly express
    XOR — that is the definition of not linearly separable — so the control
    MUST score near zero. If it does not, the pipeline is leaking and the dish
    result means nothing.
    """
    tasks = []
    n = len(u)
    hist = np.column_stack([np.concatenate([np.zeros(l), u[:-l]])
                            for l in range(1, max_lag + 1)]).astype(float)

    def target(kind, lags):
        y = np.zeros(n)
        for k in range(max(lags), n):
            vals = [u[k - l] for l in lags]
            y[k] = (sum(vals) % 2) if kind == "xor" else float(all(vals))
        return y

    for kind, lags, name in (("xor", (1, 2), "XOR(u[k-1], u[k-2])"),
                             ("xor", (1, 2, 3), "PARITY(u[k-1..k-3])"),
                             ("and", (1, 2), "AND(u[k-1], u[k-2])")):
        y = target(kind, lags)
        s = max(lags)
        dish = _fit_eval(X[s:], y[s:])
        ctrl = _fit_eval(hist[s:], y[s:])
        tasks.append({
            "task": name,
            "dish_r2": dish, "control_r2": ctrl,
            # AND is linearly separable and should be solvable by the control
            # too; it is included precisely as a positive control that the
            # fitting works at all.
            "linearly_separable": kind == "and",
        })
    return tasks


def echo_state(steps_by_pass, channels, read_frac=0.5):
    """Do repeated passes over the same input converge to the same trajectory?

    Reported as the correlation between passes, per channel, after a washout.
    High correlation = the dish forgets where it started and is reproducible.
    Low = chaotic, and nothing trained on it transfers.
    """
    if len(steps_by_pass) < 2:
        return None
    mats = []
    for steps in steps_by_pass:
        v = [s.vector(channels, read_frac) for s in steps]
        if any(x is None for x in v):
            return None
        mats.append(np.array(v))
    m = min(len(x) for x in mats)
    a, b = mats[0][:m], mats[1][:m]
    wash = min(20, m // 4)
    a, b = a[wash:], b[wash:]
    if len(a) < 10:
        return None
    cors = []
    for i, ch in enumerate(channels):
        if a[:, i].std() < 1e-12 or b[:, i].std() < 1e-12:
            continue
        cors.append({"channel": ch,
                     "corr": float(np.corrcoef(a[:, i], b[:, i])[0, 1])})
    if not cors:
        return None
    return {"per_channel": cors,
            "mean_corr": float(np.mean([c["corr"] for c in cors])),
            "n_steps": len(a)}


# ──────────────────────────────────────────────────────────────────────────────
#  The run
# ──────────────────────────────────────────────────────────────────────────────

class PulseProbe:
    """Clocked drive + per-step sampling. No settling, no lock search.

    Deliberately unlike the other tuners: there is nothing to settle to. The
    transient IS the measurement, so the clock runs free and every frame is
    filed against the step it landed in.
    """

    def __init__(self, mode, n_steps=240, step_secs=0.25, repeats=2,
                 duty=1.0, seed=17, read_frac=0.5, channels=None, rich=False):
        self.train = PulseTrain(mode, n_steps, step_secs, repeats, duty, seed)
        self.read_frac = float(read_frac)
        self.rich = bool(rich)
        # The rich readout raises the memory-capacity ceiling from 5 to 37.
        # It costs nothing at drive time -- same frames, more numbers kept.
        self.channels = list(channels or
                             (tuple(DIRECT_CHANNELS) + rich_channels()
                              if rich else DIRECT_CHANNELS))
        self.steps = []
        self._step = None
        self._t0 = None
        self.finished = False

    def start(self):
        self._t0 = time.time()

    @property
    def elapsed(self):
        return 0.0 if self._t0 is None else time.time() - self._t0

    def step_index(self):
        return int(self.elapsed // self.train.step_secs)

    def drive_amp(self):
        """What the driver should output right now."""
        if self.finished or self._t0 is None:
            return 0.0
        k = self.step_index()
        if k >= self.train.total_steps:
            return 0.0
        return self.train.amp_at(k, self.elapsed - k * self.train.step_secs)

    def tick(self):
        """Advance the clock. True when the drive level should be refreshed."""
        if self.finished or self._t0 is None:
            return False
        k = self.step_index()
        if k >= self.train.total_steps:
            self.finished = True
            return True
        if self._step is None or self._step.index != k:
            self._step = Step(k, self.train.bit_at(k), self.elapsed)
            self.steps.append(self._step)
            return True
        return False

    def sample(self, stats):
        if self._step is None or self.finished:
            return
        t_rel = self.elapsed - self._step.index * self.train.step_secs
        sig = extract_signature(stats)
        if self.rich:
            sig.update(extract_rich_signature(stats))
        self._step.add(t_rel, sig)

    def progress(self):
        return min(self.step_index(), self.train.total_steps), \
            self.train.total_steps

    # ── analysis ──
    def matrices(self, pass_idx=0):
        """State matrix X and input vector u for one pass over the sequence."""
        n = self.train.n_steps
        lo, hi = pass_idx * n, (pass_idx + 1) * n
        steps = [s for s in self.steps if lo <= s.index < hi]
        rows, us = [], []
        for s in steps:
            v = s.vector(self.channels, self.read_frac)
            if v is None:
                continue
            rows.append(v)
            us.append(s.bit)
        if len(rows) < 20:
            return None, None
        return np.array(rows), np.array(us)

    def passes(self):
        n = self.train.n_steps
        return [[s for s in self.steps if p * n <= s.index < (p + 1) * n]
                for p in range(self.train.repeats)]

    def report(self, max_lag=10):
        X, u = self.matrices(0)
        ts = timescales(self.steps)
        if X is None:
            return {"timescales": ts, "error": "not enough sampled steps"}
        mc, mc_total = memory_capacity(X, u, max_lag=max_lag)
        tasks = nonlinear_tasks(X, u)
        esp = echo_state(self.passes(), self.channels, self.read_frac)
        return {"timescales": ts, "mc": mc, "mc_total": mc_total,
                "tasks": tasks, "echo_state": esp,
                "step_secs": self.train.step_secs,
                "n_steps_sampled": len(u),
                "frames_per_step": float(np.mean([len(s.frames)
                                                  for s in self.steps]))
                if self.steps else 0.0}

    def save(self, path):
        r = self.report()
        r["measured_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        r["mode_hz"] = self.train.freq
        r["mode_amp"] = self.train.amp
        r["bits"] = self.train.bits.tolist()
        with open(path, "w") as fh:
            json.dump(r, fh, indent=2, default=float)
        return r


def format_report(probe, max_lag=10):
    r = probe.report(max_lag=max_lag)
    o = []
    o.append(f"  mode {probe.train.freq:.1f}Hz  amp {probe.train.amp:.3f}  "
             f"step {probe.train.step_secs*1000:.0f}ms  "
             f"{r.get('n_steps_sampled', 0)} steps sampled, "
             f"{r.get('frames_per_step', 0):.1f} frames/step")
    if r.get("frames_per_step", 0) < 3:
        o.append("    [!] under 3 frames per step -- the clock is faster than "
                 "the camera+TDA pipeline. Raise --pulse-step.")
    o.append("")

    ts = r["timescales"]
    o.append("  TIMESCALES — what sets the bit rate and the memory horizon")
    if ts["rise_tau_s"]:
        o.append(f"    rise  tau = {ts['rise_tau_s']*1000:>7.0f} ms  "
                 f"({ts['n_rise']} transitions averaged)  "
                 f"-> max ~{ts['max_symbol_rate_hz']:.1f} symbols/sec")
    else:
        o.append(f"    rise  tau = not measurable: {ts['rise_reason']}")
        if "longer than" in ts["rise_reason"]:
            o.append("            the pattern takes longer to form than one "
                     "step -- raise --pulse-step until it fits.")
    if ts["decay_tau_s"]:
        o.append(f"    decay tau = {ts['decay_tau_s']*1000:>7.0f} ms  "
                 f"({ts['n_decay']} transitions averaged)  "
                 f"-> memory horizon ~{ts['memory_horizon_s']*1000:.0f} ms")
    else:
        o.append(f"    decay tau = not measurable: {ts['decay_reason']}")
        if "longer than" in ts["decay_reason"]:
            o.append("            the water holds the pattern longer than one "
                     "step -- GOOD for memory, but raise --pulse-step to "
                     "measure how long.")
    o.append("")

    if "mc" in r:
        o.append("  MEMORY CAPACITY — how many past symbols the water still holds")
        for m in r["mc"]:
            bar = "#" * int(round(m["mc"] * 40))
            o.append(f"    lag {m['lag']:>2}  MC {m['mc']:>5.3f}  {bar}")
        o.append(f"    total MC = {r['mc_total']:.2f} steps"
                 f"  ({r['mc_total']*probe.train.step_secs*1000:.0f} ms of history)")
        o.append("")

        o.append("  NONLINEAR CLASS — dish vs control (control MUST fail on XOR)")
        o.append(f"    {'task':>22} {'dish R2':>9} {'control R2':>11}   verdict")
        o.append("    " + "-" * 66)
        for t in r["tasks"]:
            d = t["dish_r2"]; c = t["control_r2"]
            ds = "  n/a" if d is None else f"{d:>9.3f}"
            cs = "  n/a" if c is None else f"{c:>11.3f}"
            if d is None:
                v = "not enough data"
            elif t["linearly_separable"]:
                v = "positive control" + ("" if (c or 0) > 0.3
                                          else "  [!] control should pass this]")
            elif (c or 0) > 0.3:
                v = "[!] VOID — control leaked"
            elif d > 0.5:
                v = "water supplied the nonlinearity"
            elif d > 0.2:
                v = "weak"
            else:
                v = "not reachable"
            o.append(f"    {t['task']:>22} {ds} {cs}   {v}")
        o.append("")

    esp = r.get("echo_state")
    o.append("  ECHO STATE — is it reproducible, or just varied?")
    if not esp:
        o.append("    (needs >= 2 passes over the sequence)")
    else:
        o.append(f"    pass-to-pass correlation {esp['mean_corr']:>6.3f} "
                 f"over {esp['n_steps']} steps")
        if esp["mean_corr"] > 0.8:
            o.append("    -> the dish forgets its initial condition. "
                     "Reproducible: a readout trained today works tomorrow.")
        elif esp["mean_corr"] > 0.4:
            o.append("    -> partially reproducible. Retrain per session.")
        else:
            o.append("    -> NOT reproducible. This is variety without "
                     "repeatability, which is a noise source, not a computer.")
    return "\n".join(o)

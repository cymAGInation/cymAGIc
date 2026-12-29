"""
Nudge controller -- a resonance finder that never stops finding
================================================================

Drop-in replacement for `AmplitudeController` (same `tick(scorer, raw_n1)`
-> amp interface) with a different idea of what finding means.

The ramp controller climbs at a fixed rate and waits for thresholds to fire,
then locks and leaves. It never feels the slope: rising fast (on the flank),
rising slowly (near the top), falling (over the edge into chaos). And once it
has locked, the dish keeps changing under it -- water evaporates, warms, the
coil heats -- and the amplitude that was right at minute 0 is wrong by minute
40. This controller:

  * nudges the amplitude, WAITS FOR THE DISH TO ANSWER, and only then decides
    the next nudge. There is no loop rate. The dish answers fast on the flank
    and slowly near the peak, and "has it answered yet" is read off the score
    trajectory (has it stopped moving relative to its own noise), never off a
    clock. A hard timeout exists only so a dish that never settles (chaos)
    cannot stall the search.

  * remembers every settled answer, forever, in a `ResonanceMap`: a
    recency-weighted kernel over (frequency, amplitude) -> score. That map IS
    the model of the resonance landscape. Its gradient in amplitude says which
    way to step; how much of it is recent and nearby says how big. Big nudges
    where the map is empty, small where it is confident -- the big-then-small
    search falls out of the memory instead of being scripted.

  * never declares "found". On the peak it keeps dithering by the smallest
    step, refreshing the map, so when the peak drifts the gradient reappears
    and the controller follows it. `on_peak` is reported (so a lock can be
    recorded for the rig profile) but the search does not end.

Memory vs replay
----------------
Old answers are not replayed as if that dish still existed. They fade
(exp(-age/tau)) toward a small floor, so a measurement from last week is a
PRIOR -- where to start and how big the first step is -- and never outvotes
what the dish said thirty seconds ago. The live answer is the truth; the log
only shapes where to look for it.
"""

import json
import os
import math
import time

import numpy as np

try:
    from topo_net import TopoNet
except Exception:                       # the harness without scipy, or an old checkout
    TopoNet = None


# ──────────────────────────────────────────────────────────────────────────────
#  The memory
# ──────────────────────────────────────────────────────────────────────────────

class ResonanceMap:
    """Every settled (t, freq, amp, score) response, kernel-smoothed.

    weight(sample) = K_f(freq) * K_a(amp) * recency(age) * superseded
      K_f, K_a   : Gaussian bumps -- bw_freq Hz and bw_amp wide
      recency    : max(exp(-age / tau), floor)   -- fades, never vanishes
      superseded : halves every time the dish is asked again at (nearly) the
                   same place. A new answer here is the truth about here; the
                   old ones become the prior. This is what lets the map follow
                   a drifting peak instead of being anchored by where the peak
                   used to be -- time decay alone is too slow, and the old
                   answers were genuinely right when they were taken.

    `predict` is the weighted mean score, `confidence` the weight mass nearby
    (0 = nothing known here, 1 = well sampled and recent), `slope` the finite
    difference of `predict` along amplitude.
    """

    def __init__(self, path=None, bw_freq=1.5, bw_amp=0.03,
                 tau=90.0, floor=0.02):
        self.path = path
        self.bw_freq = float(bw_freq)
        self.bw_amp = float(bw_amp)
        self.tau = float(tau)
        self.floor = float(floor)
        # Columns: t, freq, amp, score. Grows forever; appended to disk as JSONL.
        self._rows = np.empty((0, 4))
        self._super = np.empty((0,))    # supersession multiplier per row
        self._loading = False
        if path:
            self._loading = True
            try:
                self.load()
            finally:
                self._loading = False

    def __len__(self):
        return int(self._rows.shape[0])

    SUPERSEDE_NEAR = 0.5        # kernel overlap that counts as "the same place"
    SUPERSEDE_BY = 0.5

    def add(self, t, freq, amp, score):
        if len(self):
            _t, f, a, _s = self._rows.T
            near = (np.exp(-((f - freq) / self.bw_freq) ** 2)
                    * np.exp(-((a - amp) / self.bw_amp) ** 2)) > self.SUPERSEDE_NEAR
            self._super = np.where(near, self._super * self.SUPERSEDE_BY, self._super)
        row = np.array([[t, freq, amp, score]], dtype=float)
        self._rows = np.vstack([self._rows, row])
        self._super = np.append(self._super, 1.0)
        if self.path and not self._loading:
            try:
                with open(self.path, "a") as fh:
                    fh.write(json.dumps({"t": t, "freq": freq, "amp": amp,
                                         "score": score}) + "\n")
            except Exception as e:
                print(f"[ResonanceMap] append failed ({e})")

    def _weights(self, freq, amp, now):
        if len(self) == 0:
            return None
        t, f, a, _s = self._rows.T
        kf = np.exp(-((f - freq) / self.bw_freq) ** 2)
        ka = np.exp(-((a - amp) / self.bw_amp) ** 2)
        rec = np.maximum(np.exp(-np.maximum(now - t, 0.0) / self.tau), self.floor)
        return kf * ka * rec * self._super

    def predict(self, freq, amp, now):
        w = self._weights(freq, amp, now)
        if w is None:
            return 0.0, 0.0
        sw = float(w.sum())
        if sw < 1e-9:
            return 0.0, 0.0
        mean = float((w * self._rows[:, 3]).sum() / sw)
        return mean, self.confidence_from_mass(sw)

    @staticmethod
    def confidence_from_mass(sw):
        # One fresh sample right here is mass 1 -> confidence ~0.63; three
        # -> 0.95. Saturating, so a pile of old samples cannot pretend to be
        # certainty.
        return float(1.0 - math.exp(-sw))

    def confidence(self, freq, amp, now):
        w = self._weights(freq, amp, now)
        return 0.0 if w is None else self.confidence_from_mass(float(w.sum()))

    def slope(self, freq, amp, now, h=None):
        """d score / d amp at (freq, amp) -- central difference on the
        smoothed map. Zero where nothing is known on either side."""
        h = h or self.bw_amp * 0.5
        up, cu = self.predict(freq, amp + h, now)
        dn, cd = self.predict(freq, amp - h, now)
        if min(cu, cd) < 0.05:
            return 0.0
        return (up - dn) / (2 * h)

    def has_freq(self, freq, tol=0.6):
        """Has this frequency itself been measured (not just neighbours)?"""
        return len(self) > 0 and bool(np.any(np.abs(self._rows[:, 1] - freq) <= tol))

    def best_amp(self, freq, now, amp_lo, amp_hi, min_conf=0.3):
        """Where the map thinks the peak is at this frequency, and how sure.
        Returns (amp, score, conf) or None if the map knows nothing here."""
        grid = np.linspace(amp_lo, amp_hi, 86)
        best = None
        for a in grid:
            s, c = self.predict(freq, float(a), now)
            if c < min_conf:
                continue
            if best is None or s > best[1]:
                best = (float(a), s, c)
        return best

    # ── persistence ──
    def load(self):
        try:
            rows = []
            with open(self.path) as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    d = json.loads(line)
                    rows.append([d["t"], d["freq"], d["amp"], d["score"]])
            for r in rows:                  # in order, so supersession rebuilds
                self.add(*r)
            print(f"[ResonanceMap] loaded {len(rows)} settled responses "
                  f"from {self.path}")
        except FileNotFoundError:
            pass
        except Exception as e:
            print(f"[ResonanceMap] load failed ({e})")


# ──────────────────────────────────────────────────────────────────────────────
#  The controller
# ──────────────────────────────────────────────────────────────────────────────

class NudgeController:
    """Nudge, wait for the answer, remember it, nudge again. Forever.

    Phases:
      BASELINE  -- silent dish, measure the resting score (seeds the map with
                   "amp 0 scores this", which gives the first nudge a direction)
      NUDGE     -- the loop. `_phase` never leaves it unless aborted.
    """

    BASELINE_SECS = 3.0       # the least; the dish decides the rest
    BASELINE_MAX = 12.0       # water that never settles: do not stall on it
    # Settle detection. While the dish is still answering, the score's
    # frame-to-frame differences share a sign; once it has settled they are
    # coin flips. A t-test on the mean difference tells the two apart with no
    # noise constant and no clock -- a slow tail is caught because its
    # differences stay consistently signed even when each one is tiny.
    SETTLE_FRAMES = 15        # differences considered (scorer updates)
    SETTLE_T = 2.0            # |mean diff| / sem(diff) below this = settled
    MIN_FRAMES = 8            # never call it before this many updates
    MAX_WAIT = 15.0           # chaos never settles; do not stall on it
    ANSWER_FRAMES = 5         # the answer = mean of the last few updates
    # A delta counts as real only when it clears the score's own jitter by
    # this much; below it, direction and step are left alone. This is what
    # stops noise reversals shrinking the step in the flat rings floor.
    SIGNIF = 3.0
    # The drive GLIDES to each nudge target at this rate (amp units / s):
    # a full 0.06 step takes 0.6 s, like a hand turning a knob. SineDriver
    # only smooths within one audio block, so without this every nudge is a
    # jolt -- on the rig a 0.2 s glide still thumped the transducer at 40 Hz
    # and the first frames of the answer were the slosh.
    SLEW = 0.1
    STEP_GROW = 1.25
    STEP_SHRINK = 0.5
    # Local fit: the last few answers as
    #     score ~ b0 + b1*amp + b2*amp^2 + b3*time
    # b1, b2 describe the hump with the drift taken out; b3 IS the drift.
    # Comparing one answer to the previous one cannot tell "I stepped the
    # wrong way" from "the peak moved while I waited" -- this can. And a
    # straight line cannot see a peak at all (the two flanks cancel to
    # "flat"); the curvature term is what lets the controller know it is
    # straddling the top and where the top is: amp* = -b1 / 2*b2.
    FIT_ANSWERS = 8
    FIT_T = 2.5               # |b| / se(b) above this = real

    def __init__(self, freq=120.0, amp_min=0.0, amp_max=0.85,
                 amp_lock_min=0.06, memory: ResonanceMap = None,
                 step_max=0.06, step_min=0.004, clock=time.time,
                 verbose=True, **_kwargs):
        self.freq = float(freq)
        self.amp_min = float(amp_min)
        self.amp_max = float(amp_max)
        # Below this the faint low-amp ring onset lives; it is not the pattern.
        # The map is free to learn otherwise, but the search starts above it.
        self.amp_lock_min = float(amp_lock_min)
        self.memory = memory if memory is not None else ResonanceMap()
        self.step_max = float(step_max)
        self.step_min = float(step_min)
        self._clock = clock
        self.verbose = verbose

        # Attributes the Display / run loop read off AmplitudeController. They
        # are inert here (the ramp rate, hold and threshold knobs have no
        # meaning for a nudger) but keeping them lets the UI bind without
        # special-casing which controller is running.
        self.amp_rate = 0.0
        self.DERIV_WINDOW = 0.0
        self.SETTLE_SECS = 0.0
        self.PATTERN_HOLD_SECS = 0.0
        self.h1_rise_override = None
        self.score_rise = 0.0
        self.score_floor = 0.0
        self.peak_seek = False

        self._init_state()

    # ── lifecycle ──
    def _init_state(self):
        now = self._clock()
        self.current_amp = 0.0
        self.best_amp = 0.0
        self.best_score = 0.0
        self.found = False
        self.not_found = False
        self.aborted = False
        self.on_peak = False
        self.results = []               # (amp, score) for the chart
        self._phase = "BASELINE"
        self._baseline_start = now
        self._last_tick = now
        self._baseline_h1 = None
        self._baseline_score = None
        self._baseline_samples = []
        self._noise = 1e-3              # jitter of the settled score
        self._last_print = 0.0

        # Response tracking for the nudge in flight
        self._nudge_t = now
        self._last_tick = now
        self._target_amp = 0.0          # where the drive is gliding to
        self._resp = []                 # scores seen since the nudge
        self._last_score_val = None
        self._pre_score = None          # settled score before the nudge
        self._dir = 0.0                 # 0 = no previous direction yet
        self._step = self.step_max
        self._nudges = 0
        self._peak_streak = 0
        self._recent = []               # (t, amp, score) last few answers
        self._top = None                # last fitted hump top
        self._top_at = -999             # answer index it was fitted at
        self._cycle = 0                 # dither cycle: left, right, centre
        # The map's slope is trusted until the dish contradicts what the map
        # remembered here. After that the memory has served its purpose
        # (it chose where to start) and only live answers steer.
        self._trust_map = True
        self._remembered = None         # score the map promised at the start
        self._flat_streak = 0
        self._sweep_dir = -1.0          # plateaus are left downward first
        self._window = 0                # scorer's averaging window (updates)

    def reset(self, amp_min=None, amp_max=None, amp_rate=None):
        if amp_min is not None: self.amp_min = float(amp_min)
        if amp_max is not None: self.amp_max = float(amp_max)
        self._init_state()

    def set_freq(self, freq):
        self.freq = float(freq)
        self._init_state()

    def abort(self, silence=True):
        was_at = self.current_amp
        self.found = True
        self.aborted = True
        self.best_amp = 0.0 if silence else was_at
        self.current_amp = self._target_amp = self.best_amp
        if self.verbose:
            print(f"\n  === NUDGE STOPPED at amp={was_at:.4f}"
                  f"{' — tone off' if silence else ''} ===\n")

    @property
    def searching(self):
        return not self.found

    def _h0_deriv(self, now): return 0.0
    def _h1_deriv(self, now): return 0.0

    def status(self):
        """One-line state for the status bar."""
        if self._phase == "BASELINE":
            return "BASELINE"
        conf = self.memory.confidence(self.freq, self.current_amp, self._clock())
        tag = "ON PEAK" if self.on_peak else "NUDGE"
        return (f"{tag} step={self._dir * self._step:+.3f} "
                f"conf={conf:.2f} n={self._nudges}")

    # ── the loop ──
    def tick(self, scorer, raw_n1=None) -> float:
        now = self._clock()
        if self.found:
            return self.best_amp
        score = float(scorer.score)
        if not self._window:
            self._window = int(getattr(scorer, "window", 0) or 0)

        if self._phase == "BASELINE":
            elapsed = now - self._baseline_start
            if score != self._last_score_val:
                self._last_score_val = score
                self._baseline_samples.append(score)
            n = len(self._baseline_samples)
            # Two windows: the score is a windowed mean, and the first
            # window after the tone stops still holds the old pattern.
            need = 2 * max(self.MIN_FRAMES, self._window)
            if self.verbose and now - self._last_print >= 1.0:
                print(f"  [BASELINE] {elapsed:.1f}s  {n}/{need} updates  score={score:.4f}")
                self._last_print = now
            # The silent dish, measured once the water has actually gone
            # quiet: the score's window must have turned over since the
            # tone stopped (a retune leaves the old pattern decaying inside
            # it, which read as a floor of 0.19 on a dish whose floor is
            # 0.0002), and the score must have stopped trending -- the same
            # test the answers use. The cap is only for water that never
            # settles.
            settled = False
            if elapsed >= self.BASELINE_SECS and n >= need:
                win = np.asarray(self._baseline_samples[-(self.SETTLE_FRAMES + 1):], dtype=float)
                d = np.diff(win)
                if d.size >= 4:
                    sem = float(d.std()) / math.sqrt(d.size) + 1e-9
                    # Not trending -- or trending by an amount that no
                    # longer matters (the windowed mean of a quiet dish
                    # creeps for a while after the last pattern leaves it).
                    settled = abs(float(d.mean())) / sem < self.SETTLE_T \
                        and abs(float(win[-1] - win[0])) < max(0.01, 0.1 * float(win[-1]))
            if settled or elapsed >= self.BASELINE_MAX:
                tail = self._baseline_samples[-self.ANSWER_FRAMES:] or [score]
                # Settled: the mean of the tail. Still falling at the cap:
                # the lowest of it -- the quiet dish is below whatever is
                # still leaving the window, and `_floor` corrects the rest.
                self._baseline_score = float(np.mean(tail) if settled else np.min(tail))
                if n >= 3:
                    self._noise = max(1e-3, float(np.std(self._baseline_samples[-need:])))
                self._baseline_h1 = float(raw_n1) if raw_n1 is not None \
                    else scorer.mean_h1
                self.memory.add(now, self.freq, 0.0, self._baseline_score)
                self._start_search(now)
            return 0.0

        # Glide toward the nudge target
        dt = max(0.0, now - self._last_tick)
        self._last_tick = now
        gap = self._target_amp - self.current_amp
        self.current_amp += max(-self.SLEW * dt, min(self.SLEW * dt, gap))
        if abs(self._target_amp - self.current_amp) < 1e-6:
            self.current_amp = self._target_amp

        # Only a new scorer value is a new answer sample. The tick runs at
        # camera rate; the score only moves when the TDA worker delivers.
        if score != self._last_score_val:
            self._last_score_val = score
            self._resp.append(score)
            drift = getattr(scorer, "mean_drift", None)
            if drift is not None and drift == drift and hasattr(self, "_drift"):
                self._drift.append(float(drift))     # NaN = nothing to track
            travel = getattr(scorer, "mean_travel", None)
            if travel is not None and travel == travel and hasattr(self, "_travel"):
                self._travel.append(float(travel))

        if self._answered(now):
            self._on_answer(now)
        return self.current_amp

    def _start_search(self, now):
        """First nudge. The map decides how bold it is."""
        if getattr(self, "_base_sense", None):
            bs = np.asarray(self._base_sense, dtype=float)
            self._act_base = float(bs[-max(5, len(bs) // 2):, 0].mean())
            self._base_sense = []
        known = self.memory.best_amp(self.freq, now, self.amp_lock_min,
                                     self.amp_max, min_conf=0.5)
        if known is not None and self._lifted(known[1]):
            amp, s, conf = known
            self._remembered = s
            if not self.memory.has_freq(self.freq):
                # Only neighbouring frequencies have been measured. Adjacent
                # frequencies on this rig want very different amplitudes
                # (50 Hz: 0.71, 51 Hz: 0.15), so a neighbour's peak is a hint
                # about where to look, not a place to land: start well below
                # it and climb in from the rings side rather than risk
                # arriving in chaos.
                amp = max(self.amp_lock_min, 0.6 * amp)
                self._remembered = None
            # The dish has drifted since this was measured -- start here, but
            # step at half size, not the smallest, so a stale peak is re-found
            # in a few nudges instead of crept toward.
            self._step = self.step_max * 0.5
            if self.verbose:
                print(f"  === BASELINE score={self._baseline_score:.4f} — map "
                      f"remembers {self.freq:.1f}Hz: peak near amp={amp:.3f} "
                      f"(score {s:.3f}, conf {conf:.2f}); starting there ===")
        else:
            amp = self.amp_lock_min
            self._step = self.step_max
            hint = None
            prior = getattr(self, "prior", None)
            if prior is not None:
                try:
                    pa, pc = prior(self.freq)
                    if pc > 0.3 and pa > self.amp_lock_min:
                        # The rig profile has measured near here. Start a
                        # bit below its amplitude and climb in from the
                        # rings side, never land on a guess.
                        amp = max(self.amp_lock_min, 0.6 * float(pa))
                        hint = (float(pa), float(pc))
                except Exception:
                    pass
            if self.verbose:
                if hint:
                    print(f"  === BASELINE score={self._baseline_score:.4f} — "
                          f"rig profile puts {self.freq:.1f}Hz near amp "
                          f"{hint[0]:.3f} (conf {hint[1]:.2f}); starting below "
                          f"it at {amp:.3f} ===")
                else:
                    print(f"  === BASELINE score={self._baseline_score:.4f} — "
                          f"{self.freq:.1f}Hz unknown; starting at "
                          f"amp={amp:.3f}, step {self._step:.3f} ===")
        self._phase = "NUDGE"
        self._dir = 0.0
        self._pre_score = self._baseline_score
        self._apply(amp, now)

    def _apply(self, amp, now):
        self._target_amp = min(self.amp_max, max(self.amp_min, amp))
        self._nudge_t = now
        self._resp = []
        self._nudges += 1

    def _answered(self, now):
        """Has the dish finished responding to the nudge in flight?

        Two gates. First the instrument's: the score is DEFINED as a mean
        over the scorer's window of TDA updates, so until that many new
        updates have arrived the number is still partly the previous
        amplitude's -- not an answer yet, whatever the trend test says.
        Then the dish's: the t-test on first differences, which waits
        while the score is still trending and ends the wait when it is not."""
        n = len(self._resp)
        waited = now - self._nudge_t
        need = max(self.MIN_FRAMES, self._window)
        if n < need:
            return waited > self.MAX_WAIT * 3     # TDA stalled; do not hang
        if waited > self.MAX_WAIT:
            return True
        win = np.asarray(self._resp[-(self.SETTLE_FRAMES + 1):], dtype=float)
        d = np.diff(win)
        if d.size < 4:
            return False
        sem = float(d.std()) / math.sqrt(d.size) + 1e-9
        return abs(float(d.mean())) / sem < self.SETTLE_T

    def _floor(self, resp):
        """The silent dish is the floor by definition, so an answer scoring
        below the baseline is proof the baseline was measured on water that
        had not gone quiet yet. Lower it; definition is height above this."""
        if self._baseline_score is not None and resp < self._baseline_score:
            if self.verbose:
                print(f"  [floor] an answer scored {resp:.4f}, below the silent-dish "
                      f"baseline {self._baseline_score:.4f} — the floor is now {resp:.4f}")
            self._baseline_score = float(resp)

    def _lifted(self, s):
        """Is there a pattern here at all -- has the score left the resting
        dish? Below this the surface is rings; there is nothing to climb yet
        and the only sensible move is up."""
        base = self._baseline_score or 0.0
        return s > base + max(self.SIGNIF * self._noise, 0.5 * base)

    def _local_fit(self):
        """Drift-free local hump from the recent answers. Returns a dict with
        b1, b2 (slope and curvature at the mean amp), their standard errors,
        b3 (drift), the mean amp, resid std -- or None without enough spread."""
        n = len(self._recent)
        if n < 4:
            return None
        r = np.asarray(self._recent[-self.FIT_ANSWERS:], dtype=float)
        t, a, s = r.T
        if a.max() - a.min() < 0.5 * self.step_min or t.max() - t.min() <= 0:
            return None
        am = a.mean(); da = a - am
        cols = [np.ones_like(a), da]
        quad = n >= 5 and np.unique(np.round(a, 5)).size >= 3
        if quad:
            cols.append(da ** 2)
        # The drift term is only identifiable when amplitude and time are
        # not marching together. On a monotone climb they are collinear, and
        # the fit would happily blame a falling score on "drift" while the
        # controller walks off the peak. There, everything is attributed to
        # the move -- the safe assumption. Dithering makes them separable.
        dt_ = t - t.mean()
        with_drift = False
        if da.std() > 0 and dt_.std() > 0:
            corr = float(np.mean(da * dt_) / (da.std() * dt_.std()))
            with_drift = abs(corr) < 0.8
        if with_drift:
            cols.append(dt_)
        X = np.column_stack(cols)
        beta, *_ = np.linalg.lstsq(X, s, rcond=None)
        resid = s - X @ beta
        dof = max(1, len(s) - X.shape[1])
        sig2 = float(resid @ resid) / dof
        try:
            cov = sig2 * np.linalg.inv(X.T @ X)
        except np.linalg.LinAlgError:
            return None
        se = np.sqrt(np.maximum(np.diag(cov), 1e-12))
        out = {"am": am, "b1": float(beta[1]), "se1": float(se[1]),
               "b2": 0.0, "se2": float("inf"),
               "b3": float(beta[-1]) if with_drift else 0.0,
               "rs": math.sqrt(sig2), "span": (a.min(), a.max())}
        if quad:
            out["b2"], out["se2"] = float(beta[2]), float(se[2])
        return out

    def _on_answer(self, now):
        """The dish has answered. Remember it, then decide the next nudge."""
        tail = np.asarray(self._resp[-self.ANSWER_FRAMES:], dtype=float)
        resp = float(tail.mean()) if tail.size else float(self._pre_score or 0.0)
        if tail.size >= 3:
            # Running estimate of how much a settled score wobbles on its own
            self._noise = 0.8 * self._noise + 0.2 * max(float(tail.std()), 1e-3)
        waited = now - self._nudge_t
        self.current_amp = self._target_amp
        self.memory.add(now, self.freq, self.current_amp, resp)
        self.results.append((self.current_amp, resp))
        self._recent.append((now, self.current_amp, resp))
        self._recent = self._recent[-self.FIT_ANSWERS:]

        # What the map now believes about this frequency
        peak = self.memory.best_amp(self.freq, now, self.amp_lock_min,
                                    self.amp_max)
        if peak is not None:
            self.best_amp, self.best_score, _ = peak
        pre = self._pre_score if self._pre_score is not None else resp
        delta = resp - pre
        signif = abs(delta) > self.SIGNIF * self._noise
        lifted = self._lifted(resp)
        peak_lifted = peak is not None and self._lifted(peak[1])
        fit = self._local_fit()
        contradicted = False
        if self._remembered is not None and resp < 0.5 * self._remembered:
            if self._trust_map:
                contradicted = True
                if self.verbose:
                    print(f"  --- memory promised {self._remembered:.3f} here, "
                          f"dish says {resp:.3f}: a different dish now, "
                          f"steering live ---")
            self._trust_map = False
        g_map = (self.memory.slope(self.freq, self.current_amp, now)
                 if self._trust_map else 0.0)

        new_dir, step, why = (self._dir or 1.0), self._step, "probing"
        target = None                   # absolute amp for the next nudge
        turned = lambda d: self._dir != 0.0 and d != self._dir
        # Far below anything good we have seen here: be bold, not careful.
        grow = 2.0 if (peak_lifted and resp < 0.5 * peak[1]) else self.STEP_GROW
        low = (peak_lifted and resp < 0.5 * peak[1]) or not lifted

        hump_sig = (fit is not None and fit["b2"] < 0
                    and -fit["b2"] / fit["se2"] > self.FIT_T)
        far_top = None
        if hump_sig:
            top = fit["am"] - fit["b1"] / (2 * fit["b2"])
            lo, hi = fit["span"]
            if lo - self.step_max <= top <= hi + self.step_max:
                self._top, self._top_at = top, self._nudges
            else:
                hump_sig = False        # extrapolated top: not trusted
                far_top = top
        # A top found within the last few answers is still the anchor even
        # when THIS answer's fit could not see the curvature (the dither has
        # shrunk below what the noise lets it resolve).
        fresh_top = (self._top is not None
                     and self._nudges - self._top_at <= self.FIT_ANSWERS)
        if fresh_top:
            # What gets recorded as the lock: the fitted top, and the score
            # the map reads there -- not the map's smoothed argmax.
            self.best_amp = self._top
            self.best_score = self.memory.predict(self.freq, self._top, now)[0]
        slope_sig = (fit is not None and not hump_sig
                     and abs(fit["b1"]) / fit["se1"] > self.FIT_T)
        flat_now = fit is not None and not hump_sig and not slope_sig and not signif
        self._flat_streak = self._flat_streak + 1 if flat_now else 0

        if not lifted and not peak_lifted:
            # Rings. Nothing to climb -- go up, boldly, until something forms.
            if self.current_amp >= self.amp_max - 1e-6:
                # Climbed the whole range and nothing ever lifted off the
                # resting dish. There is no resonance to hold here; holding
                # amp_max on a dish that does not answer is just splashing.
                self.found = True
                self.not_found = True
                self.best_amp = 0.0
                self.current_amp = self._target_amp = 0.0
                if self.verbose:
                    print(f"\n  === RESONANCE NOT FOUND at {self.freq:.1f}Hz "
                          f"(nothing lifted off rest up to amp {self.amp_max:.2f}) "
                          f"— tone off ===\n")
                return
            new_dir, step, why = +1.0, self.step_max, "rings, climbing"
            self._recent = self._recent[-1:]
            self._top = None
        elif (len(self._recent) > 1 and self._lifted(pre)
              and resp < 0.5 * pre and self.current_amp > self._recent[-2][1]):
            # Stepped up and the score halved: over the edge into chaos.
            # Retreat by the step we came up; every second past the edge is
            # splashing.
            new_dir, step, why = -1.0, self._step, "chaos, retreating"
            self._recent = self._recent[-3:]
        elif contradicted or (low and self._flat_streak >= 2
                              and self._step >= self.step_max * 0.5):
            # A low, flat plateau at a wide step: rings or chaos, and the
            # fit cannot tell which. The pattern lives between them, so
            # sweep -- down first (safe), and back up from the floor. The
            # sweep ends the moment an answer changes significantly; the
            # branches above and below take over from there.
            if self.current_amp <= self.amp_lock_min + 1e-6:
                self._sweep_dir = +1.0
            elif self.current_amp >= self.amp_max - 1e-6:
                self._sweep_dir = -1.0
            new_dir, step = self._sweep_dir, self.step_max
            why = (f"{'memory wrong' if contradicted else 'low plateau'}, "
                   f"sweeping {'up' if new_dir > 0 else 'down'}")
            self._top = None
        elif fresh_top:
            # A hump with a known top. The top is the anchor: every nudge
            # goes to one side of it or the other, never a random walk from
            # wherever we happen to stand. The dither shrinks while the
            # curvature is still visible at this size and widens when it is
            # not -- it settles at the smallest step the dish can resolve,
            # found by asking rather than computed. Drift shows up as the
            # top itself moving between fits, and the anchor follows it.
            top = self._top
            if hump_sig:
                step = self._step * 0.8
                why = f"on hump top {top:.4f}, dither ±{step:.3f} (drift {fit['b3']:+.4f}/s)"
            else:
                step = self._step * 1.25
                why = f"top {top:.4f} known, curvature not visible at ±{self._step:.3f}: widening"
            step = max(self.step_min, min(self.step_max * 0.5, step))
            # Cycle left, right, CENTRE. Without the centre the two flanks
            # look like a flat line to the fit -- the hump is only visible
            # against the height of its own top.
            self._cycle = (self._cycle + 1) % 3
            side = (-1.0, 1.0, 0.0)[self._cycle]
            target = top + side * step
            new_dir = 1.0 if target > self.current_amp else (-1.0 if target < self.current_amp else self._dir or 1.0)
        elif slope_sig:
            # A real slope, drift removed, and no top in sight yet. Follow
            # it; a turn means we are straddling the top, so close in. On a
            # pattern the step stays moderate -- a bold step from a standing
            # wave is how you end up in the splash.
            new_dir = 1.0 if fit["b1"] > 0 else -1.0
            step = self._step * (self.STEP_SHRINK if turned(new_dir) else grow)
            if lifted:
                step = min(step, self.step_max * 0.5)
            why = f"slope {fit['b1']:+.2f}±{fit['se1']:.2f} drift {fit['b3']:+.4f}/s"
        elif far_top is not None:
            new_dir = 1.0 if far_top > self.current_amp else -1.0
            step = self.step_max * 0.5
            why = f"hump top {far_top:.4f} beyond samples, heading there"
        elif abs(g_map) * self._step > self.SIGNIF * self._noise:
            new_dir = 1.0 if g_map > 0 else -1.0
            step = self._step * (self.STEP_SHRINK if turned(new_dir) else grow)
            why = "map slope"
        elif signif:
            new_dir = new_dir if delta > 0 else -new_dir
            step = self._step * (grow if delta > 0 else self.STEP_SHRINK)
            why = "delta"
        elif fit is not None:
            # Neither slope nor curvature is real and no top is known.
            # Either the step is too small to feel anything (widen -- the
            # step lives at the edge of what the dish can distinguish, never
            # below it), or we are already bouncing between two flanks at
            # full step and the fit has only two amplitudes to look at
            # (halve, so the next answer is a third point).
            if self._step < self.step_max * 0.999:
                new_dir, step = -(self._dir or 1.0), self._step * 1.5
                why = f"flat ±{self._step:.3f}, widening"
            else:
                new_dir, step = -(self._dir or 1.0), self._step * 0.5
                why = "flat at full step, straddling -- halving"

        self._step = max(self.step_min, min(self.step_max, step))
        if target is None:
            target = self.current_amp + new_dir * self._step

        # ── am I on the peak? ──
        # A real pattern with a top the fit can still see, for a few answers
        # in a row. Reported, not acted on: the loop continues.
        near = lifted and fresh_top and why.startswith(("on hump", "top "))
        self._peak_streak = self._peak_streak + 1 if near else 0
        was = self.on_peak
        self.on_peak = self._peak_streak >= 3
        if self.on_peak and not was and self.verbose:
            print(f"\n  === ON PEAK: amp={self._top:.4f} "
                  f"(map best {self.best_amp:.4f}, score {self.best_score:.4f})"
                  f" — holding and tracking ===\n")

        if self.verbose:
            print(f"  [NUDGE {self._nudges:3d}] amp={self.current_amp:.4f} -> "
                  f"score={resp:.4f} ({delta:+.4f}) after {waited:.1f}s  "
                  f"noise={self._noise:.3f}  "
                  f"next {target - self.current_amp:+.4f}  [{why}]"
                  f"{'  ON PEAK' if self.on_peak else ''}")

        self._dir = new_dir
        self._pre_score = resp
        self._apply(target, now)


# ──────────────────────────────────────────────────────────────────────────────
#  The learner
# ──────────────────────────────────────────────────────────────────────────────
#
# `NudgeController` above decides every nudge with rules I wrote after reading
# traces. `NeuralNudger` replaces that decision tree with a small network that
# decides the nudge and updates its own weights from what the water did.
#
#   state   : the recent trajectory -- last nudges, last score changes, where
#             the score sits relative to the resting dish and the best seen,
#             what the map remembers here. Scale-free, so the same weights
#             mean the same thing at a 0.4-score resonance and a 3.0 one.
#   action  : the nudge, drawn from a Gaussian whose mean the network outputs
#             and whose width it also learns (wide = exploring, narrow =
#             holding). The width has a floor: it never stops moving.
#   reward  : the score itself, each answer -- be high, stay high. Credit is
#             the discounted return over the next few answers, so a climb in
#             the rings is credited for the hump it reaches, and an overshoot
#             is charged for the collapse that follows. (Rewarding only the
#             CHANGE in score teaches "reverse every step": that is rewarded
#             on the top and never punished in the rings.)
#   update  : REINFORCE with a running baseline, one gradient step per answer
#             once its return is in, real backprop through the network. No
#             surrogate: the gradient of the return with respect to the action
#             comes from what actually happened, not from a model of the dish.
#
# The weights persist across sessions. They ARE the compressed history -- but
# compressed from live answers only, never from replayed transitions.
#
# What stays hand-written is the body, not the mind: the drive slews, a
# collapse after an up-nudge forces a retreat, climbing the whole range with
# nothing forming gives up, memory chooses where to start. Reflexes.

class NudgePolicy:
    """Gaussian policy over the nudge: mean = step_max * tanh(u(x)),
    u = w_lin.x + w2.tanh(W1 x + b1) + b, log-sigma a free parameter.
    Linear part learns fast and carries two initial reflexes (climb while
    nothing has formed; keep going when the last nudge helped); the hidden
    part is there for whatever the water turns out to reward beyond that."""

    N_IN = 16
    N_HID = 12
    # Inputs that barely change with the state (the score level, how sure
    # home is, how noisy the score is) must not be LINEAR inputs: a linear
    # weight on a near-constant is just a bias, and on the rig those three
    # learned a standing +0.3 "go up" that held the drive above the good
    # range. They still feed the hidden layer, where they can modulate.
    LIN_MASK = np.array([i not in (1, 10, 11) for i in range(16)], dtype=float)

    HIDDEN_LR_SCALE = 0.03    # the hidden layer refines slowly; the linear
                              # part carries the behaviour and learns fast
    PRIOR_PULL = 0.003        # per-update pull toward the birth weights
    BIAS_PULL = 0.03          # the bias and hidden layer are pulled harder:
                              # on the rig they learned "never move" and
                              # cancelled the edge reflexes -- a global
                              # habit must not override a local reason

    def __init__(self, step_max, path=None, lr=0.02, seed=0):
        self.step_max = float(step_max)
        self.path = path
        self.lr = float(lr)
        rng = np.random.default_rng(seed)
        self.p = {
            "w_lin": np.zeros(self.N_IN),
            "W1": rng.normal(0, 0.1, (self.N_HID, self.N_IN)),
            "b1": np.zeros(self.N_HID),
            "w2": np.zeros(self.N_HID),
            "b": np.zeros(1),
            "log_sig": np.array([math.log(0.5)]),   # sigma as a fraction of step_max
        }
        # Two reflexes to be born with (both are ordinary weights and will be
        # learned away if the water disagrees):
        self.p["w_lin"][0] = 1.0    # x0 = nothing formed, nowhere known -> climb
        self.p["w_lin"][6] = 1.0    # x6 = a1 * d1  -> keep going if the last nudge helped
        self.p["w_lin"][9] = 1.5    # x9 = toward where memory says the best was
        # The physics rule, as reflexes: too loud and the shape starts moving
        # (recurrence drops) -> back off; too quiet and it loses definition
        # (activity drops) -> push up. Both are ordinary weights.
        self.p["w_lin"][14] = -0.7  # x14 = moving (drift above its usual)  -> down
        self.p["w_lin"][15] = +1.0  # x15 = 1 - activity_n  (no definition) -> up
        self.p["w_lin"] *= self.LIN_MASK
        # Birth values. Every update also pulls the weights gently back
        # toward these, so a lesson persists only while the water keeps
        # teaching it -- a run of noisy updates cannot slowly walk the
        # policy somewhere the dish never asked it to go.
        self.p0 = {k: v.copy() for k, v in self.p.items()}
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}   # Adam
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0
        self.r_mean, self.r_var = 0.0, 1.0    # running reward stats (baseline)
        self.updates = 0
        if path:
            self.load()

    SIG_FLOOR = 0.08          # never narrower than this fraction of step_max

    def _forward(self, x):
        h = np.tanh(self.p["W1"] @ x + self.p["b1"])
        u = float(self.p["w_lin"] @ x + self.p["w2"] @ h + self.p["b"][0])
        mean = self.step_max * math.tanh(u)
        sig = self.step_max * max(self.SIG_FLOOR, math.exp(float(self.p["log_sig"][0])))
        return mean, sig, h, u

    PROBE_EVERY = 8           # every Nth answer is a deliberate look around
    PROBE_SIGMA = 0.6         # ... this wide (fraction of step_max)

    def act(self, x, rng, probe=False):
        """Draw the nudge. Normally from the policy's own (narrow) Gaussian;
        on a probe, from a wide one -- the way a hand on the knob holds, then
        every so often tries a bit higher or lower and comes back if it was
        worse. The update uses whichever sigma was actually drawn from."""
        mean, sig, _h, _u = self._forward(x)
        if probe:
            sig = self.step_max * self.PROBE_SIGMA
        a = float(rng.normal(mean, sig))
        return max(-self.step_max, min(self.step_max, a)), mean, sig

    def update(self, x, a, G, g_noise=0.0, sig_used=None):
        """One REINFORCE step: push the log-probability of the nudge that was
        taken up or down by the advantage of its return over the running
        average return. `g_noise` is how much of a return is just score
        jitter: returns on that scale get small advantages, so holding still
        on a noisy peak does not slowly randomise the weights."""
        self.r_mean = 0.9 * self.r_mean + 0.1 * G
        self.r_var = 0.9 * self.r_var + 0.1 * (G - self.r_mean) ** 2
        adv = (G - self.r_mean) / max(math.sqrt(self.r_var), g_noise, 1e-6)
        adv = max(-3.0, min(3.0, adv))

        mean, sig, h, u = self._forward(x)
        if sig_used is not None:
            sig = sig_used                # a probe was drawn from a wider one
        z = (a - mean) / sig
        # d logpi / d mean, then back through mean = step_max * tanh(u)
        d_mean = z / sig
        d_u = d_mean * self.step_max * (1.0 - math.tanh(u) ** 2)
        g = {
            "w_lin": d_u * x,
            "w2": d_u * h,
            "b": np.array([d_u]),
            "b1": d_u * self.p["w2"] * (1.0 - h ** 2),
        }
        g["W1"] = np.outer(g["b1"], x)
        # d logpi / d log_sigma  (only when sigma is above its floor)
        if math.exp(float(self.p["log_sig"][0])) > self.SIG_FLOOR:
            g["log_sig"] = np.array([z * z - 1.0])
        else:
            g["log_sig"] = np.array([max(0.0, z * z - 1.0)])   # may only widen
        # Ascend adv * grad(logpi) with Adam
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k, gk in g.items():
            gk = adv * gk
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * gk * gk
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            lr = self.lr * (self.HIDDEN_LR_SCALE if k in ("W1", "b1", "w2") else 1.0)
            self.p[k] = self.p[k] + lr * mh / (np.sqrt(vh) + eps)
            if k != "log_sig":
                pull = self.BIAS_PULL if k in ("b", "W1", "b1", "w2") else self.PRIOR_PULL
                self.p[k] -= pull * (self.p[k] - self.p0[k])
        self.p["w_lin"] *= self.LIN_MASK
        self.p["log_sig"][0] = min(self.p["log_sig"][0], 0.0)   # sigma <= step_max
        self.updates += 1
        if self.path:
            self.save()
        return adv

    # ── persistence: the weights are the compressed history ──
    def save(self):
        if not self.path:
            return
        try:
            np.savez(self.path, t=self.t, updates=self.updates,
                     r_mean=self.r_mean, r_var=self.r_var,
                     **{"p_" + k: v for k, v in self.p.items()},
                     **{"m_" + k: v for k, v in self.m.items()},
                     **{"v_" + k: v for k, v in self.v.items()})
        except Exception as e:
            print(f"[NudgePolicy] save failed ({e})")

    def load(self):
        try:
            d = np.load(self.path)
        except FileNotFoundError:
            return
        except Exception as e:
            print(f"[NudgePolicy] load failed ({e})"); return
        try:
            if d["p_w_lin"].shape != self.p["w_lin"].shape:
                print(f"[NudgePolicy] {self.path} has {d['p_w_lin'].shape[0]} inputs, "
                      f"this build has {self.N_IN}; starting fresh")
                return
            for k in self.p:
                self.p[k] = d["p_" + k]; self.m[k] = d["m_" + k]; self.v[k] = d["v_" + k]
            self.p["w_lin"] *= self.LIN_MASK
            self.t = int(d["t"]); self.updates = int(d["updates"])
            self.r_mean = float(d["r_mean"]); self.r_var = float(d["r_var"])
            print(f"[NudgePolicy] loaded weights after {self.updates} updates "
                  f"from {self.path}")
        except Exception as e:
            print(f"[NudgePolicy] weights unreadable ({e}); starting fresh")


class Codex:
    """One number per frequency: where the water has fed the learner.

    A food-weighted running average: every answer pulls the number toward
    its amplitude in proportion to its food, against a MASS of food already
    folded in (rings and a moving shape weigh almost nothing). The first
    fed answer sets the number outright; after that it averages; the mass
    is capped, so the memory never gets longer than a few full meals'
    worth of answers and the number can still move when the water does.
    With it, a SPREAD -- how scattered the fed answers have been around
    the number -- and a FOOD level. Fixed size, no history: an answer is
    folded in and forgotten.

    The learner holds the number once the spread has collapsed, and doubts
    it -- spread reset, confidence reset, the number kept as a prior --
    when the water stops paying there."""

    MASS_MAX = 8.0              # full meals of memory (about 20 answers at food 0.4)
    FOOD_ALPHA = 0.1
    RECENT = 12                 # fed answers kept to ask "do the recent ones agree?"

    def __init__(self, path=None):
        self.path = path
        self.d = {}
        if path:
            try:
                with open(path) as fh:
                    self.d = json.load(fh)
            except Exception:
                self.d = {}

    @staticmethod
    def key(freq):
        return f"{float(freq):.1f}"

    def get(self, freq):
        return self.d.get(self.key(freq))

    def update(self, freq, amp, food, spread0=0.06):
        food = max(0.0, min(1.0, float(food)))
        e = self.d.get(self.key(freq))
        if e is None:
            e = {"amp": float(amp), "spread": float(spread0), "food": food,
                 "n": 0, "fed": 0, "mass": 0.0, "recent": []}
            self.d[self.key(freq)] = e
        e["mass"] = min(self.MASS_MAX, e.get("mass", 0.0) + food)
        w = food / e["mass"] if e["mass"] > 1e-9 else 0.0
        e["amp"] += w * (float(amp) - e["amp"])
        e["spread"] += w * (abs(float(amp) - e["amp"]) - e["spread"])
        e["food"] += max(self.FOOD_ALPHA, w) * (food - e["food"])
        e["n"] += 1
        if food >= 0.25:
            e["fed"] += 1
            # The last few fed answers, so "agreement" can be asked of the
            # recent evidence against the long-run number. Bounded.
            e.setdefault("recent", []).append([round(float(amp), 4), round(food, 3)])
            e["recent"] = e["recent"][-self.RECENT:]
        self.save()
        return e

    def recent_centre(self, freq):
        """Food-weighted centre of the last few fed answers, or None."""
        e = self.d.get(self.key(freq))
        r = (e or {}).get("recent") or []
        if len(r) < self.RECENT:
            return None
        a = np.array([x[0] for x in r]); f = np.array([x[1] for x in r])
        return float((a * f).sum() / max(f.sum(), 1e-9))

    def doubt(self, freq, spread0=0.06):
        """The water contradicted the number: keep it as a prior, forget
        how sure we were."""
        e = self.d.get(self.key(freq))
        if e is not None:
            e["spread"] = float(spread0)
            e["fed"] = 0
            e["food"] = 0.0
            e["mass"] = 0.0
            e["recent"] = []
            self.save()

    def save(self):
        if not self.path:
            return
        try:
            tmp = self.path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(self.d, fh, indent=1)
            os.replace(tmp, self.path)
        except Exception:
            pass


def _pava(y, w, increasing=True):
    """Isotonic regression (pool adjacent violators): the closest monotone
    curve to `y` under weights `w`."""
    if not increasing:
        return -_pava(-np.asarray(y, dtype=float), w, True)
    blocks = []
    for yi, wi in zip(np.asarray(y, dtype=float), np.asarray(w, dtype=float)):
        blocks.append([float(yi), float(wi), 1])
        while len(blocks) >= 2 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, c2 = blocks.pop(); v1, w1, c1 = blocks.pop()
            wt = w1 + w2
            blocks.append([(v1 * w1 + v2 * w2) / wt if wt > 0 else 0.5 * (v1 + v2), wt, c1 + c2])
    out = []
    for v, _w, c in blocks:
        out += [v] * c
    return np.array(out)


class DishMap:
    """The map of the dish at one frequency: what the food was at each
    amplitude, refined by every answer. THIS is what gets smarter step by
    step -- the estimate at every bin improves with each visit -- and the
    drive is chosen from the map, not from a reflex to the last reading.

    Per bin (0.0025 of amplitude): visits, a running mean of the food, the
    WORST of the last five visits, and the same for definition and
    stillness separately, plus crispness and what the last visit saw
    (rings / formed / moving). A place is valued 0.3 mean + 0.7 worst:
    "stable" means it keeps paying, so a ghost that pays a full meal twice
    and collapses the third time is worth a third of a place that pays
    0.6 every time. Between the bins, two monotone curves are fitted from
    the visited ones every answer -- definition non-decreasing with
    amplitude, stillness non-increasing once formed -- and imply a worth
    at every amplitude; unvisited bins near the known take that inference
    plus a small bonus, so the map explores outward from what it knows;
    anything above a moving bin or below a rings bin is worth nothing and
    never chosen. The best food this frequency has ever measured is kept
    as its goal, with where it was.

    Persisted per frequency (and blended from neighbouring frequencies
    for one not yet visited). Reloaded bins are hypotheses, not
    measurements: worth halved, at most one visit's confidence, and left
    out of the curve fits -- they choose where to start and break ties,
    and the first fresh answer at a bin overrides them."""

    BIN = 0.0025
    LAST = 5
    WORST_W = 0.7             # worth = 0.3 mean + 0.7 worst-of-last-five: stable means it keeps paying
    REACH_BINS = 4            # how far past its best measured place it may look (0.01 of amp)
    SURE_ANSWERS = 2          # answers at a place before it can rule out what lies past it
    CONFIRM_ANSWERS = 3       # answers at a place before the green line may go there
    CONFIRM_WORTH = 0.25      # and how much they must have paid (as best_known asks)
    ALPHA_MIN = 0.15          # the mean never remembers more than ~7 visits
    BONUS = 0.15              # the pull of an unvisited bin beside a visited one
    NEAR = 16                 # bins (0.04): how far the map will reach into the unknown
    SIGMA = 4.0               # bins (0.01): how far a visit's value is borrowed

    def __init__(self, amp_min, amp_max, saved=None):
        n = max(2, int(round((amp_max - amp_min) / self.BIN)) + 1)
        self.amps = amp_min + self.BIN * np.arange(n)
        self.n = np.zeros(n)
        self.mean = np.zeros(n)
        self.worst = np.zeros(n)
        self.last = [[] for _ in range(n)]
        self.kind = np.zeros(n, dtype=int)   # 0 unknown, 1 rings, 2 formed, 3 moving (last visit)
        self.fresh = np.zeros(n, dtype=bool)  # measured THIS session (reloaded bins are only hypotheses)
        self.fresh_n = np.zeros(n, dtype=int)  # answers THIS session
        self._confirmed = None                 # the bin the green line is on
        self.avoid = np.zeros(n, dtype=bool)  # where the physics says not to go (set by value())
        self.seen_at = np.zeros(n, dtype=int)  # which answer last visited each bin (this session)
        self._answers = 0
        self.ceiling = False                   # the learner has hit the ceiling: the top bin is off limits
        # The goal: the best this frequency has ever measured -- maximum
        # detail AND minimum motion, as the one worth number -- with where
        # it was. The reference the map judges "now" against.
        self.goal = None                       # {"amp", "worth", "still", "crisp", "fresh"}
        # The two physics curves, remembered separately so they can be
        # FITTED: definition and stillness (mean and worst-of-last-five)
        # and crispness, per bin.
        self.dmean = np.zeros(n); self.dworst = np.zeros(n); self.dlast = [[] for _ in range(n)]
        self.smean = np.zeros(n); self.sworst = np.zeros(n); self.slast = [[] for _ in range(n)]
        self.cmean = np.zeros(n)
        if saved:
            try:
                # Remembered = a hypothesis, not a measurement: worth halved,
                # one visit's confidence, so the first fresh answer at a bin
                # overrides it. (Stale bins once outranked fresh ones and
                # the map chased old numbers up and down the range.)
                sa = np.asarray(saved["amps"], dtype=float)
                n_saved = np.interp(self.amps, sa, np.asarray(saved["n"], dtype=float), left=0, right=0)
                self.n = np.minimum(1.0, n_saved)
                self.n[n_saved < 0.5] = 0.0
                self.mean = 0.5 * np.interp(self.amps, sa, np.asarray(saved["mean"], dtype=float), left=0, right=0)
                self.worst = 0.5 * np.interp(self.amps, sa, np.asarray(saved["worst"], dtype=float), left=0, right=0)
                if "kind" in saved:
                    self.kind = np.rint(np.interp(self.amps, sa, np.asarray(saved["kind"], dtype=float), left=0, right=0)).astype(int)
                for key in ("dmean", "dworst", "smean", "sworst", "cmean"):
                    if key in saved:
                        setattr(self, key, np.interp(self.amps, sa, np.asarray(saved[key], dtype=float), left=0, right=0))
                if isinstance(saved.get("goal"), dict):
                    self.goal = dict(saved["goal"]); self.goal["fresh"] = False
            except Exception:
                pass

    def idx(self, amp):
        return int(min(len(self.amps) - 1, max(0, round((amp - self.amps[0]) / self.BIN))))

    def update(self, amp, food, gone=False, moving=False,
               definition=None, stillness=None, crisp=None):
        """Fold one answer in. `gone` = no pattern here; `moving` = a
        pattern, but not still. Where the map EXPECTED food (worth >= 0.4)
        and got a contradiction, the dish has changed, and the edges are
        monotone: rings here means the onset rose, so everything below is
        doubted too; moving here means the chaos edge fell, so everything
        above is. Doubt halves a bin's memory, and the map moves on at
        once instead of re-learning stale bins one by one."""
        k = self.idx(amp)
        food = max(0.0, min(1.0, float(food)))
        self.kind[k] = 1 if gone else (3 if moving else 2)
        self.fresh[k] = True
        self.fresh_n[k] += 1
        self._answers += 1
        self.seen_at[k] = self._answers
        expected = (1.0 - self.WORST_W) * self.mean[k] + self.WORST_W * self.worst[k] \
            if self.n[k] > 0 else 0.0
        self.n[k] += 1.0
        alpha = max(self.ALPHA_MIN, 1.0 / self.n[k])
        self.mean[k] += alpha * (food - self.mean[k])
        self.last[k] = (self.last[k] + [food])[-self.LAST:]
        self.worst[k] = min(self.last[k]) if self.last[k] else food
        if definition is not None:
            d = max(0.0, min(1.0, float(definition)))
            self.dmean[k] += alpha * (d - self.dmean[k])
            self.dlast[k] = (self.dlast[k] + [d])[-self.LAST:]
            self.dworst[k] = min(self.dlast[k])
        if stillness is not None:
            st = max(0.0, min(1.0, float(stillness)))
            self.smean[k] += alpha * (st - self.smean[k])
            self.slast[k] = (self.slast[k] + [st])[-self.LAST:]
            self.sworst[k] = min(self.slast[k])
        if crisp is not None:
            self.cmean[k] += alpha * (max(0.0, min(1.0, float(crisp))) - self.cmean[k])
        if self.goal is None or food > self.goal["worth"]:
            self.goal = {"amp": float(self.amps[k]), "worth": food,
                         "still": float(stillness) if stillness is not None else 0.0,
                         "crisp": float(crisp) if crisp is not None else 0.0, "fresh": True}
        if expected >= 0.4 and (gone or moving):
            # Monotone edges: rings here means rings everywhere below;
            # moving here means moving everywhere above.
            lo = 0 if gone else max(0, k - 1)
            hi = min(len(self.amps), k + 2) if gone else len(self.amps)
            self.mean[lo:hi] *= 0.5
            self.worst[lo:hi] = 0.0        # nothing there is trusted until re-tasted
            for j in range(lo, hi):
                self.last[j] = []
            self.last[k] = [food]
            if gone:
                self.dmean[lo:hi] *= 0.5; self.dworst[lo:hi] = 0.0
            else:
                self.smean[lo:hi] *= 0.5; self.sworst[lo:hi] = 0.0
        return k

    FORMED = (0.6, 0.9)

    def curves(self):
        """The two physics curves fitted over ALL amplitudes from the bins
        visited so far, plus crispness, and the worth they imply:
          definition  non-decreasing with amplitude (isotonic fit),
          stillness   non-increasing once formed (isotonic fit on formed
                      bins; to the left it can only be higher, so the
                      unknown side is optimistic),
          crispness   interpolated.
        Each fit uses the pessimistic per-bin value (0.3 mean + 0.7
        worst), weighted by visits. Returns (dfit, sfit, cfit, inferred),
        or None before anything is visited."""
        seen = self.fresh
        if not seen.any():
            return None
        idx = np.arange(len(self.amps))
        ks = idx[seen]
        w = np.minimum(self.n[ks], 5.0)
        dp = (1.0 - self.WORST_W) * self.dmean[ks] + self.WORST_W * self.dworst[ks]
        dfk = _pava(dp, w, increasing=True)
        # Non-decreasing: below the first visited bin it can only be lower
        # (pessimistic), above the last it can only be higher (optimistic:
        # rings at 0.37 say nothing bad about 0.42).
        dfit = np.interp(idx, ks, dfk, left=0.5 * dfk[0], right=0.5 * (dfk[-1] + 1.0))
        lo, hi = self.FORMED
        gate = np.clip((dfit - lo) / (hi - lo), 0.0, 1.0)
        formed = ks[dfk >= lo]
        if formed.size:
            sp = (1.0 - self.WORST_W) * self.smean[formed] + self.WORST_W * self.sworst[formed]
            sfk = _pava(sp, np.minimum(self.n[formed], 5.0), increasing=False)
            sfit = np.interp(idx, formed, sfk, left=0.5 * (sfk[0] + 1.0), right=sfk[-1])
        else:
            sfit = np.full(len(idx), 0.5)
        cfk = self.cmean[ks]
        cfit = np.interp(idx, ks, cfk, left=0.5 * cfk[0], right=cfk[-1])
        inferred = gate * (0.4 + 0.6 * cfit) * sfit
        return dfit, sfit, cfit, inferred

    def value(self):
        """Worth of every bin. Visited: half what was measured there, half
        what the fitted curves imply (plus a fading bonus while it has
        few visits). Unvisited near the known: the inference, plus the
        bonus. Far from anything visited: the inference, discounted."""
        # Memory may say where to start; it never outranks what the water
        # says now. Only bins measured this session count as seen; a
        # reloaded bin is valued like an unvisited one -- by the fitted
        # curves and a fading bonus -- and the monotone rule applies to it.
        seen = self.fresh
        v = np.full(len(self.amps), -1.0)
        if not seen.any():
            # Nothing measured yet: the remembered worth, halved, is all
            # there is (it chooses the start; the first answers replace it).
            known = self.n > 0
            base = (1.0 - self.WORST_W) * self.mean + self.WORST_W * self.worst
            v[known] = 0.5 * base[known]
            return v
        cur = self.curves()
        inferred = cur[3] if cur is not None else np.zeros(len(self.amps))
        base = (1.0 - self.WORST_W) * self.mean + self.WORST_W * self.worst
        v[seen] = 0.5 * base[seen] + 0.5 * inferred[seen]
        v[~seen] = 0.5 * inferred[~seen]
        idx = np.arange(len(self.amps))
        sk = idx[seen]
        self.avoid = np.zeros(len(self.amps), dtype=bool)
        if self.ceiling:
            v[-1] = 0.0; self.avoid[-1] = True
        for k in idx[~seen]:
            # The edges are monotone, at ANY distance: above a bin that was
            # MOVING it is moving; below a bin that was RINGS it is rings.
            # Not worth exploring, and shown as such. (Applied only nearby,
            # the far ceiling kept a sliver of inferred worth that beat a
            # dish reading zero everywhere, and it climbed to it.)
            below = sk[sk < k]; above = sk[sk > k]
            if below.size and self.kind[below.max()] == 3:
                v[k] = 0.0; self.avoid[k] = True; continue
            if above.size and self.kind[above.min()] == 1:
                v[k] = 0.0; self.avoid[k] = True; continue
            d = np.abs(sk - k)
            near = d <= self.NEAR
            if not near.any():
                continue
            w = np.exp(-0.5 * (d[near] / self.SIGMA) ** 2)
            # The pull of the unknown fades as its neighbourhood gets
            # measured: beside well-visited bins there is little left to
            # learn, and the measured best must not lose to a guess.
            fed = (self.mean[sk[near]] >= 0.25).astype(float)
            n_local = float((w * fed * self.n[sk[near]]).sum() / w.sum())
            v[k] = float(inferred[k]) + self.BONUS / (1.0 + n_local)
        # The same edge for VISITED bins: above a bin that read moving more
        # recently than this one was tasted, this one is moving too, whatever
        # it paid before. (Applied only to the unvisited, a dish worth ~0
        # everywhere kept a 0.02 just beside the splash as its best and
        # climbed back into it, answer after answer.)
        for i, k in enumerate(sk):
            if i > 0:
                j = sk[i - 1]
                if self.kind[j] == 3 and self.seen_at[j] > self.seen_at[k]:
                    v[k] = 0.0; self.avoid[k] = True
        return v

    MARGIN = 0.05             # a new best must beat the current one by this much

    def target(self, current=None):
        """The bin to be at, and its worth. The current best keeps its
        place unless another bin beats it by a clear margin -- a
        difference the map cannot resolve is not a reason to move. Ties
        break upward: the pattern lives above the rings -- but a walled bin
        is never chosen, and when nothing it may choose pays at all it
        stays (or steps back below a moving place) instead of breaking the
        tie toward an end of the range.

        Once something it measured this visit has paid, it works outward from
        that: places it has really tried, or the next few bins beside the best
        of them. An untried place far off is only a guess from the fits, and a
        guess outbidding a measured result is what sent it from a still pattern
        at 0.107 to 0.207 and back, over and over."""
        v = self.value()
        # A walled bin is never a candidate. value() prices it at 0.0, the
        # same as a place that merely pays nothing, and on a dish that paid
        # nothing anywhere (2026-10-10, 55.4 Hz, every stillness flow-zeroed)
        # the walled ceiling tied everything and won the upward tie-break:
        # "best 1.000 worth 0.00", and the drive climbed into the splash.
        v = np.where(self.avoid, -1.0, v)
        # Only what is paying NOW counts: its latest answers still fed it. A dish
        # that was refilled or has drifted must let go of a best that went dead,
        # or it sits in the rings beside it.
        tried = self.fresh & (self.n > 0) & (self.kind == 2) & (self.worst > 0.0)
        if tried.any():
            champion = int(np.argmax(np.where(tried, v, -1.0)))
            near = np.abs(np.arange(len(v)) - champion) <= self.REACH_BINS
            v = np.where(self.fresh & (self.n > 0) | near, v, -1.0)
        # What it has learned this visit is not to be tried again: louder than
        # a place that moved keeps moving, and quieter than a place with no
        # pattern stays below the threshold. Twice, so one bad reading cannot
        # wall anything off. The place itself may still be re-tested.
        idx = np.arange(len(v))
        sure = self.fresh_n >= self.SURE_ANSWERS
        moved = np.flatnonzero(sure & (self.kind == 3))
        if moved.size:
            v = np.where(idx > moved.min(), -1.0, v)
        empty = np.flatnonzero(sure & (self.kind == 1))
        if empty.size:
            v = np.where(idx < empty.max(), -1.0, v)
        # Ties break upward (the pattern lives above the rings) -- unless
        # the current place is moving, when they break downward.
        lean = 1e-4 * np.arange(len(v))
        kc = self.idx(current) if current is not None else None
        moving_here = kc is not None and self.kind[kc] == 3
        if moving_here:
            lean = -lean
            # Too loud and the shape moves: back off. While the place it is
            # at reads moving, the next place is below it, never above.
            below = np.arange(len(v)) < kc
            if below.any():
                v = np.where(below, v, -1.0)
        if kc is not None and v.max() <= 0.0:
            # Nothing pays anywhere it may go. A tie-break then means the
            # ends of the range -- the ceiling (upward) or the floor (off a
            # moving place) -- so do not break it: stay, or, off a moving or
            # walled place, step back to the nearest calmer place below that
            # this session has measured.
            if moving_here or self.avoid[kc]:
                calm = np.flatnonzero(self.fresh[:kc] & (self.kind[:kc] != 3) & ~self.avoid[:kc])
                kc = int(calm.max()) if calm.size else max(0, kc - 1)
            return float(self.amps[kc]), 0.0, kc
        k = int(np.argmax(v + lean))
        if current is not None and not moving_here:
            kc = self.idx(current)
            # A formed best keeps its place unless beaten by a quarter of
            # its worth (or 0.02): noise cannot flip it. Rings get no
            # protection at all.
            margin = max(0.002, 0.25 * float(v[kc]))
            if v[kc] >= v[k] - margin and self.kind[kc] != 1 and v[kc] > 0.0:
                k = kc
        return float(self.amps[k]), float(v[k]), k

    def confirmed_best(self):
        """What the green line shows: (amp, worth) of the place that has PROVED
        itself by measurement this visit, or None. Where the map is searching
        next is a different question, and an estimate never appears here. The
        place it has keeps it until it stops paying or is clearly beaten."""
        worth = (1.0 - self.WORST_W) * self.mean + self.WORST_W * self.worst
        ok = (self.fresh_n >= self.CONFIRM_ANSWERS) & (self.kind == 2) & (worth >= self.CONFIRM_WORTH)
        if not ok.any():
            self._confirmed = None
            return None
        k = int(np.argmax(np.where(ok, worth, -1.0)))
        c = self._confirmed
        if c is not None and ok[c] and worth[k] <= 1.25 * worth[c]:
            k = c
        self._confirmed = k
        return float(self.amps[k]), float(worth[k])

    def best_known(self, min_visits=1, min_value=0.25):
        """The best VISITED bin, if it is worth anything -- where to start
        the next visit."""
        v = (1.0 - self.WORST_W) * self.mean + self.WORST_W * self.worst
        ok = (self.n >= min_visits) & (v >= min_value)
        if not ok.any():
            return None
        k = int(np.argmax(np.where(ok, v, -1.0)))
        return float(self.amps[k]), float(v[k]), float(self.n[k])

    @staticmethod
    def prior_from_store(store, freq, amps, sigma_f=8.0, reach=15.0):
        """A saved-map dict for `freq` blended from the store's maps at
        nearby frequencies, weighted by frequency distance. The shape --
        rings, then formed, then moving -- transfers between neighbours
        even where the exact amplitudes shift, so every frequency visited
        makes the next one start smarter. The exact frequency, if saved,
        carries full weight; neighbours fade with distance."""
        picks = []
        for key, e in (store or {}).items():
            try:
                f = float(key)
            except ValueError:
                continue
            df = abs(f - float(freq))
            if df <= reach and isinstance(e, dict) and "amps" in e:
                picks.append((math.exp(-(df / sigma_f) ** 2), e))
        if not picks:
            return None
        out = {"amps": [float(a) for a in amps]}
        wsum = np.zeros(len(amps))
        acc = {k: np.zeros(len(amps)) for k in ("n", "mean", "worst", "dmean", "dworst", "smean", "sworst", "cmean")}
        kind = np.zeros(len(amps)); kind_w = np.zeros(len(amps))
        for w, e in picks:
            sa = np.asarray(e["amps"], dtype=float)
            n_e = np.interp(amps, sa, np.asarray(e["n"], dtype=float), left=0, right=0)
            has = n_e > 0
            wsum += w * has
            for k in acc:
                if k in e:
                    acc[k] += w * has * np.interp(amps, sa, np.asarray(e[k], dtype=float), left=0, right=0)
            if "kind" in e:
                kk = np.interp(amps, sa, np.asarray(e["kind"], dtype=float), left=0, right=0)
                pick = (w * has) > kind_w
                kind[pick] = kk[pick]; kind_w[pick] = (w * has)[pick]
        safe = np.where(wsum > 0, wsum, 1.0)
        for k in acc:
            out[k] = [float(x) for x in np.where(wsum > 0, acc[k] / safe, 0.0)]
        # confidence: the best neighbour's weight, at most one visit
        out["n"] = [float(x) for x in np.where(wsum > 0, np.minimum(1.0, wsum), 0.0)]
        out["kind"] = [int(round(x)) for x in kind]
        for w, e in picks:
            if w >= 0.999 and isinstance(e.get("goal"), dict):
                out["goal"] = dict(e["goal"])
        return out

    def save_dict(self):
        d = {"amps": [round(float(a), 4) for a in self.amps],
             "kind": [int(x) for x in self.kind],
             "n": [round(float(x), 2) for x in self.n],
             "mean": [round(float(x), 3) for x in self.mean],
             "worst": [round(float(x), 3) for x in self.worst]}
        for key in ("dmean", "dworst", "smean", "sworst", "cmean"):
            d[key] = [round(float(x), 3) for x in getattr(self, key)]
        if self.goal is not None:
            d["goal"] = {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in self.goal.items() if k != "fresh"}
        return d


class NoteDial:
    """One note's effect on one standing wave: how much a second tone at a
    LEVEL (a fraction of the carrier's own amplitude) perturbs the carrier's
    pattern -- the extra motion, in the pattern's own units -- refined by
    every probe. THIS is the dial: ask for an amount and the map says what
    level gives it.

    Per level bin: probes, a running mean of the amount, the last five,
    the definition left while the note sounds, and what the probe saw
    (neutral / perturbs / destroys). A note that erases the pattern is not
    a bigger perturbation, it is past the ceiling, and nothing at or above
    that level is tried again. Amount is fitted non-decreasing in level
    (more note, more wobble) through the origin (no note, no change); the
    level for a target is read off the fit between the probes that bracket
    it and refined by bisection -- the same refinement the amplitude map
    does for the knee, on a new axis.

    Persisted per (carrier, note); reloaded as a hypothesis (one probe's
    confidence) that chooses the first level and nothing else."""

    BIN = 0.02
    LAST = 5
    ALPHA_MIN = 0.2

    def __init__(self, level_max=1.0, saved=None):
        n = max(2, int(round(level_max / self.BIN)) + 1)
        self.levels = self.BIN * np.arange(n)
        self.level_max = float(level_max)
        self.n = np.zeros(n)
        self.mean = np.zeros(n)
        self.last = [[] for _ in range(n)]
        self.dmean = np.zeros(n)
        self.kind = np.zeros(n, dtype=int)     # 0 unknown, 1 neutral, 2 perturbs, 3 destroys
        self.fresh = np.zeros(n, dtype=bool)
        self.ceiling = float(level_max)         # lowest level that destroyed the pattern
        if saved:
            try:
                sl = np.asarray(saved["levels"], dtype=float)
                n_s = np.interp(self.levels, sl, np.asarray(saved["n"], dtype=float), left=0, right=0)
                self.n = np.minimum(1.0, n_s)
                self.n[n_s < 0.5] = 0.0
                self.mean = np.interp(self.levels, sl, np.asarray(saved["mean"], dtype=float), left=0, right=0)
                self.dmean = np.interp(self.levels, sl, np.asarray(saved["dmean"], dtype=float), left=0, right=0)
                self.kind = np.rint(np.interp(self.levels, sl, np.asarray(saved["kind"], dtype=float), left=0, right=0)).astype(int)
                self.ceiling = min(self.level_max, float(saved.get("ceiling", self.level_max)))
            except Exception:
                pass

    def idx(self, level):
        return int(min(len(self.levels) - 1, max(0, round(float(level) / self.BIN))))

    def update(self, level, amount, definition, destroyed, noise=0.0):
        """Fold one probe in. `amount` = motion above the note-free baseline;
        `destroyed` = the pattern is gone while the note sounds."""
        k = self.idx(level)
        amount = max(0.0, float(amount))
        self.n[k] += 1.0
        self.fresh[k] = True
        alpha = max(self.ALPHA_MIN, 1.0 / self.n[k])
        self.mean[k] += alpha * (amount - self.mean[k])
        self.last[k] = (self.last[k] + [amount])[-self.LAST:]
        self.dmean[k] += alpha * (max(0.0, min(1.0, float(definition))) - self.dmean[k])
        if destroyed:
            self.kind[k] = 3
            self.ceiling = min(self.ceiling, float(self.levels[k]))
        else:
            self.kind[k] = 2 if amount > max(2.0 * float(noise), 0.02) else 1
            if self.levels[k] >= self.ceiling:
                # The pattern survived at a level that once destroyed it:
                # the ceiling was hysteresis, not a wall. Lift it one bin.
                self.ceiling = min(self.level_max, float(self.levels[k]) + self.BIN)
        return k

    def usable(self, remembered=False):
        """Bins a fit may use: fresh probes that kept the pattern -- or,
        with `remembered`, the reloaded hypothesis too (only the first
        level is ever chosen from memory)."""
        seen = self.fresh | (self.n > 0) if remembered else self.fresh
        return seen & (self.kind != 3)

    def fit(self, remembered=False):
        """Amount at every level: isotonic (non-decreasing) through the
        origin, from the fresh probes that kept the pattern. None before
        any."""
        ok = self.usable(remembered)
        if not ok.any():
            return None
        idx = np.arange(len(self.levels))
        ks = np.concatenate([[0], idx[ok]]) if not ok[0] else idx[ok]
        y = np.concatenate([[0.0], self.mean[idx[ok]]]) if not ok[0] else self.mean[ks]
        w = np.concatenate([[5.0], np.minimum(self.n[idx[ok]], 5.0)]) if not ok[0] else np.minimum(self.n[ks], 5.0)
        fk = _pava(y, w, increasing=True)
        return np.interp(idx, ks, fk, left=0.0, right=fk[-1])

    def cap(self):
        """The highest level worth trying: under the ceiling, in range."""
        return max(self.BIN, min(self.level_max, self.ceiling - self.BIN))

    def level_for(self, target, remembered=False):
        """The next level to try for `target`: the bisection step between
        the probes that bracket it on the fit; a doubling above the highest
        probe while everything measured is too little; a halving below the
        lowest while everything is too much. None before any probe."""
        ok = self.usable(remembered)
        if not ok.any():
            return None
        lv = self.levels[ok]; am = self.mean[ok]
        cap = self.cap()
        if not (am >= target).any():
            # Everything measured is too little. Double upward into the
            # unknown; but once a level has destroyed the pattern, bisect
            # between the highest survivor and that wall (creeping one bin
            # under the wall re-destroys the pattern every probe).
            hi = float(lv.max())
            if self.ceiling < self.level_max:
                nxt = 0.5 * (hi + self.ceiling)
            else:
                # The susceptibility so far (amount per level, through the
                # origin) says where the target should be; go there, but
                # never more than a doubling into the unknown.
                a_hi = float(am[lv == hi].max())
                slope = a_hi / hi if hi > 0 else 0.0
                guess = hi + (target - a_hi) / slope if slope > 1e-6 else 2.0 * hi
                nxt = min(2.0 * hi, max(hi + self.BIN, guess))
            nxt = round(min(cap, nxt) / self.BIN) * self.BIN
            return max(hi, nxt)          # == hi: nothing higher is survivable
        if not (am < target).any():
            lo = float(lv.min())
            return max(self.BIN, round(0.5 * lo / self.BIN) * self.BIN)
        f = self.fit(remembered)
        idx = np.arange(len(self.levels))
        cross = int(idx[f >= target][0]) if (f >= target).any() else int(idx[ok][-1])
        # the measured probes straddling the crossing
        below = idx[ok & (idx < cross)]
        above = idx[ok & (idx >= cross)]
        lo_k = int(below.max()) if below.size else 0
        hi_k = int(above.min()) if above.size else cross
        if hi_k - lo_k <= 1:
            # Nothing between them to try: the finer of the two, by the fit.
            k = hi_k if abs(f[hi_k] - target) <= abs(f[lo_k] - target) else lo_k
            return float(self.levels[max(1, k)])
        mid = (lo_k + hi_k) // 2
        return float(min(cap, self.levels[max(1, mid)]))

    def save_dict(self):
        return {"levels": [round(float(x), 3) for x in self.levels],
                "n": [round(float(x), 2) for x in self.n],
                "mean": [round(float(x), 4) for x in self.mean],
                "dmean": [round(float(x), 3) for x in self.dmean],
                "kind": [int(x) for x in self.kind],
                "ceiling": round(float(self.ceiling), 3)}


class NeuralNudger(NudgeController):
    """`NudgeController` with the decision tree replaced by `NudgePolicy`.

    Acts each time the score's averaging window has turned over since the
    last nudge (the instrument's cadence, ~5 s on the rig), gets the raw
    trajectory as input, and learns from the score change it caused."""

    START_BELOW = 0.6               # where a remembered amplitude starts, as a fraction of it
    CLIMB_STEP = 1.08               # each answer on the way up
    CLIMB_PAST = 1.3                # how far past the memory it may look before giving up on it
    GENTLE_FIRST = 0.04             # gentle dial: where an unknown note starts
    GENTLE_STEP = 1.4               # the most one step may multiply the level
    DIAL_PAIRS = 3                  # note on / note off pairs that prove a level
    GENTLE_SAG = 0.2                # definition lost that is worth checking
    FLOWING = 3.0                   # x the silent dish's flow strength: the water is moving
    FEATURES_NONE = 2.0             # x the silent dish's count: no evidence of a pattern yet
    FEATURES_FULL = 2.75            # x the silent dish's count: a pattern (rig: silent 14, formed 38-70)
    pattern_features = None         # strong features now, set by the finder
    silent_features = None          # and on the silent dish
    LIVE_FRAMES = 5                 # frames the bars' live motion is averaged over
    LIVE_FLOW_FRAMES = 12           # frames their live flow verdict looks at
    music_in_water = False          # set by the finder: music playing, nothing tuning it
    _music_settling = False

    def __init__(self, *args, policy_path=None, seed=None, prefs_path=None,
                 codex=None, dish_map_path=None, **kwargs):
        # The codex: one remembered number per frequency (see `Codex`).
        # None = off (the slime mold keeps its own body instead).
        self.codex = codex
        self._hold = None                # holding the codex number, or None
        # The dial (see `NoteDial`): a note's effect on the held standing
        # wave, per (carrier, note). None = no dial in progress.
        self._dial = None
        self.note_dials_path = kwargs.pop("note_dials_path", None)
        # Only this visit's physical results count: nothing carries over from
        # the saved files, or from an earlier frequency in this run.
        self.live_only = bool(kwargs.pop("live_only", False))
        self._dial_store = {}
        if self.note_dials_path:
            try:
                with open(self.note_dials_path) as fh:
                    self._dial_store = json.load(fh)
            except Exception:
                self._dial_store = {}
        # The map of the dish (see `DishMap`): what every answer taught,
        # per amplitude, per frequency. The drive is chosen from it.
        self.dish_map_path = dish_map_path
        self._map_store = {}
        if dish_map_path:
            try:
                with open(dish_map_path) as fh:
                    self._map_store = json.load(fh)
            except Exception:
                self._map_store = {}
        self.dishmap = None
        # The slime mold's network on the water's own topology: which cells
        # stayed and which tubes between them held, over one answer. Its
        # verdict is the stillness when it has a lattice to judge; image
        # activity is only the fallback. See topo_net.py.
        self.topo = TopoNet() if TopoNet is not None else None
        self._topo_last = None
        super().__init__(*args, **kwargs)
        # What "still" and "moving" look like on this rig, as image activity
        # (the reservoir's frame-to-frame change). Positional measures were
        # blind to overdrive here -- the lattice is fixed by the dish, and an
        # overdriven pattern flickers on the same sites rather than moving
        # -- while activity tracks the shimmer the eye sees monotonically.
        # The two marks are taught by the Still / Moving buttons and kept in
        # the prefs; until taught, defaults from this rig's runs.
        self.prefs_path = prefs_path
        self.calib = {"still": 0.12, "moving": 0.28, "taught": False}
        # The marks from the water itself: among answers where the pattern
        # was fully formed, the least shimmer seen is "still" and the most
        # is "moving". The still cymatic is the fully formed pattern at the
        # lowest activity -- just above where it forms -- which is what the
        # eye calls the sweet spot between rings and chaos. No labels.
        self._act_pattern = []
        if prefs_path:
            try:
                with open(prefs_path) as fh:
                    d = json.load(fh)
                if "still_act" in d and "moving_act" in d:
                    self.calib = {"still": float(d["still_act"]),
                                  "moving": float(d["moving_act"]), "taught": True}
                    print(f"[learner] marks from prefs: still {self.calib['still']:.3f} "
                          f"moving {self.calib['moving']:.3f}")
            except Exception:
                pass
        # The learner never drives below the lock floor: a faint ring onset
        # near zero volume is not the pattern (the ramp learned that the hard
        # way), and silence teaches nothing. Its floor is the floor.
        self.amp_min = max(self.amp_min, self.amp_lock_min)
        self.policy = NudgePolicy(self.step_max, path=policy_path)
        self._rng = np.random.default_rng(seed)
        self._hist = []                  # (nudge, delta) pairs, newest last
        self._x = None                   # features the last nudge was chosen on
        self._a = 0.0                    # the last nudge
        self._scale = None               # (unused: rig scale is `self.scale`)
        self._pending = []               # (x, a) awaiting their returns
        self._rewards = []               # score levels, one per answer
        # The teacher: the reservoir detector's (activity, recurrence), fed
        # every frame by the run loop through `sense()`. activity dies when
        # the pattern loses definition (too quiet), recurrence dies when the
        # shape starts moving (too loud). Their product is the reward; the
        # two of them are inputs, so the policy knows WHICH edge it is at.
        self._sense = []                 # (activity, recurrence) since the nudge
        self._drift_hist = []
        self._score_hist = []
        self._travel = []
        self._act_base = None            # activity of the silent dish
        self._act_scale = 0.05           # activity of a good pattern above rest
        self._q_base = 0.0
        self._last_teacher = (0.0, 0.0)
        # What a good pattern scores on this rig. Everything the learner sees
        # is measured against this, so rings (~0.1) and a standing wave (~1)
        # are a full reward apart whatever the resting dish scores. Grows if
        # the water ever beats it; seeded from the map's best.
        self.scale = 1.0
        best = float(self.memory._rows[:, 3].max()) if len(self.memory) else 0.0
        self.scale = max(self.scale, 0.8 * best)
        # Optional prior from the rig profile: freq -> (amp, confidence).
        self.prior = None

    GAMMA = 0.7                          # how far ahead credit reaches
    HORIZON = 5                          # answers a return waits for
    ACTION_COST = 0.15                   # reward charged for a full-size nudge
    # The codex declares when the answers AGREE on the number: the centre of
    # the last dozen fed answers lands within this fraction of a full step
    # of the long-run number, with the frequency still feeding. The number
    # has stopped moving against fresh evidence -- an agreement, not a
    # time. While holding, the drive tastes this far either side of the
    # number; the hold ends when the pattern is gone four answers running
    # (at the low edge of the formed range, where the still pattern lives,
    # the definition flickers on score noise -- two was twitchy on the rig),
    # or the (smoothed) food has fallen to half of what it was when the
    # hold began.
    SETTLE_SPREAD = 0.25
    SETTLE_FED = 8
    SETTLE_FOOD = 0.25
    # The lattice network's stillness (topo_net.py) is measured and logged
    # on every answer; it only JUDGES when this is on (--lattice). Until it
    # has been read against the eye on real water, image activity judges.
    USE_LATTICE = False
    TASTE = 2.0                          # x step_min, either side of the number
    # Formed = a gate on definition, not a proportion: nothing below 0.6,
    # full at 0.9. Food = formed x stillness, so a faint pattern that sits
    # still is worth nothing (it is rings with ambitions), and among fully
    # formed patterns the stillest wins. Without the gate, faint-and-still
    # tied with formed-and-shimmering and the codex drifted into the faint.
    FORMED = (0.6, 0.9)
    # Stillness, in an absolute unit: the dish image's frame-to-frame change
    # as a multiple of the camera's own noise (the quiet dish, measured at
    # the baseline). A still standing wave under steady light changes by
    # about the noise; an overdriven pattern flickers, ten times it; a
    # splash, more. No marks taken from "its usual": the same number means
    # the same thing in any run, under any lighting, at any amplitude.
    # Motion is a FRACTION of the pattern's own contrast that changes per
    # frame (smallest over the lag window): the eye's unit. A steady
    # geometry changes by a few percent however strong it is; cells
    # shifting or breaking up change by a large fraction.
    STILL_X = 0.08            # up to 8% of contrast per frame: still
    MOVING_X = 0.40           # from 40%: moving
    # The floor: the drive where this frequency's formed pattern last died
    # when a motion drop took it into rings -- the bottom of its hysteresis
    # band. 32 Hz, 2026-11-15: the pattern erupted near 0.22, then motion
    # lowering walked it down, formed all the way (definition 0.55-0.66,
    # motion 8-16% against the 8% line, the camera strobing the wave), until
    # it died at 0.183-0.186; six times in five minutes, back to rings each
    # time. Learned on the water, None until the water has shown it.
    _floor_at = None          # (freq, amp)
    _lowered_from = None      # (freq, from amp, to amp) of the last motion drop from a formed pattern
    # The flow check: optical flow over the answer verifies what the
    # topology calls formed. Per-frame motion cannot see a pattern that
    # TRAVELS slowly -- a formed lattice precessing or migrating changes a
    # frame by almost nothing -- so it reads still, and the topology reads
    # defined: a false positive. Summed over the answer, standing motion
    # (the wave oscillating in place, strobed by the camera) points every
    # which way and cancels; travel adds up. Coherence = |summed flow| /
    # summed speed, per patch: shimmer and churn sit near 1/sqrt(frames)
    # (~0.1-0.3 over an answer), travel near 1. Fixed marks in that gap,
    # not the Still/Moving buttons: a splash is moving AND incoherent, so
    # pressing Moving on one would teach the flow that standing is moving.
    FLOW_STANDING = 0.5       # coherence up to here: standing
    FLOW_TRAVEL = 0.75        # from here: travelling
    # ... and it must actually have gone somewhere: net travel over the
    # answer, in pixels of the 96-px dish crop. A strobe-locked pattern
    # looks frozen, and a frozen image's tiny lighting creep is coherent
    # too -- that must not veto the best patterns.
    FLOW_TRAVEL_PX = 2.0
    # ... and it must keep its skeleton. The flow of the pattern's strength
    # is the flow of its skeleton (where the cells are). A standing wave
    # flickers in place: the image jumps every half-cycle, the skeleton
    # stays put. A pattern breaking up into dots reshuffles the skeleton
    # itself. Measured on fakes, in pixels of the 96-px crop per frame:
    # standing 0.06, a frozen pattern creeping 0.04, travelling 0.18
    # (the coherence catches that), dots flaring and dying 1.9. That
    # break-up reads 20–37% frame change, under MOVING_X, so without this
    # the map never marks it moving and never walls off what lies above.
    # Judged only when the frame change says something moved (> STILL_X).
    # NOT JUDGING YET (FLOW_BREAKUP_JUDGES): in the real loop
    # (harness/flow_run_harness.py breakup) a healthy standing lattice under
    # camera noise, strobed through zero contrast, read 0.9–1.7 -- as high as
    # the break-up -- and walling it off pushed the learner into the faint.
    # The panel shows the skeleton speed; the marks wait for the real dish's
    # numbers, still vs dotted.
    FLOW_KEEPS_PX = 0.5       # skeleton speed up to here: keeps its skeleton
    FLOW_BREAKUP_PX = 1.2     # from here: breaking up
    FLOW_BREAKUP_JUDGES = False
    flow_check = False        # the Learner row's "Flow check" box; off: unproven on the real dish
    # Past the gate, definition keeps paying: the food carries 0.4 + 0.6 x
    # (score above the floor, saturating at DEF_FULL of the rig's best), so
    # a crisper pattern outranks a merely formed one. Maximize definition,
    # minimize movement -- both, as a product.
    DEF_FULL = 0.6
    # While holding, the two tastes sample both sides of the number; their
    # food difference, smoothed, is a slope, and the number glides along it
    # (extremum seeking). TRACK_GAIN sets the glide per taste pair, capped
    # at half a taste, so a moving pattern is followed instead of lost.
    TRACK_GAIN = 5.0
    TRACK_SMOOTH = 0.3
    # Standing on a formed pattern, a nudge may not exceed this fraction of
    # a step. Leaps are for rings and chaos, where there is nothing to
    # lose; from inside a narrow window a full step always lands in rings,
    # and the recovery reflex leaps back -- a limit cycle the network
    # cannot unlearn, because down-then-up averages out to look fine.
    LEAP_ON_PATTERN = 0.35
    # ... and the charge for a nudge grows with how formed the pattern was
    # when it was chosen, so the network learns the same caution.
    LEAP_COST = 2.0

    def _init_state(self):
        if getattr(self, "live_only", False):
            self.memory = ResonanceMap()
            if self.codex is not None:
                self.codex = Codex()
            self._map_store = {}
            self.scale = 1.0             # "full" is this visit's own, not another frequency's
        super()._init_state()
        if getattr(self, "_dial", None) is not None:
            self.end_dial("retune")
        self._flush_pending()
        self._hist = []
        self._x = None
        self._a = 0.0
        self._scale = None
        self._pending = []
        self._rewards = []
        self._sense = []
        self._base_sense = []
        self._flow = []                  # per frame (vec, speed) patches, see sense_flow
        self._last_flow = None           # (coherence, travel px, flow stillness) of the last answer
        self._drift = []                 # scorer.mean_drift per update since the nudge
        self._travel = []                # scorer.mean_travel per update since the nudge
        self._q_hist = []                # (amp, r) this visit, teacher's verdicts
        self._pre_def = None             # last answer's definition
        self._drift_hist = []            # per-answer drift, this visit
        self._score_hist = []            # per-answer score, this visit
        self._hold = None
        self._lost = 0                   # answers running with no pattern
        self._fixed_lock = None          # confirmation/lock never tastes neighbours
        self._full_at = None             # (freq, amp) where definition was full and still, this visit
        self._low_since, self._low_count = None, 0  # definition low at that amp
        self._kick = math.inf            # reading to beat after a kick; the tone starting is one
        self._flat_raises = -1           # raises in a row that got no response
        self._flat_careful = False       # motion seen this visit: small raises only
        self._climb = None              # coming up to a remembered amplitude from below
        self._motion_bad = 0
        if getattr(self, "topo", None) is not None:
            self.topo.reset()
        self._topo_last = None
        if hasattr(self, "_map_store"):
            lo = max(self.amp_min, self.amp_lock_min)
            probe = DishMap(lo, self.amp_max)
            prior = DishMap.prior_from_store(self._map_store, self.freq, probe.amps)
            self.dishmap = DishMap(lo, self.amp_max, prior)
        self._at_best = 0                # answers running at the map's best
        self._taste_sign = 1.0
        self._map_target = None
        self._said_ceiling = False
        self._taste = self.TASTE * self.step_min   # current taste size; halves as the map resolves
        self._resolved = False           # nothing finer to learn here: do not adjust
        self._last_way = 0               # which side won the last cycle (+1/-1), for slope detection

    HOME_ANSWERS = 400        # the whole visit, for practical purposes

    def _home(self):
        """Where this frequency has been paying: the reward-weighted centre
        of this visit's amplitudes (answers paid less than half the best
        count for nothing). Over the WHOLE visit, not a recent window: the
        centre of the last forty answers is just the centre of wherever it
        has recently been, and on a flat plateau that follows the random
        walk instead of anchoring it. Over hundreds of answers the mean
        settles -- a fixed point the pull can hold. Inside a flat window it
        is the middle of the window; the edges, paying less, drop out. If
        the water changes, the edges' pay changes and home moves, slowly and
        for a reason. Returns (amp, confidence 0..1) or None."""
        h = self._q_hist[-self.HOME_ANSWERS:]
        if len(h) < 4:
            return None
        a = np.array([x[0] for x in h]); f = np.array([x[1] for x in h])
        # Fed answers only. The old "least bad" weighting gave a visit made
        # entirely of rings a home -- in the rings -- and the network's
        # toward-home pull held it there against the climb reflex.
        w = np.where(f >= self.SETTLE_FOOD, f, 0.0)
        if w.sum() <= 1e-9 or (w > 0).sum() < 3:
            return None
        return float((w * a).sum() / w.sum()), min(1.0, float((w > 0).sum()) / 12.0)

    def _best_q(self):
        """Where this visit was best by the teacher: the amp of the highest
        3-answer running mean of r over the last 40 answers, and that mean."""
        h = self._q_hist[-40:]
        if len(h) < 3:
            return None
        best = None
        for i in range(2, len(h)):
            m = (h[i][1] + h[i - 1][1] + h[i - 2][1]) / 3.0
            if best is None or m > best[1]:
                best = (h[i][0], m)
        return best

    def _formed(self, definition):
        lo, hi = self.FORMED
        return max(0.0, min(1.0, (definition - lo) / (hi - lo)))

    def _food(self, resp, definition, stillness):
        """What an answer is worth: nothing unless formed; then crispness
        (0.4 + 0.6 x how far the score is above the floor toward the rig's
        best) times stillness."""
        base = self._baseline_score or 0.0
        crisp = max(0.0, min(1.0, (resp - base) / (self.DEF_FULL * self.scale)))
        return self._formed(definition) * (0.4 + 0.6 * crisp) * stillness

    def _codex_trusts(self, e):
        if e is None or e["fed"] < self.SETTLE_FED or e["food"] < self.SETTLE_FOOD:
            return False
        rc = self.codex.recent_centre(self.freq)
        return rc is not None and abs(rc - e["amp"]) < self.SETTLE_SPREAD * self.step_max

    def _noise_floor(self):
        """The quiet dish's frame-to-frame change: the camera's own noise,
        the unit stillness is measured in. The quietest fifth of the baseline
        period, so a pattern still decaying at the start cannot inflate it."""
        sb = np.asarray(getattr(self, "_base_stand", ()), dtype=float)
        sb = sb[np.isfinite(sb)]
        if sb.size >= 5:
            # Flat water's spots are noise, so they stand by chance: this is
            # the mark a formed pattern has to beat to count as standing.
            self._stand_base = float(np.median(sb))
            if self.verbose:
                print(f"  [noise] the quiet dish reads standing {self._stand_base:.2f} — "
                      f"a formed pattern below that is churning")
        fb = np.asarray(getattr(self, "_base_flow", ()), dtype=float)
        fb = fb[np.isfinite(fb)]
        if fb.size >= 5:
            self._flow_base = float(np.median(fb))
        self._base_stand, self._base_flow = [], []
        bs = getattr(self, "_base_sense", None)
        if bs:
            m = np.asarray([x[2] for x in bs], dtype=float)
            m = m[np.isfinite(m)]
            if m.size >= 5:
                self._mot_base = max(1e-5, float(np.percentile(m[m.size // 3:], 20)))
                if self.verbose:
                    print(f"  [noise] the quiet dish reads {self._mot_base * 100:.1f}% motion — "
                          f"'still' is up to {self.STILL_X * 100:.0f}% of the pattern's contrast per "
                          f"frame, 'moving' from {self.MOVING_X * 100:.0f}%")

    def _save_map(self):
        if not self.dish_map_path or self.dishmap is None:
            return
        self._map_store[f"{self.freq:.1f}"] = self.dishmap.save_dict()
        try:
            tmp = self.dish_map_path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(self._map_store, fh)
            os.replace(tmp, self.dish_map_path)
        except Exception:
            pass

    def _start_search(self, now):
        self._noise_floor()
        # Each visit learns its own way back: the water may have changed
        # since this frequency was last visited (live results only).
        self._still_at = self._flat_at = self._return = None
        self._win = None
        self._count("visit")
        known = self.dishmap.best_known() if self.dishmap is not None else None
        if known is not None:
            # The map remembers where this frequency fed: start there. The
            # first answers confirm it or the map moves on.
            if getattr(self, "_base_sense", None):
                self._base_sense = []
            self._phase = "NUDGE"
            self._dir = 0.0
            self._pre_score = self._baseline_score
            self._step = self.step_max * 0.5
            if self.verbose:
                print(f"  === BASELINE score={self._baseline_score:.4f} — the map of "
                      f"{self.freq:.1f}Hz remembers amp={known[0]:.3f} (worth {known[1]:.2f}, "
                      f"{known[2]:.0f} visits); coming up to it from below ===")
            self._apply(self._from_below(known[0]), now)
            return
        e = self.codex.get(self.freq) if self.codex is not None else None
        if self._codex_trusts(e) and self.amp_lock_min <= e["amp"] <= self.amp_max:
            # The codex knows this frequency: start ON the number, already
            # holding. The first answers confirm it or release it.
            if getattr(self, "_base_sense", None):
                bs = np.asarray(self._base_sense, dtype=float)
                self._act_base = float(bs[-max(5, len(bs) // 2):, 0].mean())
                self._base_sense = []
            self._phase = "NUDGE"
            self._dir = 0.0
            self._pre_score = self._baseline_score
            self._step = self.step_max * 0.5
            if self.verbose:
                print(f"  === BASELINE score={self._baseline_score:.4f} — codex "
                      f"remembers {self.freq:.1f}Hz balances at amp={e['amp']:.3f} "
                      f"({e['fed']} fed answers, spread {e['spread']:.3f}); coming "
                      f"up to it from below ===")
            self._apply(self._from_below(e["amp"]), now)
            return
        super()._start_search(now)

    # ── the dial: tune a note to perturb the held standing wave by an amount ──
    DIAL_BASE_ANSWERS = 3     # note-free answers that set the baseline motion (and its scatter)
    DIAL_HITS = 2             # consecutive answers within tolerance = dialed
    DIAL_MISSES = 2           # consecutive answers outside it, while dialed = re-tune

    def begin_dial(self, note, target, set_note, headroom=0.85, level_max=1.0, gentle=False):
        """Start dialing `note` (Hz) to perturb this frequency's held pattern
        by `target` (extra motion, fraction of the pattern's contrast).
        `set_note(freq, amp)` puts the note into the water; `set_note(None,
        0)` removes it. `headroom` is the driver's summed-output ceiling:
        the carrier keeps its amplitude and the note fits in what is left.
        Nothing happens until the learner is holding the carrier; the
        learner's tastes freeze for the whole dial and the map is not
        taught anything the note caused. `level_max` lets a note pass the
        carrier: the water answers high notes far less than low ones.

        `gentle` is for tuning a note to change the pattern WITHOUT destroying
        it: it starts low and climbs in small steps. A sag in definition may
        not be the note (on the rig, definition swung 0.05 to 1.0 with the note
        at a level far too small to matter), so the note comes OUT and the water
        is read again. Still sagging without it: not the note, so read a new
        baseline, or if the pattern is gone, hand back to the learner to find
        it. Recovered: that level is the ceiling, go back to the last level that
        held and land there. A level that looks on target must also survive
        `_dial_confirm` before it lands. It starts from nothing remembered,
        because a dish that has moved on should not cap a note."""
        if self._dial is not None:
            if abs(self._dial["note"] - note) < 0.05:
                self.retarget(target)      # same note: only the ask changed
                return
            self.end_dial("changed")
        key = self._dial_key(note)
        dial = NoteDial(level_max, None if gentle else self._dial_store.get(key))
        self._dial = {"note": float(note), "target": float(target), "set_note": set_note,
                      "headroom": float(headroom), "dial": dial, "phase": "WAIT",
                      "base": [], "base_m": None, "base_d": None, "base_s": 0.0, "level": 0.0,
                      "amount": None, "hits": 0, "misses": 0, "answers": 0, "note_amp": 0.0,
                      "gentle": bool(gentle), "good": None, "backed_off": False}
        if self.verbose:
            print(f"\n  === DIAL: {note:.1f}Hz on {self.freq:.1f}Hz, target +{target * 100:.0f}% motion"
                  f"{' (dial remembered)' if self._dial_store.get(key) else ''} — waiting for the hold ===\n")

    def retarget(self, target):
        """Change what the dial is asking for without restarting it. The
        note stays in the water, the baseline and the level map stay, and
        the next answer judges the current level against the new amount.
        (The music's ask moves with the arc; re-reading the baseline for
        every change would leave the note off more than on.) Returns
        True if the ask changed."""
        d = self._dial
        if d is None:
            return False
        target = max(0.01, min(0.9, float(target)))
        if abs(d["target"] - target) < 1e-9:
            return False
        was = d["target"]
        d["target"] = target
        d["hits"] = 0; d["misses"] = 0
        if d["phase"] in ("DIALED", "CAPPED"):
            d["phase"] = "PROBE"
        if self.verbose and d["phase"] != "WAIT":
            print(f"  [DIAL] {d['note']:.1f}Hz: ask changed +{was * 100:.0f}% -> +{target * 100:.0f}%"
                  + (f" (holding level {d['level']:.2f}, re-judging)" if d["phase"] != "BASE" else ""))
        return True

    def end_dial(self, reason=""):
        d = self._dial
        if d is None:
            return
        try:
            d["set_note"](None, 0.0)
        except Exception:
            pass
        self._save_dials()
        self._dial = None
        if self.verbose:
            print(f"\n  === DIAL OFF ({reason or 'released'}): {d['note']:.1f}Hz note removed ===\n")

    @property
    def dial_note(self):
        """The note being dialed (Hz), or None."""
        return self._dial["note"] if self._dial is not None else None

    @property
    def dial_target(self):
        """What the dial is asking for (extra motion, 0..1), or None."""
        return self._dial["target"] if self._dial is not None else None

    @property
    def dial_phase(self):
        return self._dial["phase"] if self._dial is not None else None

    @property
    def dial_note_amp(self):
        """The amplitude the dial has the note at now, or None."""
        return self._dial["note_amp"] if self._dial is not None else None

    @property
    def dial_done(self):
        """True when no dial is in progress or it has landed on its target
        (auto scan waits for this before hopping)."""
        return self._dial is None or self._dial["phase"] in ("DIALED", "CAPPED")

    def _dial_key(self, note):
        return f"{self.freq:.1f}|{float(note):.1f}"

    def _save_dials(self):
        d = self._dial
        if d is None or not self.note_dials_path:
            return
        self._dial_store[self._dial_key(d["note"])] = d["dial"].save_dict()
        try:
            tmp = self.note_dials_path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(self._dial_store, fh)
            os.replace(tmp, self.note_dials_path)
        except Exception:
            pass

    def _dial_tol(self, target):
        """How close counts as on target: the scatter of the motion reading
        answer to answer at the note-free hold, or 15% of the target,
        whichever is larger (never under 2 points)."""
        d = self._dial
        scatter = float(d.get("base_s") or 0.0) if d else 0.0
        return max(0.02, 1.5 * scatter, 0.15 * float(target))

    @staticmethod
    def _dial_amount(mx, base):
        """The note's own motion, with the hold's baseline removed in
        quadrature: independent motions add as sqrt(a^2 + b^2), so a plain
        difference hides a real perturbation under a noisy baseline."""
        return math.sqrt(max(0.0, float(mx) ** 2 - float(base) ** 2))

    def _dial_first_level(self, dial, target):
        """The first level to try for a note nothing is known about.

        TODO(human): decide the opening move. `dial` is the NoteDial
        (remembered probes, if any, in dial.mean / dial.n / dial.ceiling;
        dial.level_for(target) reads the remembered fit; dial.cap() is the
        highest level worth trying); `target` is the wanted extra motion
        (0..1). Return a level in (0, dial.cap()].

        The trade-off: low and safe (a small note almost never erases the
        pattern, but a target of 30% may take several doublings to reach)
        versus a guess from the target (assume the water's susceptibility
        is about one -- level 0.15 gives 15% -- and land near it in one
        probe, at the risk of a destroyed pattern and a halving)."""
        known = dial.level_for(target, remembered=True)
        if known is not None:
            return known
        return min(dial.cap(), max(dial.BIN, 0.2))

    def _dial_check(self, now, d, definition, motion, still_low):
        """A gentle dial's verdict on a sag, read with the note out."""
        dial = d["dial"]
        level, amount, sagged = d["sag"]
        if still_low:
            if definition < self.FORMED[0]:
                # The pattern went by itself. Let the learner find it again, and
                # read a new baseline before asking anything of it.
                d["phase"] = "WAIT"
                d["settling"] = False
                self._hold = None
                self._peak_streak = 0
                if self.verbose:
                    print(f"  [DIAL] {d['note']:.1f}Hz: without the note def={definition:.2f}: the pattern "
                          f"went on its own, not the note. Learner, find it again; the note waits.")
                self._apply(self.current_amp, now)
                return True
            # Not the note, the water moved: stop reading sags against the old
            # level. The motion baseline stays; only `_dial_confirm` can land.
            d["base_d"] = float(definition)
            d["phase"] = "PROBE"
            nxt = level
            verdict = f"without the note def={definition:.2f} too: not the note, new baseline, carrying on"
        else:
            dial.update(level, amount, sagged, True, noise=getattr(self, "_mot_base", None) or 0.0)
            good = d["good"]
            nxt = good if good is not None and good < level else max(dial.BIN, 0.5 * level)
            d["good"] = None
            d["backed_off"] = True
            d["hits"] = 0; d["misses"] = 0
            d["phase"] = "PROBE"
            verdict = f"recovered to def={definition:.2f} without it: the note did that. Ceiling; back to {nxt:.2f}"
        self._dial_set(nxt)
        d["settling"] = True
        self._save_dials()
        self.on_peak = True
        if self.verbose:
            print(f"  [DIAL {d['answers']:3d}] {d['note']:.1f}Hz {verdict}")
        self._apply(self.current_amp, now)
        return True

    def _dial_confirm(self, now, d, motion):
        """A gentle dial's proof. On the rig the carrier's own motion wandered
        10-26% answer to answer: one reading 5 points over the baseline read as
        "+15%" through the quadrature and landed notes at amp 0.007 that did
        nothing, and the baseline moved with every note. So the water alone is
        the reference, read right beside the note: on, off, on, off. Slow drift
        cancels. It lands only if the note's motion beats the water's alone by
        about the target, and by more than those pairs' own scatter."""
        c = d["confirm"]
        (c["on"] if c["note_on"] else c["off"]).append(float(motion))
        level = c["level"]
        target = d["target"]
        if len(c["on"]) < self.DIAL_PAIRS:
            c["note_on"] = not c["note_on"]
            d["settling"] = True
            self._dial_set(level if c["note_on"] else 0.0)
            self._apply(self.current_amp, now)
            return True
        diff = np.asarray(c["on"], dtype=float) - np.asarray(c["off"], dtype=float)
        amount = float(diff.mean())
        se = float(diff.std(ddof=1) / math.sqrt(len(diff)))
        # A noisier water must not lower the bar, so no scatter-based tolerance.
        real = amount >= 0.85 * target and amount > 2.0 * se
        d["amount"] = max(0.0, amount)
        d["dial"].update(level, max(0.0, amount), d.get("base_d", 1.0), False,
                         noise=getattr(self, "_mot_base", None) or 0.0)
        d["confirm"] = None
        d["good"] = level
        d["hits"] = 0
        if real:
            d["phase"] = "DIALED"
            self._dial_set(level)
            if self.verbose:
                print(f"\n  === DIALED: {d['note']:.1f}Hz at level {level:.2f} (note amp {d['note_amp']:.3f}) "
                      f"moves {self.freq:.1f}Hz by +{amount * 100:.0f}% +-{se * 100:.0f} against the water alone ===\n")
        else:
            d["phase"] = "PROBE"
            top = self._dial_top(d)
            if level >= top - 0.5 * d["dial"].BIN:
                d["phase"] = "CAPPED"
                self._dial_set(level)
            else:
                self._dial_set(min(top, max(level * self.GENTLE_STEP, level + d["dial"].BIN)))
                d["settling"] = True
            if self.verbose:
                print(f"  [DIAL {d['answers']:3d}] {d['note']:.1f}Hz level={level:.2f}: against the water alone "
                      f"{amount * 100:+.0f}% +-{se * 100:.0f}: not proven, carrying on")
        self._save_dials()
        self.on_peak = True
        self._apply(self.current_amp, now)
        return True

    def _dial_top(self, d):
        """The highest level the note can have: under its ceiling, and inside
        what the carrier leaves free."""
        amp = max(1e-6, float(self.current_amp))
        return min(d["dial"].cap(), max(0.0, (d["headroom"] - amp) / amp))

    def _dial_set(self, level):
        """Put the note in at `level` x the carrier's amplitude, inside the
        driver's headroom. The carrier is never touched."""
        d = self._dial
        amp = max(1e-6, float(self.current_amp))
        level = max(0.0, min(self._dial_top(d), float(level)))
        level = round(level / d["dial"].BIN) * d["dial"].BIN
        d["level"] = level
        d["note_amp"] = level * amp
        d["set_note"](d["note"], d["note_amp"])
        return level

    def _on_dial_answer(self, now, resp):
        """One answer while a dial is in progress. Returns True when the
        answer was the dial's (the learner's own decision is skipped:
        the carrier stays exactly where the hold put it)."""
        d = self._dial
        if d["phase"] == "WAIT":
            if self._hold is None:
                return False               # the learner is still finding the carrier's knee
            d["phase"] = "BASE"; d["base"] = []
            self._sense = []
            self._apply(self.current_amp, now)
            if self.verbose:
                print(f"  [DIAL] holding {self.freq:.1f}Hz at {self.current_amp:.3f}: "
                      f"reading the note-free baseline")
            return True
        d["answers"] += 1
        teach = self._teacher(resp)
        self._sense = []
        if teach is None:
            self._apply(self.current_amp, now)
            return True
        definition, stillness = teach
        self._last_teacher = teach
        mx = getattr(self, "_last_motion_x", None)
        if mx is None:
            mx = (1.0 - stillness) * self.MOVING_X
        dial, target = d["dial"], d["target"]
        if d["phase"] == "BASE":
            d["base"].append((mx, definition))
            if len(d["base"]) >= self.DIAL_BASE_ANSWERS:
                b = np.asarray(d["base"], dtype=float)
                d["base_m"] = float(b[:, 0].mean()); d["base_d"] = float(b[:, 1].mean())
                d["base_s"] = float(b[:, 0].std())
                d["base_ds"] = float(b[:, 1].std())
                first = self._dial_first_level(dial, target)
                if d["gentle"]:
                    first = min(first, self.GENTLE_FIRST)
                lvl = self._dial_set(first)
                d["phase"] = "PROBE"; d["settling"] = True
                if self.verbose:
                    print(f"  [DIAL] baseline motion {d['base_m'] * 100:.0f}%  def {d['base_d']:.2f}; "
                          f"first probe: {d['note']:.1f}Hz at level {lvl:.2f} "
                          f"(note amp {d['note_amp']:.3f})")
            self._apply(self.current_amp, now)
            return True
        # PROBE / DIALED: judge what the note did. The score lags a level
        # change by about one answer (its window straddles the change), so
        # the first answer after a change only settles; the next one judges.
        if d.get("settling"):
            d["settling"] = False
            if self.verbose:
                print(f"  [DIAL {d['answers']:3d}] {d['note']:.1f}Hz level={d['level']:.2f} -> settling "
                      f"(motion {mx * 100:.0f}%, def {definition:.2f}); judging on the next answer")
            self._apply(self.current_amp, now)
            return True
        amount = self._dial_amount(mx, d["base_m"])
        d["amount"] = amount
        lost_at = self.FORMED[0] if d["base_d"] >= self.FORMED[0] else 0.5 * d["base_d"]
        destroyed = definition < lost_at
        level = d["level"]
        if d["gentle"]:
            sag = definition < d["base_d"] - max(self.GENTLE_SAG, 2.0 * d["base_ds"])
            if d["phase"] == "CHECK":
                return self._dial_check(now, d, definition, mx, sag or destroyed)
            if d["phase"] == "CONFIRM":
                return self._dial_confirm(now, d, mx)
            if sag or destroyed:
                # Was it the note? Take it out and read the water alone.
                d["sag"] = (level, amount, definition)
                d["phase"] = "CHECK"
                d["settling"] = True
                self._dial_set(0.0)
                if self.verbose:
                    print(f"  [DIAL {d['answers']:3d}] {d['note']:.1f}Hz level={level:.2f} -> motion {mx * 100:.0f}%  "
                          f"def={definition:.2f}  definition sagging -> note out, is it the note?")
                self._apply(self.current_amp, now)
                return True
            if d["phase"] == "PROBE" and amount >= target - self._dial_tol(target):
                # Not counting this reading: it is here because it looked good.
                d["confirm"] = {"level": level, "on": [], "off": [], "note_on": False}
                d["phase"] = "CONFIRM"
                d["settling"] = True
                self._dial_set(0.0)
                if self.verbose:
                    print(f"  [DIAL {d['answers']:3d}] {d['note']:.1f}Hz level={level:.2f} -> motion {mx * 100:.0f}%  "
                          f"looks on target; checking it against the water alone")
                self._apply(self.current_amp, now)
                return True
        dial.update(level, amount, definition, destroyed, noise=getattr(self, "_mot_base", None) or 0.0)
        tol = self._dial_tol(target)
        verdict = ""
        if destroyed:
            d["hits"] = 0; d["misses"] = 0
            if d["phase"] in ("DIALED", "CAPPED"):
                d["phase"] = "PROBE"
            nxt = dial.level_for(target)
            if nxt is None or nxt >= level:
                nxt = max(dial.BIN, 0.5 * level)
            verdict = "DESTROYS the pattern -> ceiling, bisecting below it"
        elif abs(amount - target) <= tol:
            d["hits"] += 1; d["misses"] = 0
            d["good"] = level
            nxt = level
            if d["hits"] >= self.DIAL_HITS and d["phase"] != "DIALED":
                d["phase"] = "DIALED"
                verdict = f"DIALED: level {level:.2f} gives +{amount * 100:.0f}% (target {target * 100:.0f}% +-{tol * 100:.0f})"
                if self.verbose:
                    print(f"\n  === DIALED: {d['note']:.1f}Hz at level {level:.2f} (note amp {d['note_amp']:.3f}) "
                          f"perturbs {self.freq:.1f}Hz by +{amount * 100:.0f}% — holding the note, re-checking ===\n")
            else:
                verdict = "on target" if d["phase"] == "DIALED" else f"on target ({d['hits']}/{self.DIAL_HITS})"
        else:
            d["hits"] = 0
            if d["phase"] == "DIALED":
                d["misses"] += 1
                if d["misses"] >= self.DIAL_MISSES:
                    d["phase"] = "PROBE"; d["misses"] = 0
                    nxt = dial.level_for(target)
                    verdict = "drifted off target -> re-tuning"
                else:
                    nxt = level
                    verdict = f"off target ({d['misses']}/{self.DIAL_MISSES})"
            else:
                nxt = dial.level_for(target)
                d["good"] = level
                if d["gentle"] and d["backed_off"] and amount < target:
                    # Recovered at the last level that held: this is as far as
                    # this note goes on this wave without hurting it.
                    d["phase"] = "CAPPED"; nxt = level
                    verdict = (f"CAPPED: +{amount * 100:.0f}% is the most this note can do "
                               f"before the pattern weakens (above level {dial.ceiling:.2f})")
                    if self.verbose:
                        print(f"\n  === DIAL CAPPED: {d['note']:.1f}Hz holds at level {level:.2f} "
                              f"(+{amount * 100:.0f}%, target +{target * 100:.0f}%); the pattern "
                              f"weakens above {dial.ceiling:.2f}, and has recovered ===\n")
                elif amount < target and nxt is not None and nxt <= level + 1e-9 \
                        and dial.ceiling < dial.level_max:
                    # Nothing survivable above this: the note erases the
                    # pattern before it perturbs it that much.
                    d["phase"] = "CAPPED"; nxt = level
                    verdict = (f"CAPPED: +{amount * 100:.0f}% is the most this note can do "
                               f"(it destroys the pattern above level {dial.ceiling:.2f})")
                    if self.verbose:
                        print(f"\n  === DIAL CAPPED: {d['note']:.1f}Hz cannot perturb {self.freq:.1f}Hz by "
                              f"+{target * 100:.0f}% — it erases the pattern above level {dial.ceiling:.2f}; "
                              f"holding at {level:.2f} (+{amount * 100:.0f}%) ===\n")
                elif amount < target and level >= self._dial_top(d) - 0.5 * dial.BIN:
                    # As loud as it can go and the water hardly cares. Without
                    # this it would probe here forever and never land.
                    d["phase"] = "CAPPED"; nxt = level
                    verdict = f"CAPPED: +{amount * 100:.0f}% at the top, the water barely answers this note"
                    if self.verbose:
                        print(f"\n  === DIAL CAPPED: {d['note']:.1f}Hz reaches only +{amount * 100:.0f}% "
                              f"on {self.freq:.1f}Hz at level {level:.2f}, as loud as it can go ===\n")
                else:
                    verdict = "too little -> up" if amount < target else "too much -> down"
        if nxt is None:
            nxt = level
        if d["gentle"] and nxt > level:
            nxt = min(nxt, max(level * self.GENTLE_STEP, level + dial.BIN))
        if d["phase"] == "CAPPED" and amount >= target - tol:
            d["phase"] = "PROBE"          # the water changed: it can be reached after all
        was = d["level"]
        self._dial_set(nxt)
        d["settling"] = abs(d["level"] - was) > 1e-9
        self._save_dials()
        self.on_peak = True
        if self.verbose:
            print(f"  [DIAL {d['answers']:3d}] {d['note']:.1f}Hz level={level:.2f} -> motion {mx * 100:.0f}% "
                  f"(+{amount * 100:.0f}% beyond the hold's {d['base_m'] * 100:.0f}%)  def={definition:.2f}  "
                  f"{verdict}  next level {d['level']:.2f}")
        self._apply(self.current_amp, now)
        return True

    def abort(self, silence=True):
        if self._dial is not None:
            self.end_dial("stopped")
        super().abort(silence)

    def hold_at(self, amp):
        """Manual hold: the amplitude is the user's, the learner pauses but
        keeps sensing (so Still / Moving can be pressed). Nothing is judged
        or learned while held; when released, the search continues from
        here as if this were where its last nudge landed."""
        now = self._clock()
        self.current_amp = self._target_amp = float(amp)
        self._nudge_t = now
        self._last_tick = now
        self._resp = []
        self._drift = []
        self._travel = []
        self._sense = self._sense[-60:]     # keep a couple of seconds for calibrate
        if self.topo is not None:
            self.topo.reset()

    def calibrate(self, which):
        """The eye says what the water is doing right now. Records the
        current image activity as the mark for 'still' or 'moving'."""
        if not self._sense:
            print("  [calibrate] no reading yet"); return
        mx = getattr(self, "_last_motion_x", None)
        if mx is not None:
            # The eye overrides the multipliers: this much shimmer IS still
            # (or moving). Kept apart by a factor of two.
            if which == "still":
                self.STILL_X = float(mx); self.MOVING_X = max(self.MOVING_X, 2.0 * mx)
            else:
                self.MOVING_X = float(mx); self.STILL_X = min(self.STILL_X, 0.5 * mx)
            print(f"  [calibrate] {which} = {mx * 100:.0f}% of contrast per frame  "
                  f"(still up to {self.STILL_X * 100:.0f}%, moving from {self.MOVING_X * 100:.0f}%)")
            return
        act = float(np.mean([s[0] for s in self._sense[-30:]]))
        self.calib[which] = act
        self.calib["taught"] = True
        if self.calib["moving"] <= self.calib["still"] + 0.02:
            # keep the marks apart, whichever was just moved
            if which == "still":
                self.calib["moving"] = self.calib["still"] + 0.1
            else:
                self.calib["still"] = max(0.0, self.calib["moving"] - 0.1)
        print(f"  [calibrate] {which} = activity {act:.3f}  (marks: still "
              f"{self.calib['still']:.3f}, moving {self.calib['moving']:.3f})")
        if self.prefs_path:
            try:
                try:
                    with open(self.prefs_path) as fh:
                        d = json.load(fh)
                except Exception:
                    d = {}
                d["still_act"] = self.calib["still"]; d["moving_act"] = self.calib["moving"]
                with open(self.prefs_path, "w") as fh:
                    json.dump(d, fh, indent=1)
            except Exception as e:
                print(f"  [calibrate] could not save ({e})")

    def sense_topology(self, present):
        """One frame of tracked cells (dicts with uid, nx, ny, normP) from
        the cripser pass -- the network's food."""
        if self.topo is not None and self.USE_LATTICE:
            self.topo.observe(present)

    def sense(self, activity, recurrence, motion=None):
        """One frame of the teacher's reading (called by the run loop).
        `motion` is the mean absolute change of the dish image since the
        previous frame (gray levels / 255): the shimmer, in a plain unit."""
        m = float(motion) if motion is not None else float("nan")
        self._sense.append((float(activity), float(recurrence), m))
        # The divergence view's "standing" (self.standing, set by the run loop:
        # are the red/blue spots where they were a second ago, 0..1), one per
        # frame beside the motion. None is kept as a gap.
        st = getattr(self, "standing", None)
        st = float(st) if st is not None else float("nan")
        fs = getattr(self, "flow_strength", None)       # mean |divergence|: how much flow there is
        fs = float(fs) if fs is not None else float("nan")
        if not hasattr(self, "_stand_frames"):
            self._stand_frames, self._base_stand = [], []
        if not hasattr(self, "_flow_frames"):
            self._flow_frames, self._base_flow = [], []
        self._stand_frames.append(st)
        self._flow_frames.append(fs)
        del self._stand_frames[:-600]
        del self._flow_frames[:-600]
        if self._phase == "BASELINE":
            self._base_sense.append((float(activity), float(recurrence), m))
            self._base_stand.append(st)
            self._base_flow.append(fs)

    def sense_flow(self, vec, speed, image_speed=None):
        """One frame of optical flow over the dish, called right after
        sense() by the run loop: `vec` (P, P, 2) the mean flow per patch and
        `speed` (P, P) the mean |flow| per patch, of the pattern's strength,
        and `image_speed` (P, P) the same for the image itself; pixels per
        frame of the dish crop. The teacher sums the answer's tail of these."""
        self._flow.append((np.asarray(vec, dtype=float), np.asarray(speed, dtype=float),
                           None if image_speed is None else np.asarray(image_speed, dtype=float)))
        if len(self._flow) > 1200:
            del self._flow[:-900]

    def _flow_verdict(self, n, motion_x=None):
        """(coherence, travel px, flow stillness, skeleton px/frame, why)
        over the last n frames, or None without enough flow. `why` names
        what the flow saw: 'standing', 'travelling' or 'breaking up'."""
        fl = self._flow[-n:]
        if len(fl) < 10 or any(f[0].shape != fl[-1][0].shape for f in fl):
            return None
        net = np.sum([f[0] for f in fl], axis=0)           # summed displacement per patch
        path = np.sum([f[1] for f in fl], axis=0)          # summed path length per patch
        live = path > 1e-6
        if not live.any():
            return None
        net_len = np.hypot(net[..., 0], net[..., 1])[live]
        coherence = float(net_len.mean() / path[live].mean())
        travel = float(net_len.mean())
        coherent = max(0.0, min(1.0, (coherence - self.FLOW_STANDING)
                                / (self.FLOW_TRAVEL - self.FLOW_STANDING)))
        went = max(0.0, min(1.0, travel / self.FLOW_TRAVEL_PX))
        travel_still = 1.0 - coherent * went

        skeleton = float(path[live].mean()) / len(fl)      # px per frame
        breakup = 0.0
        if self.FLOW_BREAKUP_JUDGES and motion_x is not None and motion_x > self.STILL_X:
            breakup = max(0.0, min(1.0, (skeleton - self.FLOW_KEEPS_PX)
                                   / (self.FLOW_BREAKUP_PX - self.FLOW_KEEPS_PX)))
        still = min(travel_still, 1.0 - breakup)
        why = "standing"
        if still < 0.5:
            why = "breaking up" if 1.0 - breakup <= travel_still else "travelling"
        return coherence, travel, still, skeleton, why

    def _teacher(self, resp):
        """The verdict on the answer in flight, as two numbers in 0..1:

        definition -- is there a pattern at all: the score clearly above the
                      silent dish, saturating at a quarter of a good pattern.
                      A soft gate, not a proportional reward.
        stillness  -- the dish image's frame-to-frame change over the
                      answer's last frames, as a multiple of the camera's
                      noise: at or below STILL_X -> 1, at or above
                      MOVING_X -> 0. Judged on EVERY answer, faint or not:
                      faintness is the gate's business (food is zero there
                      already); stillness's business is to say which way
                      is safe. (It used to be forced to 1.0 below half
                      definition, and one bad baseline made a splash read
                      as perfectly still.)
        """
        topo = self.topo.answer() if self.topo is not None else None
        self._topo_last = topo if (topo is not None and topo[0] is not None) else None
        if not self._sense:
            return None
        definition = self._definition(resp)
        tail = np.asarray(self._sense[-max(10, len(self._sense) // 3):], dtype=float)
        act = float(tail[:, 0].mean())
        mot = tail[:, 2]
        mot = float(np.mean(mot[np.isfinite(mot)])) if np.isfinite(mot).any() else None
        stand = np.asarray(getattr(self, "_stand_frames", ())[-len(tail):], dtype=float)
        stand = stand[np.isfinite(stand)]
        self._last_standing = float(stand.mean()) if stand.size * 2 >= len(tail) else None
        flow = np.asarray(getattr(self, "_flow_frames", ())[-len(tail):], dtype=float)
        flow = flow[np.isfinite(flow)]
        self._last_div_flow = float(flow.mean()) if flow.size * 2 >= len(tail) else None
        # How many answers in a row this amplitude has been held: standing
        # compares with a second ago, so the first answer after any change
        # (a step, the tone starting, a pattern forming) reads low by itself.
        if abs(self.current_amp - getattr(self, "_stand_amp", -1.0)) < 1e-9:
            self._stand_n = getattr(self, "_stand_n", 0) + 1
        else:
            self._stand_amp, self._stand_n = self.current_amp, 1
        if mot is not None:
            x = mot                        # fraction of the pattern's contrast per frame
            self._last_motion_x = x
            stillness = self._stillness_of(x)
        else:
            # No frame-change reading (older loop, or no baseline yet): the
            # reservoir's activity between the marks, as before.
            self._last_motion_x = None
            if definition >= 0.9:
                self._act_pattern.append(act)
                self._act_pattern = self._act_pattern[-400:]
            if not self.calib.get("taught") and len(self._act_pattern) >= 8:
                ap = np.asarray(self._act_pattern)
                self.calib["still"] = float(np.percentile(ap, 10))
                self.calib["moving"] = max(float(np.percentile(ap, 90)),
                                           self.calib["still"] + 0.05)
                self.calib["source"] = "water"
            lo, hi = self.calib["still"], self.calib["moving"]
            moving = max(0.0, min(1.0, (act - lo) / max(hi - lo, 1e-3)))
            stillness = 1.0 - moving
        # The flow check, over the same tail: a pattern the topology calls
        # formed and the frame change calls still, that has nonetheless
        # travelled, is a false positive -- the shape is moving. It can only
        # take stillness away, never add it: churn and splashes are
        # incoherent, and catching those stays the frame change's job.
        self._last_flow = self._flow_verdict(len(tail), getattr(self, "_last_motion_x", None))
        if self._last_flow is not None and self.flow_check:
            stillness = min(stillness, self._last_flow[2])
        return definition, stillness

    DEF_GLIDE_S = 2.0
    _fglide = None          # (time, value): where the definition has glided to

    def _definition(self, resp):
        """Is there a pattern? The score alone cannot say: it multiplies in how
        much the pattern fluctuates, so a still pattern loses definition for
        being still. On the rig (45 Hz, 0.105) motion fell 6% -> 3% at stillness
        1.00 while definition fell 1.00 -> 0.52, and the learner left for 0.115
        and 29% motion. So the count of strong features, against the silent dish,
        can also vouch for a pattern. It only ever raises definition: what the
        score already calls formed, it still calls formed."""
        # The physics reading (faraday.py, set by the run loop as self.faraday)
        # is the definition when there is one: the share of the dish's wave
        # energy that the Faraday pattern carries, against the silent dish.
        # Rings at low drive are the wall's edge waves and read low however
        # bright; a still pattern reads what it is. What follows is the older
        # estimate, kept for when the reading is missing (no silent dish yet).
        phys = getattr(self, "faraday", None)
        if phys is not None:
            # It glides to each new reading over about DEF_GLIDE_S, by the
            # clock, however often it is asked: the definition from the
            # camera's daisies (2026-12-08) arrives once a look, every 2-3 s,
            # and the bar stepped where the older reading had moved smoothly.
            x = max(0.0, min(1.0, float(phys)))
            now = time.monotonic()
            g = self._fglide
            v = x if g is None else g[1] + (1.0 - math.exp(-max(0.0, now - g[0]) / self.DEF_GLIDE_S)) * (x - g[1])
            self._fglide = (now, v)
            return v
        base = self._baseline_score or 0.0
        definition = max(0.0, min(1.0, (float(resp) - base) / (0.25 * self.scale)))
        n, silent = self.pattern_features, self.silent_features
        if n is not None and silent:
            lo, hi = self.FEATURES_NONE * silent, self.FEATURES_FULL * silent
            definition = max(definition, max(0.0, min(1.0, (n - lo) / (hi - lo))))
        return definition

    def _stillness_of(self, x):
        """Stillness from motion (fraction of the pattern's contrast per frame)."""
        if x <= self.MOVING_X:
            return 1.0 - max(0.0, min(1.0, (x - self.STILL_X) / (self.MOVING_X - self.STILL_X)))
        # Beyond "moving", a small tail that still prefers less motion: on a
        # dish with no still state anywhere, the least-moving formed amplitude
        # must beat the splash.
        return 0.1 * self.MOVING_X / x

    def live_teacher(self, score):
        """What definition, stillness and motion read RIGHT NOW, for the bars:
        (definition, stillness, motion, flow note). Display only: it changes
        nothing, and the learner still decides on its answers. The flow check
        counts, as it does for the learner: a pattern that travels is not still.
        If there are too few frames for a fresh verdict it uses the last answer's
        and the note says so. None until there is a reading."""
        m = [s[2] for s in self._sense[-self.LIVE_FRAMES:] if s[2] == s[2]]
        if not m:
            return None
        x = float(np.mean(m))
        definition = self._definition(float(score or 0.0))
        stillness = self._stillness_of(x)
        if not self.flow_check:
            return definition, stillness, x, "flow off"
        flow = self._flow_verdict(self.LIVE_FLOW_FRAMES, x)
        old = flow is None
        if old:
            flow = self._last_flow
        if flow is None:
            return definition, stillness, x, "flow --"
        stillness = min(stillness, flow[2])
        why = flow[4] if len(flow) > 4 else "standing"
        return definition, stillness, x, f"flow {why}" + (" (old)" if old else "")

    def _codex_step(self, cdx, food, definition_now, still_now, forced):
        """The codex holds the number, tracks it, walks it, releases it, or
        declares it. Shared by the network learner and the slime mold.
        Returns the forced move while holding (or on declaring), else the
        `forced` it was given."""
        if cdx is None:
            return forced
        if self._hold is not None and cdx is not None:
            h = self._hold
            # While the number is walking after the formed range (see the
            # starve logic below) neither release fires: the walk IS the
            # response to the pattern being gone. If ten answers of walking
            # have not found it, let go and search.
            walking = 2 <= h.get("starve_n", 0) < 10
            gone = self._lost >= 4 and not walking
            # "Stopped paying" means starved, not merely shimmering: where
            # every formed amplitude reads mostly moving, searching finds
            # nothing better and leaps into rings; holding and gliding
            # toward the stiller side is right. Gone (no definition) and
            # the ten-answer walk cover a dish that really changed.
            starved = cdx["food"] < 0.12 and cdx["food"] < 0.25 * h["food0"] \
                and self._nudges - h["since"] >= 3 and not walking
            if h.get("starve_n", 0) >= 10:
                gone = True
            if gone or starved:
                if self.verbose:
                    print(f"\n  === HOLD RELEASED at {h['amp']:.3f}: "
                          f"{'the pattern is gone' if gone else 'the water stopped paying here'}"
                          f" (food {cdx['food']:.2f}) — searching again ===\n")
                self.codex.doubt(self.freq, self.step_max)
                self._hold = None
                self._peak_streak = 0
            else:
                # The two tastes sample both sides of the number. Each
                # completed pair gives a food difference; smoothed, that is
                # the slope of the food in amplitude, and the number glides
                # along it. The pattern moves; the drive follows.
                taste = self.TASTE * self.step_min
                last = h.get("last")
                starved = food <= 0.05
                # WHY it starved says which way the formed range went: no
                # definition means the low edge (rings) -- go up; formed
                # but not still means the high edge (the shape moving) --
                # go down. The rule itself. One starved reading is noise;
                # from the second of a kind the number walks, two tastes
                # an answer (hysteresis: re-forming takes more than
                # surviving did), until a taste feeds again.
                kind = None
                if starved:
                    # Moving wins: when definition AND stillness both say
                    # bad, down is recoverable (rings) and up is a splash.
                    kind = "moving" if still_now <= 0.3 else "faint"
                h["starve_n"] = (h.get("starve_n", 0) + 1) if (starved and kind == h.get("starve_kind")) \
                    else (1 if starved else 0)
                h["starve_kind"] = kind
                # Clean answers relax the remembered edges (a tenth of a
                # taste each), so the dish is re-tested over minutes; a
                # starved answer freezes them. Ten clean in a row first.
                h["clean"] = 0 if starved else h.get("clean", 0) + 1
                if h["clean"] >= 10:
                    if "lo" in cdx:
                        cdx["lo"] = max(0.0, cdx["lo"] - 0.1 * taste)
                    if "hi" in cdx:
                        cdx["hi"] = min(9.0, cdx["hi"] + 0.1 * taste)
                if starved and h["starve_n"] >= 2:
                    # Remember the edge: below the number it collapsed (or
                    # above it, it moved) -- a fact about the NUMBER, not
                    # about the taste that happened to be current. The
                    # edge moves two tastes past the number and the glide
                    # may not cross it; every further collapse pushes it
                    # further, so it converges on the onset from below.
                    if kind == "faint":
                        cdx["lo"] = max(cdx.get("lo", 0.0), cdx["amp"] + 2.0 * taste)
                        cdx["amp"] = max(cdx["amp"], cdx["lo"])
                    else:
                        cdx["hi"] = min(cdx.get("hi", 9.0), cdx["amp"] - 2.0 * taste)
                        cdx["amp"] = min(cdx["amp"], cdx["hi"])
                    cdx["amp"] = min(self.amp_max, max(self.amp_min, cdx["amp"]))
                    self.codex.save()
                if starved:
                    last = None
                # Each side is judged by the WORST of its last three tastes,
                # not the mean: "stable" means it keeps paying. A ghost that
                # pays a full meal twice and collapses the third time is
                # worth nothing, and the glide leaves it for the side that
                # pays steadily.
                sf = h.setdefault("side_food", {1: [], -1: []})
                side = 1 if h["sign"] > 0 else -1
                if not starved:
                    sf[side] = (sf[side] + [food])[-3:]
                worst = {k: (min(v) if v else food) for k, v in sf.items()}
                if last is not None and last[0] != h["sign"]:
                    up, down = worst[1], worst[-1]
                    slope = (up - down) / (2.0 * taste)
                    h["slope"] = (1.0 - self.TRACK_SMOOTH) * h.get("slope", 0.0) \
                        + self.TRACK_SMOOTH * slope
                    shift = self.TRACK_GAIN * h["slope"] * taste * taste
                    shift = max(-0.5 * taste, min(0.5 * taste, shift))
                    lo = cdx.get("lo", 0.0); hi = cdx.get("hi", 9.0)
                    cdx["amp"] = min(self.amp_max, max(self.amp_min, cdx["amp"] + shift))
                    cdx["amp"] = min(max(cdx["amp"], lo), max(hi, lo))
                    self.codex.save()
                h["last"] = (h["sign"], food) if not starved else None
                h["sign"] = -h["sign"]
                target = cdx["amp"] + h["sign"] * taste
                target = min(self.amp_max, max(self.amp_min, target))
                forced = target - self.current_amp
                h["amp"] = cdx["amp"]
        elif cdx is not None and forced is None and self._codex_trusts(cdx) \
                and abs(cdx["amp"] - self.current_amp) <= self.step_max:
            self._hold = {"amp": cdx["amp"], "food0": cdx["food"],
                          "since": self._nudges, "sign": 1.0}
            forced = cdx["amp"] - self.current_amp
            if self.verbose:
                print(f"\n  === HOLD: the codex says {self.freq:.1f}Hz balances at "
                      f"amp={cdx['amp']:.3f} ({cdx['fed']} fed answers agree within "
                      f"{cdx['spread']:.3f}, food {cdx['food']:.2f}) — holding, "
                      f"tasting ±{self.TASTE * self.step_min:.3f} ===\n")

        return forced

    def _flush_pending(self, final=True):
        """Pay out returns to the nudges whose horizon is complete (or to all
        of them, truncated, when the search is being reset)."""
        if not hasattr(self, "_pending"):
            return
        while self._pending:
            x, a, k, noise, sig_used = self._pending[0]
            future = self._rewards[k:k + self.HORIZON]
            if len(future) < self.HORIZON and not final:
                break
            if not future:
                self._pending.pop(0); continue
            G = sum(self.GAMMA ** i * r for i, r in enumerate(future)) \
                / sum(self.GAMMA ** i for i in range(len(future)))
            self.policy.update(x, a, G, g_noise=noise, sig_used=sig_used)
            self._pending.pop(0)

    def _answered(self, now):
        """Act when the window has turned over -- the score is the score
        again -- or on the timeout if TDA stalls."""
        n = len(self._resp)
        need = max(self.MIN_FRAMES, self._window)
        return n >= need or (now - self._nudge_t) > self.MAX_WAIT * 2

    def status(self):
        if self._phase == "BASELINE":
            return "BASELINE"
        sig = self.step_max * max(self.policy.SIG_FLOOR,
                                  math.exp(float(self.policy.p["log_sig"][0])))
        if self._dial is not None and self._dial["phase"] != "WAIT":
            d = self._dial
            return f"DIAL {d['note']:.0f}Hz lvl={d['level']:.2f} {d['phase']} n={d['answers']}"
        if self._fixed_lock is not None:
            lock = self._fixed_lock
            return f"{'LOCKED' if lock['locked'] else 'CONFIRMING'} {lock['amp']:.4f} — amplitude fixed"
        if self._hold is not None:
            return f"HOLD {self._hold['amp']:.3f} taste={self._a:+.3f} n={self._nudges}"
        mt = self._map_target
        return (f"MAP best={mt[0]:.3f} worth={mt[1]:.2f} " if mt else "MAP ") + \
            f"move={self._a:+.3f} n={self._nudges}"

    def _dial_state(self):
        d = self._dial
        if d is None:
            return None
        dial = d["dial"]
        f = dial.fit()
        return {"note": d["note"], "target": d["target"], "phase": d["phase"],
                "level": d["level"], "note_amp": d["note_amp"], "amount": d["amount"],
                "base_m": d["base_m"], "base_d": d["base_d"], "answers": d["answers"],
                "tol": self._dial_tol(d["target"]),
                "levels": [float(x) for x in dial.levels],
                "mean": [float(x) for x in dial.mean], "n": [float(x) for x in dial.n],
                "kind": [int(x) for x in dial.kind], "fresh": [bool(x) for x in dial.fresh],
                "fit": ([float(x) for x in f] if f is not None else None),
                "ceiling": dial.ceiling, "cap": dial.cap()}

    def _from_below(self, remembered):
        """Where to start a frequency with a remembered amplitude. Below it, and
        climb: the first still, formed answer on the way up is confirmed and
        locked. A memory can be from different water: the rig's codex sent 75 Hz
        straight to a trusted 0.450 at 34-66% motion, when the dish went still
        near 0.19, and it took 170 answers to walk back down."""
        start = max(self.amp_lock_min, self.START_BELOW * float(remembered))
        self._climb = {"top": self.CLIMB_PAST * float(remembered), "good": None, "formed": False}
        return start

    FLAT_RAISES = 3                 # raises with no response before the step grows
    FLAT_STEP = 0.06                # the first bigger step, as a fraction of the amplitude
    FLAT_STEP_MAX = 0.20            # it doubles each flat answer, up to this
    RESPONSE = 0.30                 # definition that counts as the water responding

    def _formed_mark(self):
        """The definition from which there is a pattern to judge. With the
        physics reading that is one half: the Faraday pattern carries more of
        the wave energy than the wall's edge waves do. Not a tuned number: it
        is where the two are equal."""
        return 0.5 if getattr(self, "faraday", None) is not None else self.FORMED[0]

    def _at_edge(self):
        """True while the drive sits where motion last pushed it down to at
        this frequency: just under the amplitude that moved."""
        e = getattr(self, "_edge", None)
        return e is not None and e[0] == self.freq and abs(self.current_amp - e[1]) < 1e-9

    # The standing check needs repeated evidence (2026-12-08). One answer's
    # standing reading flickers (0.40, 0.58, 0.55, 0.47, 0.45 at one 45 Hz
    # drive on 12-08, motion 2-3%, a full still pattern), and acting on each
    # low one stepped the drive down 1% at a time until the pattern died at
    # 0.1065. Now it counts only after CHURN_RUN answers running at the same
    # drive all say the formed pattern is not standing.
    CHURN_RUN = 3
    _churn_run = None      # ((freq, amp), answers running, last reading)

    def _churn_steady(self, definition):
        """_churn, once per answer, counted only when it has said so for
        CHURN_RUN answers running at this drive."""
        raw = self._churn(definition)
        key = (self.freq, round(float(self.current_amp), 6))
        run = self._churn_run
        n = (run[1] + 1 if (run is not None and run[0] == key) else 1) if raw > 0 else 0
        self._churn_run = (key, n, raw)
        return raw if n >= self.CHURN_RUN else 0.0

    def _churn_now(self):
        """This answer's verdict from _churn_steady (0 if it has not run here)."""
        run = self._churn_run
        if run is None or run[0] != (self.freq, round(float(self.current_amp), 6)):
            return 0.0
        return run[2] if run[1] >= self.CHURN_RUN else 0.0

    def _churn(self, definition):
        """How far a FORMED pattern falls short of standing, 0..1; 0 when it
        stands, when there is no pattern, or when there is no reading.

        Frame motion takes the closest match over about a second, across the
        whole dish, so a pattern that churns slowly reads still: 60 Hz on
        2026-11-13 sat LOCKED at 0.213 with motion 2-8% while the web visibly
        reshaped itself. The divergence view's standing reading saw it: 0.37
        there, against 0.68 and 0.76 on the steady 45 and 75 Hz locks, and it
        fell 0.80 -> 0.25 between 0.173 and 0.181 at 45 Hz. Patterns FORMING
        read high (0.73-0.90), so growth is not mistaken for churn. The mark
        is the silent dish's own reading from this run's baseline (about 0.5:
        noise stands by chance); only a formed pattern is judged, since flat
        water sits at that mark."""
        st = getattr(self, "_last_standing", None)
        base = getattr(self, "_stand_base", None)
        # Only on a second answer at the same amplitude. On 2026-11-13 the
        # first answer after the tone started read def 1.00 (the kick),
        # standing 0.38: called moving, it switched the climb to careful and
        # the carrier crept up flat water in 0.004 steps.
        if getattr(self, "_stand_n", 2) < 2:
            return 0.0
        # And only while the water is actually flowing. Standing is a
        # correlation of the flow's own picture: with no flow it is noise.
        # On 2026-11-13 the churn at 60 Hz stopped by 0.202 on the way down
        # (strength 0.07 -> 0.004-0.008, the silent dish's 0.003; web at its
        # fullest, 12.7%), standing went on reading 0.24-0.50 by chance, and
        # the carrier walked down to 0.1924, where the pattern slowly fades.
        # Churning read 0.013-0.076. No flow reading: no verdict.
        fl, fl0 = getattr(self, "_last_div_flow", None), getattr(self, "_flow_base", None)
        if fl is None or not fl0 or fl < self.FLOWING * fl0:
            return 0.0
        if st is None or not base or definition < self._formed_mark() or st >= base:
            return 0.0
        # The standing reading flickers around its mark on a good pattern too.
        # 2026-12-18, 36.9 Hz: locked at 0.2204 for two minutes, definition
        # steady, motion 3-5%, the picture 4-17% changed over 4 s; standing
        # read 0.40-0.59 and released it. A pattern that really reshapes
        # itself changes the picture over seconds, so that must agree.
        slow = getattr(self, "morph", None)
        if slow is not None and slow < self.RESHAPING:
            return 0.0
        return min(1.0, (base - st) / base)

    RESHAPING = 0.20       # picture changed this much over 4 s: forming or reshaping (36.9 Hz: 22-76%)

    # The window (2026-12-18). Going up, a pattern grows at one drive; coming
    # down, it lives on until a lower one. At 36.9 Hz it grew near 0.235 and
    # died near 0.200, six times round, because every answer with motion
    # lowered the drive, and every change of drive stirs the water for a few
    # answers (12-18% motion, against 4-6% once left alone). So: keep notes on
    # what each drive did, judge a drive only once its water has stopped
    # calming, stay where it goes still, and after a death go to the middle of
    # the two edges. Both edges are read off the water, this visit only.
    _win = None

    def _sunk(self, definition):
        """True when the last three answers at this drive read well under the best
        three this visit: a calm drive the pattern has paid for. Runs on every
        answer, locked or not, so it also keeps the window's best up to date."""
        w = self._win
        if w is None or w["freq"] != self.freq or not w["on"]:
            return False
        if abs(self.current_amp - w.get("sunk_at", -1.0)) > 1e-6:
            w["sunk_at"], w["seen"] = self.current_amp, []
        w["seen"] = (w["seen"] + [definition])[-3:]
        if len(w["seen"]) < 3:
            return False
        full, best = sum(w["seen"]) / 3.0, w.get("best")
        if best is None or full > best[1]:
            w["best"] = (self.current_amp, full)
            return False
        return full < self.WEAKER * best[1]

    WEAKER = 0.75          # a pattern down to this share of its best here is sinking back to rings

    # The mandala (2026-12-27). At 41.5 Hz a clear kaleidoscope (symmetry about
    # 0.56) stood at 0.1643; "0.1694 was the stillest" took it back up, and three
    # minutes later a jumble (0.35) locked, being still. So the water's symmetry
    # (symmetry.py) has a say too: a clear mandala is left alone, one that has
    # faded is looked for before anything locks, and between drives the more
    # symmetric wins over the stiller. The looking is bounded, so a dish with
    # no mandala at this note still gets its lock. No reading: all as before.
    #
    # Nor does it settle where no clear one has shown yet (2026-12-28). Four
    # runs at 40.6 Hz ended at 0.72 (drive 0.1694), 0.63 (0.1761), and twice at
    # 0.36 (0.1883), locked without a look; at 45.1 Hz 0.38 became 0.55 a step
    # lower. So a jumble gets the same few looks at lower drives as a mandala
    # that has faded, judged by the water there.
    even = None            # set by the run loop: symmetry over the last seconds at this drive, or None
    CONFIRM_SECS = 20.0       # a formed pattern has to sit still this long to be a lock
    CONFIRM_CLEAR = 8.0       # a clear mandala: longer than one whole motion window (6 s) is enough
    EVEN_CLEAR = 0.45      # a clear mandala, as symmetry.py's CLEAR
    EVEN_FADED = 0.75      # down to this share of the best this visit: it has faded
    EVEN_BETTER = 0.08     # symmetries closer than this are a tie, and the stiller drive wins
    EVEN_TRIES = 3         # drives looked at for a clear mandala, per visit
    EVEN_SLIPS = 3         # answers in a row under EVEN_CLEAR: it has slipped, not flickered

    # A pattern needs more drive to grow than to stand, and what is left over
    # feeds the shapes that break it up. At 40.6 Hz (2026-12-28) it grew at
    # 0.2017, made its kaleidoscope at 0.1815 and lost it there within seconds,
    # twice, with nothing touched; at 0.1761 and 0.1694 it stood. Reacting is
    # too late, so once a pattern is full it is eased down a step at a time,
    # until it is really clear or well under the last drive that grew nothing.
    # Of 93 visits in the logs 23 stood at 0.88 of where they grew or lower,
    # and 3 patterns died on the way down (at 0.91-0.98).
    EASE_TO = 0.87         # of the highest drive with no pattern this visit
    EVEN_GOOD = 0.60       # this clear, it is not touched

    def _ease_due(self, w, definition):
        """True while a full pattern should go down a step rather than settle."""
        if (self.even is None or w.get("flat_at") is None or w["died"] is not None
                or w["chosen"] or w.get("even_done") or w.get("even_tries", 0)
                or w.get("even_at") != self.current_amp or definition < self.FORMED[1]
                or 0.97 * self.current_amp < self.EASE_TO * w["flat_at"]):
            return False
        v = w["evens"][-3:]                         # each is already the mean of some seconds
        return len(v) >= 2 and sum(v) / len(v) < self.EVEN_GOOD

    def _faded(self, definition):
        """True while this pattern is no clear mandala and there is still
        somewhere to look for one, so nothing may lock. Runs once on every
        answer, so it also keeps the notes on each drive's symmetry."""
        w, e = self._win, self.even
        if w is None or w["freq"] != self.freq or not w["on"]:
            return False
        if abs(self.current_amp - w.get("even_at", -1.0)) > 1e-6:
            w["even_at"], w["evens"], w["even_n"], w["even_low"] = self.current_amp, [], 0, 0
        if e is None or definition < self._formed_mark():
            return False
        w["evens"], w["even_n"] = (w["evens"] + [float(e)])[-6:], w["even_n"] + 1
        locked = bool(self._fixed_lock and self._fixed_lock["locked"])
        if len(w["evens"]) < 3:
            return not locked and self._ease_due(w, definition)
        now = sum(w["evens"][-3:]) / 3.0
        here, top = round(self.current_amp, 4), w.setdefault("even_top", {})
        w.setdefault("even_by", {})[here] = now
        top[here] = max(now, top.get(here, 0.0))
        w["even_low"] = 0 if now >= self.EVEN_CLEAR else w.get("even_low", 0) + 1
        if w.get("mandala") is None or now > w["mandala"][1]:
            w["mandala"] = (self.current_amp, now)
        if w.get("even_done"):
            # The looking is over: no lock on the way to the drive it chose.
            return not locked and w["aim"] is not None and abs(w["aim"] - self.current_amp) > 1e-6
        return (not locked and self._ease_due(w, definition)) or self._unclear(w, locked)

    def _unclear(self, w, locked=False):
        """True when the pattern at this drive is not one to settle on."""
        # A change of drive stirs the water: five answers before judging it.
        if w.get("even_done") or w["even_n"] < 5:
            return False
        v, best = w["evens"], w["mandala"][1]
        now = sum(v[-3:]) / 3.0
        if best >= self.EVEN_CLEAR and now < self.EVEN_FADED * best:
            return w.get("even_tries", 0) < self.EVEN_TRIES or not locked
        if locked or now >= self.EVEN_CLEAR:
            return False                            # a lock is only given up for a real loss
        if w["even_top"].get(round(w["even_at"], 4), 0.0) >= self.EVEN_CLEAR:
            return w.get("even_low", 0) >= self.EVEN_SLIPS
        return now < sum(v[:-3]) / len(v[:-3]) + 0.03      # else it is still getting clearer here

    def _most_even(self, among):
        """Of these drives (a dict: drive -> motion), the one to stay at: the
        stillest, unless another was clearly more symmetric. (drive, why)"""
        still = min(among, key=among.get)
        by = (self._win or {}).get("even_by") or {}
        seen = {a: by[a] for a in among if a in by}
        if still in seen:
            top = max(seen, key=seen.get)
            if seen[top] > seen[still] + self.EVEN_BETTER:
                return top, f"was the most symmetric ({seen[top]:.2f}; {seen[still]:.2f} at the stillest)"
        return still, "was the stillest"

    def _mandala_step(self, w, amp, now3):
        """(target, reason) while a mandala stands or is being looked for."""
        if w.get("mandala") is None or w.get("even_at") != amp or len(w.get("evens") or ()) < 3:
            return None
        now, (at, best) = sum(w["evens"][-3:]) / 3.0, w["mandala"]
        seen = best >= self.EVEN_CLEAR
        if not self._unclear(w):
            # Once clear here it stays until it has really gone: at 41.5 Hz it
            # dipped for one answer, and that was enough to leave it.
            top = w["even_top"].get(round(amp, 4), 0.0)
            if now >= self.EVEN_CLEAR or (top >= self.EVEN_CLEAR and now >= self.EVEN_FADED * top):
                return amp, f"a clear mandala (symmetry {now:.2f}, motion {now3:.0%}); leaving it alone"
            return None
        m = w["motion"]
        if not seen and now3 > self.STILL_X and (len(m) < 6 or now3 < sum(m[-6:-3]) / 3.0 - 0.005):
            return None                             # still calming down after the change: let it finish
        gone = w.setdefault("faded_at", [])
        gone.append(round(amp, 4))
        w["tried"][round(amp, 4)] = now3
        lo = w["died"]
        floor = self.amp_min if lo is None else lo + 0.25 * max(0.0, (w["grew"] or amp) - lo)
        lower = 0.97 * min(gone)
        first = next((w["even_by"][a] for a in gone if a in w["even_by"]), 0.0)
        # Two looks lower and no clearer (37.1 Hz: 0.27, 0.27): it won't come.
        hope = seen or len(gone) < 3 or best >= first + self.EVEN_BETTER
        if hope and w.get("even_tries", 0) < self.EVEN_TRIES:
            if round(at, 4) not in gone and (lo is None or at > lo):
                w["even_tries"] = w.get("even_tries", 0) + 1
                w["aim"], w["chosen"] = at, False
                return (amp + max(-0.03 * amp, min(0.03 * amp, at - amp)),
                        f"the mandala was clearer at {at:.4f} ({best:.2f}, {now:.2f} here); going back to it")
            if lower > floor:
                # Closer to where the pattern first grows there is room for fewer
                # shapes at once, so the one that made the mandala has less to fight.
                w["even_tries"] = w.get("even_tries", 0) + 1
                w["aim"], w["chosen"] = lower, False
                return (amp + max(-0.03 * amp, lower - amp),
                        (f"the mandala faded here ({best:.2f} -> {now:.2f}); looking for it" if seen else
                         f"no clear mandala here (symmetry {now:.2f}); looking for one") + f" at {lower:.4f}")
        w["even_done"], w["even_tries"] = True, self.EVEN_TRIES
        live = {a: v for a, v in w["tried"].items() if lo is None or a > lo} or {round(amp, 4): now3}
        w["aim"], why = self._most_even(live)
        w["chosen"] = True
        d = w["aim"] - amp
        return (amp + max(-0.03 * amp, min(0.03 * amp, d)),
                (f"the mandala did not come back at {len(gone)} drives" if seen else
                 f"no clear mandala at {len(gone)} drives") + f"; {w['aim']:.4f} {why}, so staying there")

    def _window_step(self, definition, step):
        """(target, reason) while a grown pattern is up, or on the way back to
        where it grew; None leaves the answer to the usual rules."""
        mx, amp, mark = self._last_motion_x, self.current_amp, self._formed_mark()
        w = self._win
        if w is None or w["freq"] != self.freq:
            w = self._win = {"freq": self.freq, "flat": None, "on": False, "level": 0.0,
                             "grew": None, "died": None, "aim": None, "at": amp,
                             "motion": [], "tried": {}, "last": None, "low": 0, "wild": 0,
                             "chosen": False}
        if abs(amp - w["at"]) > 1e-6:
            w["at"], w["motion"], w["defs"] = amp, [], []
        w["motion"].append(float(mx))
        last, w["last"] = w["last"], definition
        rising = last is not None and definition >= last + self.GROWING_BY

        def regrow():
            g = w["grew"]
            if g is None or w["died"] is None or amp >= g - 1e-9:
                return None
            up = min(g, amp + max(step, min(0.5 * (g - amp), 0.06 * amp)))
            return up, f"the pattern grew at {g:.4f} before; going back up to it"

        if not w["on"]:
            if definition < mark and mx < self.MOVING_X:
                w["flat_at"] = max(amp, w.get("flat_at") or 0.0)
            if definition < mark and mx <= self.STILL_X:
                w["flat"] = definition if w["flat"] is None else min(w["flat"], definition)
            # Grown = it was flat water here this visit, and the reading has
            # at least doubled since. Rings that merely read high don't count.
            if (definition < mark or w["flat"] is None or definition < 2.0 * w["flat"]
                    or mx >= self.MOVING_X):
                return None if (rising or definition >= mark or mx >= self.MOVING_X) else regrow()
            w.update(on=True, level=definition, grew=amp, low=0, wild=0, aim=None)
            w["faded_at"], w["even_at"], w["even_top"] = [], -1.0, {}      # a new pattern, a new mandala
            if w["died"] is not None and w["died"] >= amp:
                w["died"], w["tried"] = None, {}        # the water has moved on
            self._count("formed")
            if w["died"] is not None:
                w["aim"] = 0.5 * (w["died"] + amp)
                return amp, (f"pattern grew at {amp:.4f}; it died at {w['died']:.4f}, "
                             f"so the middle, {w['aim']:.4f}, is safest")
            return amp, f"pattern grew at {amp:.4f}; leaving it alone to finish and calm down"

        # The pattern is up. Has it died?
        if definition >= mark:
            w["level"], w["low"] = 0.7 * w["level"] + 0.3 * definition, 0
        elif mx <= self.STILL_X and definition < 0.7 * w["level"]:
            w["low"] += 1
            if definition < 0.5 * w["level"] or w["low"] >= 2:
                w["died"] = amp if w["died"] is None else max(w["died"], amp)
                w["on"], w["aim"], w["chosen"] = False, None, False
                if self.even is not None or w.get("even_by"):
                    w["even_tries"] = self.EVEN_TRIES       # it has been down there: no more looking lower
                w["flat"] = definition
                self._full_at = self._still_at = self._fixed_lock = None
                if w["grew"] is not None and w["grew"] <= w["died"]:
                    w["grew"] = None
                back = regrow()
                return (back[0] if back else amp + step,
                        f"the pattern died at {amp:.4f}, so that is too low; "
                        + (back[1] if back else "climbing to grow it again"))
        if mx >= self.MOVING_X:
            w["wild"] += 1
            if w["wild"] >= 2:
                w["on"] = False                      # really shaken apart: the usual rules lower
                return None
        else:
            w["wild"] = 0
        # A calmer drive is no better if the pattern pays for it (45.6 Hz,
        # 2026-12-19: 0.92 at 0.1654, then 0.50 and rings at 0.1556, which
        # were still, so it locked them). Back to where it was fullest.
        defs = w.setdefault("defs", [])
        defs.append(definition)
        seen = w.get("seen") if w.get("sunk_at") == amp else None
        seen = seen if seen and len(seen) == 3 else defs[-3:]
        full, best = sum(seen) / len(seen), w.get("best")
        if len(seen) >= 3 and (best is None or full > best[1]):
            best = w["best"] = (amp, full)
        weak = len(seen) >= 3 and best is not None and full < self.WEAKER * best[1]
        if weak and not w["chosen"] and amp >= best[0] - 1e-6:
            # It filled in here and then sank here: this drive is too low to keep it.
            w["died"] = amp if w["died"] is None else max(w["died"], amp)
            w["aim"], w["chosen"] = max(amp + step, w["grew"] or 0.0), True
            return (min(w["aim"], amp + 0.03 * amp),
                    f"the pattern filled in here and then sank to rings ({best[1]:.2f} -> {full:.2f}); "
                    f"a little higher, {w['aim']:.4f}")
        if weak and amp < best[0] - 1e-6 and (w["aim"] is None or w["aim"] <= amp + 1e-6):
            w["died"] = amp if w["died"] is None else max(w["died"], amp)
            w["aim"], w["chosen"], self._fixed_lock = max(best[0], w["grew"] or 0.0), True, None
            return (min(w["aim"], amp + 0.03 * amp),
                    f"calmer here but the pattern is sinking to rings ({best[1]:.2f} -> {full:.2f}); "
                    f"going back up to {w['aim']:.4f}")
        if weak and w["chosen"] and len(defs) >= 8 and amp < 1.06 * best[0]:
            w["aim"], self._fixed_lock = amp + step, None      # it needs a little more to fill in again
            return w["aim"], f"not filled in again yet ({full:.2f} of {best[1]:.2f}); a little more"
        if weak and w["chosen"] and len(defs) >= 8 and amp >= 1.06 * best[0]:
            w["best"] = (amp, full)                  # it will not fill in again: this is the water's best now
        self._edge = (self.freq, amp)                # a lock may form on a grown pattern here
        if rising:
            return amp, f"still growing (def {last:.2f} -> {definition:.2f}); leaving it alone"
        if w["aim"] is not None and abs(w["aim"] - amp) > 1e-6:
            d = w["aim"] - amp
            target = amp + max(-0.03 * amp, min(0.03 * amp, d))
            return target, f"easing to {w['aim']:.4f}"
        m = w["motion"]
        now3 = sum(m[-3:]) / len(m[-3:])
        if self._ease_due(w, definition):
            w.setdefault("faded_at", []).append(round(amp, 4))
            w["tried"][round(amp, 4)], w["aim"] = now3, 0.97 * amp
            v = w["evens"][-3:]
            here = w.setdefault("even_by", {})[round(amp, 4)] = sum(v) / len(v)
            return w["aim"], (f"full (symmetry {here:.2f}, motion {now3:.0%}); it needs less to "
                              f"stand than to grow, easing down to {w['aim']:.4f}")
        mandala = self._mandala_step(w, amp, now3)
        if mandala is not None:
            return mandala
        if now3 <= self.STILL_X:
            return amp, f"still here ({now3:.0%}); staying"
        if len(m) < 6 or now3 < sum(m[-6:-3]) / 3.0 - 0.005:
            return amp, f"motion {now3:.0%} right after a change is expected; waiting for it to calm"
        # It has had its chance and stays this restless.
        if w["chosen"]:
            return amp, f"stillest place found ({now3:.0%} motion); staying"
        w["tried"][round(amp, 4)] = now3             # note it, reason on
        w.setdefault("full", {})[round(amp, 4)] = full
        lo, hi, n = w["died"], w["grew"], len(w["tried"])
        new = []
        if lo is not None:
            new = [a for a in (lo + q * (hi - lo) for q in (0.5, 0.7, 0.3))
                   if all(abs(a - t) > 0.1 * (hi - lo) for t in w["tried"])]
        elif n < 4 and now3 <= min(w["tried"].values()) + 0.02:
            new = [max(self.amp_min, 0.97 * amp)]    # no bottom edge known: a little lower
        if new:
            w["aim"] = new[0]
            why = f"stays at {now3:.0%} motion here; trying {new[0]:.4f}"
        else:
            live = {a: v for a, v in w["tried"].items() if (lo is None or a > lo)
                    and (best is None or w["full"].get(a, 1.0) >= self.WEAKER * best[1])}
            w["aim"], best_at = self._most_even(live) if live else (0.5 * (lo + hi), "is the middle")
            w["chosen"] = True
            why = f"tried {n} drives; {w['aim']:.4f} {best_at}, so staying there"
        d = w["aim"] - amp
        return amp + max(-0.03 * amp, min(0.03 * amp, d)), why

    # The way back after an overshoot (2026-11-24, 30 Hz: a still pattern at
    # 0.230, motion from 0.246, and the motion-sized drops slid it to the
    # floor onto a travelling pattern). Class defaults: a live reload must
    # find them on a learner made before this code.
    _still_at = None       # (freq, amp, definition): the highest drive answered still and formed
    _flat_at = None        # (freq, amp): the highest drive answered flat (no pattern, not moving)
    _return = None         # the way back to it while the water settles, or None
    _tally_by = None       # this run's score per frequency (see _count)
    _visit = None          # what this visit has done so far
    _def_last = None       # (freq, definition) of the previous answer: is the pattern still growing?
    GROWING_BY = 0.05      # definition up this much since the last answer = still forming

    TALLY_KEYS = ("visits", "formed", "locked", "lost", "over", "back")

    def _count(self, what):
        """The finder's own score, counted from its answers with the water as
        the only judge: per frequency this run, how many visits formed a
        pattern, how many locked it, how often a lock was lost, how often it
        overshot and how often it got back to a lock after. On the learner
        panel and in the log as [TALLY]."""
        if self._tally_by is None:
            self._tally_by = {}
        key = round(float(self.freq), 1)
        t = self._tally_by.setdefault(key, dict.fromkeys(self.TALLY_KEYS, 0))
        if what == "visit":
            t["visits"] += 1
            self._visit = {"freq": key, "formed": False, "locked": False, "over": False}
            return
        v = self._visit
        if v is None or v["freq"] != key:
            return
        said = what
        if what == "locked" and v["over"]:
            t["back"] += 1                      # locked again after an overshoot
            v["over"] = False
            said = "locked after the overshoot"
        if what in ("formed", "locked"):
            if v[what]:
                if said == what:
                    return                      # once per visit
            else:
                v[what] = True
                t[what] += 1
        else:
            if what == "over":
                v["over"] = True
            t[what] += 1
        if getattr(self, "verbose", False):
            print(f"  [TALLY] {key:g}Hz {said}  |  {self.tally_text()}")

    def tally_text(self):
        """One line: this frequency, then every frequency this run."""
        if not self._tally_by:
            return None
        key = round(float(self.freq), 1)
        t = self._tally_by.get(key, dict.fromkeys(self.TALLY_KEYS, 0))
        a = {k: sum(x[k] for x in self._tally_by.values()) for k in self.TALLY_KEYS}

        def part(x):
            return (f"locked {x['locked']} of {x['visits']} visits, formed {x['formed']}"
                    + (f", lost {x['lost']}" if x["lost"] else "")
                    + (f", overshot {x['over']} (back {x['back']})" if x["over"] else ""))
        return f"score  {key:g} Hz: {part(t)}    all: {part(a)}"

    def _note_still(self, definition, moving):
        """Remember the highest drive at which this frequency's pattern was
        formed and still: the place to come back to when the water moves
        above it. Learned from the answers of this visit, not set."""
        if moving:
            return
        if definition < self._formed_mark():
            s = self._still_at
            if (s is not None and s[0] == self.freq and abs(self.current_amp - s[1]) < 1e-9
                    and self._return is None):
                # Back at the remembered still drive, settled, and the water
                # there now shows no pattern: it is not the pattern's place
                # any more. On 12-13 at 42 Hz 0.1124 was kept from an earlier
                # def 0.58 while it read rings (def 0.26); each time the
                # Faraday waves began at ~0.138 it leapt back to 0.1124, the
                # waves died, and it climbed again (overshot 8, locked 0).
                self._still_at = None
            if self._last_motion_x is not None and self._last_motion_x <= self.STILL_X:
                f = self._flat_at
                if f is None or f[0] != self.freq or self.current_amp >= f[1] - 1e-9:
                    self._flat_at = (self.freq, self.current_amp)
            return
        self._count("formed")
        s = self._still_at
        if s is None or s[0] != self.freq or self.current_amp >= s[1] - 1e-9:
            self._still_at = (self.freq, self.current_amp, definition)
        r = self._return
        if r is not None and abs(self.current_amp - r["to"]) < 1e-9:
            self._return = None            # back and still: the lock takes it from here

    def _return_to_still(self, now, definition, moving, step):
        """Motion above a drive that was still. Lowering in motion-sized
        steps slid the 11-24 run to the floor: the water goes on moving for a
        while wherever the drive is (the flow the big drive set going decays
        over h^2/nu, ~25 s in 5 mm of water), and every answer read that as a
        reason to go lower. So go back to the still drive in one move and
        hold there for as long as the motion keeps falling: the water says
        when it has settled, there is no timer. If the motion stops falling
        while still moving, the water has switched to a moving pattern that
        holds this drive (hysteresis: coming down does not bring the first
        pattern back). Then let the water go flat below, and grow the still
        pattern again from below, never past the still drive.
        Returns (target, reason), or None for the usual step."""
        s, r = self._still_at, self._return
        if r is not None and r["freq"] != self.freq:
            r = self._return = None
        if s is None or s[0] != self.freq:
            return None
        if r is None:
            if not moving:
                return None
            if abs(self.current_amp - s[1]) < 1e-9:
                # The still drive itself moves, coming up from below: it was
                # not still after all. Forget it; the usual creep finds the edge.
                self._still_at = None
                return None
            if self.current_amp < s[1]:
                return None
            r = self._return = {"freq": self.freq, "to": s[1], "lows": [], "misses": 0, "phase": "settle"}
            self._count("over")
            self._edge = (self.freq, s[1])         # the lock may form there
            self._full_at = (self.freq, s[1])      # plain raises stop there
            self._fixed_lock = None
            # It has found the top, as the motion branch says: from here on it
            # only creeps back up. Without this the return skipped that branch,
            # and on 12-12 at 50 Hz every climb back from 0.0675 leapt 20% a
            # step (0.0696 -> 0.0835 -> 0.1002 -> 0.1202) into motion and back,
            # 6 times, never looking at the drives in between.
            self._flat_careful, self._flat_raises = True, 0
            return s[1], (f"motion {self._last_motion_x:.0%} above the still pattern at {s[1]:.4f} "
                          f"(def {s[2]:.2f}); back to it in one move")
        mx = self._last_motion_x
        if r["phase"] == "settle":
            if abs(self.current_amp - r["to"]) > 1e-9 or not moving:
                self._return = None                # moved by something else, or settled
                return None
            # The picture has stopped moving: that IS settled. Waiting for the
            # motion to keep falling below the still line read a still pattern
            # as "a moving pattern holds" and let the water go flat (45 Hz,
            # 12-08: motion 10% -> 2% -> 3% at 0.0881 and at 0.1048, both
            # times dropped while the pattern was forming). What stays is the
            # standing check, which now needs repeated evidence of its own.
            # Settled only if the pattern is still there: back at 0.1065 on
            # 12-08 the water went still with its pattern gone (definition
            # 0.2, the overshoot had swept it away), and holding there just
            # bounced to the moving drive above and back, 12 times. A still
            # drive whose pattern died is the case the way down is for.
            # Otherwise the way it was: wait while the motion falls, else let
            # the water go flat and grow the pattern again from below.
            if mx <= self.STILL_X and definition >= self._formed_mark():
                self._return = None
                return r["to"], f"settled at {r['to']:.4f}: motion {mx:.0%}, still, pattern there; holding"
            low = min(r["lows"]) if r["lows"] else math.inf
            r["lows"].append(mx)
            # Where is it heading? Motion that dies away falls by a steady
            # fraction each answer, so the last three answers project where
            # it ends (a geometric tail). Falling onto a level that still
            # moves is not settling: that is a moving pattern holding on.
            heading = None
            if len(r["lows"]) >= 3:
                m0, m1, m2 = r["lows"][-3:]
                d1, d2 = m0 - m1, m1 - m2
                if d1 > 0 and 0 < d2 < d1:
                    q = d2 / d1
                    heading = m2 - d2 * q / (1.0 - q)
            if mx < low and (heading is None or heading <= self.STILL_X):
                r["misses"] = 0
                return r["to"], (f"settling at {r['to']:.4f}: motion {mx:.0%} and still falling"
                                 + (f" (heading for {max(heading, 0):.0%})" if heading is not None else "")
                                 + "; holding")
            r["misses"] += 1
            if r["misses"] < 2:
                return r["to"], (f"settling at {r['to']:.4f}: motion {mx:.0%}, "
                                 + ("not lower" if mx >= low else f"levelling off at {heading:.0%}")
                                 + "; one more look")
            r["phase"] = "die"
            print_reason = (f"motion stopped falling at {mx:.0%}: a moving pattern holds "
                            f"{r['to']:.4f}; letting the water go flat to grow the still one again")
        else:
            print_reason = None
        # phase "die": down until the water is flat (no pattern, not moving)
        if definition < self._formed_mark() and mx <= self.STILL_X:
            to = r["to"]
            self._return = None
            self._full_at = (self.freq, to)
            self._edge = (self.freq, to)
            self._flat_raises = 0
            return None if print_reason is None else (self.current_amp, print_reason)
        target = max(self.amp_min, self.current_amp - step)
        f = self._flat_at
        if print_reason is not None and f is not None and f[0] == self.freq and f[1] < target:
            # Straight to where the water was last flat on the way up.
            target = f[1]
            print_reason += f"; down to {f[1]:.4f}, where it was flat"
        reason = print_reason or (f"still {'moving' if moving else 'a pattern'} at {self.current_amp:.4f}; "
                                  f"lower, until the water goes flat")
        if target >= self.current_amp - 1e-9:
            reason = f"still moving at the lowest drive {self.current_amp:.4f}; holding"
        return target, reason

    def _local_carrier_step(self, now, teach):
        """Use the current water answer, not a distant fitted optimum.

        Motion takes priority over missing detail. A good answer is confirmed
        without probing; drift from a lock first gets its existing grace period.
        """
        if teach is None or getattr(self, "_last_motion_x", None) is None:
            self._a = 0.0
            self._apply(self.current_amp, now)
            return True
        self._climb = None
        definition, stillness = teach
        # Image motion decides. The flow verdict flickers from answer to answer
        # (67 Hz: stillness 0.4-1.0 at 5-7% motion) and alone it kept pushing
        # a formed pattern down off its threshold. It still has to pass to lock.
        churn = self._churn_steady(definition)
        moving = self._last_motion_x > self.STILL_X or churn > 0.0
        # A step up kicks the score for a while: on 75 Hz, flat water read 0.10
        # to 0.20 after each 6% step, in proportion to the step, and fell away
        # over the next answers. A pattern stays. So a high reading straight
        # after a big step (or the tone starting) gets one re-read, without
        # moving. If it fell, that was the kick, and the climb carries on.
        kicked = getattr(self, "_kick", None)
        if kicked is not None:
            self._kick = None
            if not moving and definition >= self.RESPONSE:
                if kicked == math.inf:
                    self._kick = definition
                    self._a = 0.0
                    if self.verbose:
                        print(f"  [CARRIER] checking {self.current_amp:.4f} again; def {definition:.2f} "
                              f"just after a step; does it stay?")
                    self._apply(self.current_amp, now)
                    return True
                if definition < 0.8 * kicked:
                    definition = min(definition, self.RESPONSE - 1e-9)
        # Full definition while still is the target, not a reason to go louder:
        # definition can be past its best long before the water moves. The
        # amplitude where it was reached is the ceiling for this frequency.
        reached = getattr(self, "_full_at", None)
        if reached is not None and reached[0] != self.freq:
            reached = None
        if not moving and definition >= self.FORMED[1]:
            reached = (self.freq, self.current_amp)
            self._low_since, self._low_count = None, 0
        elif definition >= self.FORMED[0]:
            # The pattern is plainly there; this reading is just its flicker.
            self._low_since, self._low_count = None, 0
        self._full_at = reached
        self._note_still(definition, moving)
        if self._keep_fixed_pattern(now, teach):
            return True
        reached = self._full_at          # sustained loss may have just cleared it
        # Never jump to a remembered/map amplitude. Each step is at most 3%.
        step = min(self.step_min, 0.03 * self.current_amp)
        # Did the last motion drop kill a formed pattern? Then the drive it
        # came from is the floor of this frequency's pattern.
        lf, self._lowered_from = self._lowered_from, None
        if (lf is not None and lf[0] == self.freq and abs(self.current_amp - lf[2]) < 1e-6
                and definition < self._formed_mark()):
            self._floor_at = (self.freq, lf[1])
            if self.verbose:
                print(f"  [CARRIER] the pattern died going {lf[1]:.4f} -> {lf[2]:.4f}: "
                      f"its floor at {self.freq:.0f} Hz is {lf[1]:.4f}")
        floor = (self._floor_at[1] if self._floor_at is not None and self._floor_at[0] == self.freq
                 else None)
        back = self._window_step(definition, step)
        if back is not None:
            self._return = self._lowered_from = None
            self._flat_careful, self._flat_raises = True, 0
        else:
            back = self._return_to_still(now, definition, moving, step)
        if back is not None:
            target, reason = back
            self._low_since, self._low_count = None, 0
            self._a = target - self.current_amp
            self._hold = None
            self._resolved = self.on_peak = False
            self._map_target = (target, float(self.dishmap.value()[self.dishmap.idx(target)]))
            if self.verbose:
                print(f"  [CARRIER] {reason}: {self.current_amp:.4f} -> {target:.4f}; "
                      f"def {definition:.2f} still {stillness:.2f} motion {self._last_motion_x:.0%}"
                      + (f" symmetry {self.even:.2f}" if self.even is not None else ""))
            self._apply(target, now)
            return True
        # Is the pattern still growing? Above onset a Faraday pattern takes
        # tens of seconds to grow, and while it grows the picture changes,
        # which reads as motion. On 12-13 at 42 Hz definition rose answer by
        # answer (0.27 0.31 0.40 0.54 0.71 0.86 0.94) while every answer
        # lowered the drive "for motion"; by the time it had grown and gone
        # still the drive was at its floor and the pattern died, 4 times. So
        # while definition is rising, the water has not finished answering.
        last, self._def_last = self._def_last, (self.freq, definition)
        growing = (moving and last is not None and last[0] == self.freq
                   and definition >= last[1] + self.GROWING_BY
                   and self._last_motion_x < self.MOVING_X)
        if growing:
            direction, reason = 0, f"growing (def {last[1]:.2f} -> {definition:.2f}); holding while it forms"
            self._low_since, self._low_count = None, 0
            self._flat_careful, self._flat_raises = True, 0
        elif (moving and definition < self._formed_mark()
                and self.STILL_X < self._last_motion_x < self.MOVING_X):
            # No pattern yet, and the water only wobbles: that is the rings
            # and the wall's waves, not a pattern being shaken apart. On
            # 2026-12-17 at 42.1 Hz each small raise stirred 10-13% motion,
            # each was taken back, and the drive sat at 0.118-0.124 (rings)
            # for many minutes; the pattern needs more. So keep climbing in
            # small steps until it forms; thrashing still lowers.
            direction, reason = 1, "no pattern yet, only a wobble; raising"
            self._low_since, self._low_count = None, 0
            self._flat_careful, self._flat_raises = True, 0
        elif moving:
            # The drop is sized to what it sees: barely over still is a touch
            # of the knob (1%), thrashing is a real turn (up to 10%). Raises
            # stay small: motion jumps suddenly just above a small step up.
            # Churn alone is a touch of the knob (1%), however deep: on
            # 2026-11-13, sized to the shortfall, two drops of 4% and 5% went
            # from a just-formed pattern at 0.2133 straight through to flat
            # water at 0.1933. Frame motion still sizes its own drop.
            over = (self._last_motion_x - self.STILL_X) / (self.MOVING_X - self.STILL_X)
            step = self.current_amp * min(0.10, 0.01 + 0.09 * max(0.0, over))
            direction, reason = -1, ("motion; lowering" if self._last_motion_x > self.STILL_X
                                     else "formed but not standing; lowering")
            if self.current_amp <= self.amp_min + 1e-9:
                reason = "still moving at the lowest drive; holding"
            self._low_since, self._low_count = None, 0
            # It has found the top: from here on it only creeps back up.
            self._flat_careful, self._flat_raises = True, 0
            # Not below the floor: below it the pattern dies, and only comes
            # back near its onset, far above. (Thrashing may still go lower.)
            if floor is not None and self._last_motion_x < self.MOVING_X:
                if definition < self._formed_mark() and self.current_amp < floor - 1e-9:
                    # No pattern, under the floor: the motion is the wall's
                    # waves. Lowering cannot find the pattern; it is above.
                    direction, step = 1, min(step, floor - self.current_amp)
                    reason = f"no pattern below its floor {floor:.4f}; raising"
                elif self.current_amp - step < floor - 1e-9:
                    step = max(0.0, self.current_amp - floor)
                    if step <= 1e-9:
                        direction, reason = 0, (f"at its floor {floor:.4f} (it dies below); "
                                                "holding for the water to settle")
            if direction < 0 and definition >= self._formed_mark():
                self._lowered_from = (self.freq, self.current_amp,
                                      max(self.amp_min, self.current_amp - step))
        elif definition < self.FORMED[1]:
            if reached is None or self.current_amp < reached[1] - 1e-9:
                direction, reason = 1, "quiet, needs definition; raising"
                self._low_since, self._low_count = None, 0
                # Flat water: raises that get no response earn a bigger turn,
                # and keep earning one until the water answers.
                # With the physics reading, "responded" means the Faraday
                # pattern is there (it carries more than the edge waves).
                # Rings read 0.22-0.29, right at RESPONSE: they are the wall's
                # waves, not the water answering, and must not end the climb.
                responded = (self._formed_mark() if getattr(self, "faraday", None) is not None
                             else self.RESPONSE)
                if definition >= responded:
                    self._flat_raises = 0
                    reason = "water responded; small steps"
                else:
                    # Counted once the raise it follows has been answered; the
                    # first reading of a climb follows no raise at all.
                    self._flat_raises = getattr(self, "_flat_raises", -1) + 1
                    extra = self._flat_raises - self.FLAT_RAISES
                    if (extra >= 0 and reached is None
                            and not getattr(self, "_flat_careful", False)):
                        fraction = min(self.FLAT_STEP_MAX, self.FLAT_STEP * 2 ** extra)
                        step = fraction * self.current_amp
                        self._kick = math.inf
                        reason = f"no response in {self._flat_raises} raises; {fraction:.0%} step"
            else:
                # Past the amplitude that was already full: wait. Only the same
                # evidence a lock needs before it lets go may justify going on.
                if getattr(self, "_low_since", None) is None:
                    self._low_since, self._low_count = now, 0
                self._low_count += 1
                if self._low_count >= 4 and now - self._low_since >= 10.0:
                    # One flicker of full definition on flat water must not
                    # leave a ceiling that charges this wait for every step.
                    direction, reason = 1, "definition stayed low; not full here after all, raising"
                    reached = self._full_at = None
                    self._low_since, self._low_count = None, 0
                else:
                    direction, reason = 0, f"definition was full at {reached[1]:.4f}; waiting"
        else:
            direction, reason = 0, "watching"
            self._low_since, self._low_count = None, 0
        target = min(self.amp_max, max(self.amp_min,
                                     self.current_amp + direction * step))
        if moving and direction < 0:
            # Where motion pushed it down to: the edge of what stays still at
            # this frequency. With the physics reading the definition never
            # reads "full" (the edge waves are always there), so the fullest
            # pattern is the one found here, and the lock may form on it.
            self._edge = (self.freq, target)
        if reached is not None:
            # A plain raise only returns to the ceiling, never past it. Motion
            # carries the ceiling down with it, so it cannot bounce back into
            # the amplitude that just moved.
            if moving and target < reached[1]:
                self._full_at = (self.freq, target)
            elif direction > 0:
                target = min(target, reached[1])
        self._a = target - self.current_amp
        self._hold = None
        self._resolved = self.on_peak = False
        self._map_target = (target, float(self.dishmap.value()[self.dishmap.idx(target)]))
        if self.verbose:
            print(f"  [CARRIER] {reason}: {self.current_amp:.4f} -> {target:.4f}; "
                  f"def {definition:.2f} still {stillness:.2f} motion {self._last_motion_x:.0%}"
                  + (f" standing {self._last_standing:.2f}" if getattr(self, "_last_standing", None) is not None else "")
                  + (f" flow {self._last_div_flow:.3f}" if getattr(self, "_last_div_flow", None) is not None else "")
                  + (f" change {self.morph:.0%}" if getattr(self, "morph", None) is not None else "")
                  + (f" symmetry {self.even:.2f}" if self.even is not None else "")
                  + "; waiting for water")
        self._apply(target, now)
        return True

    def _answered(self, now):
        # The water says when it has responded; there is no timer. One complete
        # score window clears the previous amplitude's samples.
        need = max(self.MIN_FRAMES, self._window)
        if len(self._resp) < need:
            return False
        # "Responded" is not "stopped moving". High motion holding steady or
        # rising is an answer now; high motion still falling means the last
        # correction is working, so another drop would stack on top of it.
        m = [s[2] for s in self._sense if s[2] == s[2]]
        if len(m) >= 20:
            recent, before = np.asarray(m[-10:]), np.asarray(m[-20:-10])
            if float(recent.mean()) > self.STILL_X:
                sem = math.sqrt((float(recent.var()) + float(before.var())) / 10.0) + 1e-9
                return (float(before.mean()) - float(recent.mean())) / sem < self.SETTLE_T
        # Quiet: nothing is urgent, so keep watching until the score has
        # settled. A timeout is not evidence that it has.
        if len(self._resp) < need + self.ANSWER_FRAMES:
            return False
        win = np.asarray(self._resp[-(self.SETTLE_FRAMES + 1):], dtype=float)
        d = np.diff(win)
        if d.size < 4:
            return False
        sem = float(d.std()) / math.sqrt(d.size) + 1e-9
        return abs(float(d.mean())) / sem < self.SETTLE_T

    def _keep_fixed_pattern(self, now, teach):
        """Confirm a still, formed result without perturbing it, then lock.

        A lock is released only after repeated loss at an unchanged drive.
        Missing measurements do not count as evidence of loss.
        """
        lock = self._fixed_lock
        if teach is not None and self._sunk(teach[0]):
            if lock is not None:
                if lock["locked"]:
                    if self.verbose:
                        print("  === LOCK RELEASED: still, but the pattern has sunk toward rings ===")
                    self._count("lost")
                self._fixed_lock = self._hold = None
            return False                        # the carrier takes it back up (_window_step)
        if teach is not None and self._faded(teach[0]):
            if lock is not None and lock["locked"]:
                if self.verbose:
                    print("  === LOCK RELEASED: still, but its mandala has faded; looking for it ===")
                self._count("lost")
            self._fixed_lock = self._hold = None
            return False                        # _mandala_step looks for it, EVEN_TRIES drives at most
        formed = teach is not None and (
            teach[0] >= self.FORMED[1]
            or (getattr(self, "faraday", None) is not None and self._at_edge()
                and teach[0] >= self._formed_mark()))
        good = (formed
                and teach[1] >= 0.9
                and getattr(self, "_last_motion_x", None) is not None
                and self._last_motion_x <= self.STILL_X
                and self._churn_now() == 0.0)
        if lock is None:
            if not good or self.current_amp <= 0:
                return False
            lock = self._fixed_lock = {"amp": self.current_amp, "since": now,
                                       "hits": 0, "locked": False,
                                       "bad_since": None, "bad": 0}
        if abs(self.current_amp - lock["amp"]) > 1e-6:
            self._fixed_lock = None  # explicit/manual drive changes invalidate it
            return False
        if good:
            lock["hits"] += 1
            lock["bad_since"], lock["bad"] = None, 0
            clear = self.even is not None and self.even >= self.EVEN_CLEAR
            if lock["hits"] >= 3 and now - lock["since"] >= (self.CONFIRM_CLEAR if clear else self.CONFIRM_SECS):
                if not lock["locked"]:
                    if self.verbose:
                        print(f"  === LOCKED: {self.freq:.1f}Hz at {lock['amp']:.4f}; no amplitude probing ===")
                    self._count("locked")
                lock["locked"] = True
        elif teach is not None:
            # While confirming, motion ends it at once. A dip in definition alone
            # just doesn't count: the score is noisy and full was already seen here.
            if not lock["locked"] and (self._last_motion_x is None
                                       or self._last_motion_x > self.STILL_X
                                       or self._churn_now() > 0.0):
                self._fixed_lock = None
                return False
            if lock["bad_since"] is None:
                lock["bad_since"] = now
            lock["bad"] += 1
            if lock["bad"] >= 4 and now - lock["bad_since"] >= 10.0:
                self._fixed_lock = None
                self._hold = None
                if teach[0] < self.FORMED[0]:
                    # The pattern is gone: the same evidence ends its ceiling.
                    self._full_at = None
                    self._low_since, self._low_count = None, 0
                if lock["locked"]:
                    if self.verbose:
                        print("  === LOCK RELEASED: sustained loss; searching again ===")
                    self._count("lost")
                return False
        self._a = 0.0
        self._resolved = lock["locked"]
        self.on_peak = lock["locked"]
        self._map_target = (lock["amp"], float(self.dishmap.value()[self.dishmap.idx(lock["amp"])]))
        self._hold = ({"amp": lock["amp"], "food0": self._map_target[1],
                       "since": self._nudges, "sign": 0} if lock["locked"] else None)
        self._apply(lock["amp"], now)
        return True

    def _back_off_motion(self, now, teach):
        """Measured motion takes priority over a fitted target or old goal.

        Require image motion as well as low stillness so a noisy flow verdict
        alone cannot push a quiet dish down. One bad answer pauses; repeated
        bad answers reduce drive, one bounded step per completed answer.
        """
        mx = getattr(self, "_last_motion_x", None)
        moving = (teach is not None and teach[1] < 0.5
                  and mx is not None and mx > self.STILL_X)
        self._motion_bad = self._motion_bad + 1 if moving else 0
        if not moving:
            return False
        self._fixed_lock = None
        self._hold = None
        self._resolved = False
        step = max(self.step_min, self.step_max / 3.0) if self._motion_bad >= 2 else 0.0
        target = max(self.amp_min, self.current_amp - step)
        self._a = target - self.current_amp
        self.on_peak = False
        self._apply(target, now)
        if self.verbose:
            print(f"  [MOTION] motion {mx * 100:.0f}%, stillness {teach[1]:.2f}: "
                  f"{'reducing drive' if step else 'checking before reducing'} "
                  f"{self.current_amp:.4f} -> {target:.4f}")
        return True

    @property
    def confirmed_best(self):
        """(amp, worth) the green line shows, or None: see DishMap.confirmed_best."""
        return self.dishmap.confirmed_best() if self.dishmap is not None else None

    def panel_state(self):
        """What the learner is doing, for the display."""
        p = self.policy.p
        sig = self.step_max * max(self.policy.SIG_FLOOR, math.exp(float(p["log_sig"][0])))
        names = [("climb (nothing formed)", 0), ("keep going if it helped", 6),
                 ("toward home", 9), ("moving -> back off", 14),
                 ("no definition -> up", 15)]
        return {
            "phase": self._phase,
            "amp": self.current_amp,
            "nudge": self._a,
            "sigma": sig,
            "updates": self.policy.updates,
            "teacher": self._last_teacher,
            "drift": float(np.mean(self._drift[-5:])) if self._drift else None,
            "travel": float(np.mean(self._travel[-5:])) if self._travel else None,
            "activity": float(np.mean([s[0] for s in self._sense[-10:]])) if self._sense else None,
            "motion_x": getattr(self, "_last_motion_x", None),
            "flow": getattr(self, "_last_flow", None),
            "flow_check": self.flow_check,
            "noise": getattr(self, "_mot_base", None),
            "still_x": self.STILL_X, "moving_x": self.MOVING_X,
            "calib": self.calib,
            "topo": None,
            "rewards": list(self._rewards[-80:]),
            "amps": [a for a, _s in self.results[-80:]],
            "weights": [(n, float(p["w_lin"][i])) for n, i in names],
            "on_peak": self.on_peak,
            "step_max": self.step_max,
            "home": (self._home() or (None, 0.0))[0],
            "codex": (dict(self.codex.get(self.freq) or {}) if self.codex is not None else None),
            "holding": self._hold is not None,
            "dial": self._dial_state(),
            "settle_spread": self.SETTLE_SPREAD * self.step_max,
            "settle_fed": self.SETTLE_FED,
            "stopped": bool(self.found),
            "tally": self.tally_text(),
            "map": ({"amps": [float(x) for x in self.dishmap.amps],
                     "value": [float(x) for x in self.dishmap.value()],
                     "curves": ([[float(x) for x in c] for c in self.dishmap.curves()[:2]]
                                if self.dishmap.curves() is not None else None),
                     "n": [float(x) for x in self.dishmap.n],
                     "avoid": [bool(x) for x in self.dishmap.avoid],
                     "goal": (dict(self.dishmap.goal) if self.dishmap.goal else None),
                     "anchored": getattr(self, "_anchored", 0) > 0,
                     "target": self._map_target[0] if self._map_target else None,
                     "worth": self._map_target[1] if self._map_target else None,
                     "taste": self._taste, "resolved": self._resolved}
                    if self.dishmap is not None else None),
        }

    def _features(self, resp, now):
        base = self._baseline_score or 0.0
        scale = self.scale
        lifted = max(0.0, min(1.0, (resp - base) / scale))
        h = self._hist[-4:] if self._hist else []
        while len(h) < 4:
            h = [(0.0, 0.0)] + h
        a1, d1 = h[-1]; a2, d2 = h[-2]; a3, d3 = h[-3]
        a1, a2, a3 = a1 / self.step_max, a2 / self.step_max, a3 / self.step_max
        d1, d2, d3 = (max(-1.0, min(1.0, d / scale)) for d in (d1, d2, d3))
        # Where to be pulled back to: this visit's paid centre ("home") once
        # there is one, else what the map remembers of this frequency.
        home = self._home()
        peak = self.memory.best_amp(self.freq, now, self.amp_lock_min, self.amp_max)
        if home is not None:
            to_peak = max(-1.0, min(1.0, (home[0] - self.current_amp) / (4 * self.step_max)))
            conf = home[1]
        elif peak is not None and self._lifted(peak[1]):
            to_peak = max(-1.0, min(1.0, (peak[0] - self.current_amp) / (4 * self.step_max)))
            conf = peak[2]
        else:
            to_peak, conf = 0.0, 0.0
        known = 1.0 if conf > 0.3 else 0.0
        t = self._last_teacher
        x = np.array([
            (1.0 - lifted) * (1.0 - known),       # 0  nothing formed, nowhere known
            resp / scale,                         # 1  how high we are
            d1, d2,                               # 2,3 last score changes
            a1, a2,                               # 4,5 last nudges
            a1 * d1,                              # 6  did the last nudge help
            a2 * d2,                              # 7  ... and the one before
            self.current_amp / self.amp_max,      # 8  where we are
            to_peak,                              # 9  toward home / remembered best
            conf,                                 # 10 how sure that is
            min(1.0, self._noise / scale * 10),   # 11 how noisy the score is
            d1 - d2,                              # 12 are gains shrinking
            a3 * d3,                              # 13 further back
            max(0.0, min(1.0, (0.7 - t[1]) / 0.7)),   # 14 the shape is moving (too loud)
            max(0.0, min(1.0, (0.6 - t[0]) / 0.6)),   # 15 no definition (too quiet)
        ], dtype=float)
        return x

    def _on_answer(self, now):
        tail = np.asarray(self._resp[-self.ANSWER_FRAMES:], dtype=float)
        resp = float(tail.mean()) if tail.size else float(self._pre_score or 0.0)
        self.current_amp = self._target_amp
        secondary = getattr(self, "second_tone", None)
        if secondary is not None and secondary.answer(self, now, resp):
            return
        if tail.size >= 3:
            self._noise = 0.8 * self._noise + 0.2 * max(float(tail.std()), 1e-3)
        # Music in the water: the carrier holds and nothing is filed, because
        # the music caused whatever changed. The score lags a change by about
        # one answer, so the first answer after the music stops only settles.
        if self.music_in_water or self._music_settling:
            self._music_settling = self.music_in_water
            self._apply(self.current_amp, now)
            return
        # A dial in progress takes the answer: the note caused whatever
        # changed, so neither the map, recent carrier memory, nor baseline may
        # learn from it. WAIT may return False while finding the carrier.
        if self._dial is not None and self._on_dial_answer(now, resp):
            return
        self.memory.add(now, self.freq, self.current_amp, resp)
        self.results.append((self.current_amp, resp))
        self.scale = max(self.scale, 0.8 * resp)
        self._floor(resp)
        pre = self._pre_score if self._pre_score is not None else resp
        delta = resp - pre
        lifted = self._lifted(resp)

        # ── learn: this answer is a reward for the last few nudges ──
        at_ceiling = self.current_amp >= self.amp_max - 1e-6
        at_floor = self.current_amp <= self.amp_min + 1e-6
        base = self._baseline_score or 0.0
        teach = self._teacher(resp)
        if teach is not None:
            # Definition x stillness: killed by rings on one side and by the
            # shape moving on the other. Only a pattern that is there AND
            # holds survives both -- the physics rule, as a number.
            definition, stillness = teach
            self._last_teacher = teach
            # How good the pattern is, against the best this visit has seen
            # (a 3-answer running mean, so one lucky spike does not set the
            # bar). Drift cannot see a splash -- the peaks the camera tracks
            # stay put while the surface breaks up -- but the score declines
            # above the good range, and this is where that enters.
            self._score_hist.append(resp)
            self._score_hist = self._score_hist[-400:]
            sh = self._score_hist
            best3 = max((sum(sh[i - 2:i + 1]) / 3.0 for i in range(2, len(sh))), default=resp)
            quality = max(0.0, min(1.0, resp / max(best3, 1e-6)))
            # ... minus a small charge for moving. Where the water does not
            # care (a plateau), the best thing to do is stop moving -- nudges
            # shrink, sigma shrinks, the amplitude settles. Where it does
            # care, the edges outweigh the charge and push it back inside.
            pre_formed = self._formed(self._pre_def if self._pre_def is not None else 0.0)
            r = self._food(resp, definition, stillness) \
                - self.ACTION_COST * abs(self._a) / self.step_max \
                * (1.0 + self.LEAP_COST * pre_formed)
            act = float(np.mean([s[0] for s in self._sense[-10:]])) if self._sense else 0.0
            mx = getattr(self, "_last_motion_x", None)
            fv = self._last_flow
            teacher_note = (f"def={definition:.2f} still={stillness:.2f} "
                            + (f"motion={mx * 100:.0f}% " if mx is not None else "")
                            + (f"flow={fv[0]:.2f}/{fv[1]:.1f}px"
                               + f"/skel {fv[3]:.2f}"
                               + (f" {fv[4].upper()}" if fv[2] < 0.5 else "")
                               + ("" if self.flow_check else "(off)") + " " if fv is not None else "")
                            + f"act={act:.3f}")
            self._drift = []
            self._travel = []
        else:
            # No detector wired in (offline harness): fall back to the score
            # above the resting dish on the rig's own scale.
            r = max(-0.5, min(1.5, (resp - base) / self.scale))
            teacher_note = ""
        self._sense = []
        # ── the codex: fold this answer into the number for this frequency ──
        food = self._food(resp, teach[0], teach[1]) if teach is not None \
            else self._food(resp, max(0.0, min(1.0, (resp - base) / (0.25 * self.scale))), 1.0)
        if at_ceiling:
            food = 0.0
        cdx = self.codex.update(self.freq, self.current_amp, food, self.step_max) \
            if self.codex is not None else None
        if at_ceiling and self._a > 0:
            r = -1.0                    # pushed into the ceiling: never good
        if at_floor and self._a < 0:
            r = -0.5                    # pushed into silence: not a place to be
        self._rewards.append(r)
        if self._x is not None:
            self._pending.append((self._x, self._a, len(self._rewards) - 1,
                                  3.0 * self._noise / self.scale,
                                  getattr(self, "_sig_used", None)))
        self._flush_pending(final=False)
        adv = None
        self._hist.append((self._a, delta))
        self._hist = self._hist[-8:]

        # ── reflexes: the body, not the mind ──
        forced = None
        self._q_hist.append((self.current_amp, food if teach is not None else max(0.0, r)))
        pre_r = self._rewards[-2] if len(self._rewards) > 1 else r
        if not lifted and self.current_amp >= self.amp_max - 1e-6 \
                and not any(s > (self._baseline_score or 0.0) + 0.25 * self.scale
                            for _t, _f, _a, s in self.memory._rows[-12:]
                            if abs(_f - self.freq) < 0.6):
            self.found = True; self.not_found = True
            self.best_amp = 0.0; self.current_amp = self._target_amp = 0.0
            if self.verbose:
                print(f"\n  === RESONANCE NOT FOUND at {self.freq:.1f}Hz (nothing "
                      f"lifted off rest up to amp {self.amp_max:.2f}) — tone off ===\n")
            return
        base = self._baseline_score or 0.0
        if teach is not None:
            # Judged by the teacher -- and only by DEFINITION. "Go back" means
            # the pattern is gone, not that a noisy stillness reading dipped:
            # keyed to the reward, this reflex fired on jitter inside a
            # perfectly good window and yanked the drive to its edges.
            definition = teach[0]
            pre_def = getattr(self, "_pre_def", None)
            pre_def = pre_def if pre_def is not None else definition
            self._pre_def = definition
            if pre_def > 0.6 and definition < 0.3 and abs(self._a) > 1e-6:
                forced = -self._a      # the pattern just collapsed: go back
            bq = self._best_q()
            if forced is None and definition < 0.3 and bq is not None \
                    and bq[1] > 0.3 and bq[0] >= self.amp_lock_min \
                    and abs(bq[0] - self.current_amp) > self.step_max:
                gap = bq[0] - self.current_amp
                forced = max(-self.step_max, min(self.step_max, gap))
        else:
            real = pre > base + 0.25 * self.scale
            if real and resp < 0.5 * pre and abs(self._a) > 1e-6:
                forced = -self._a      # a real pattern just collapsed: go back
            # Far from where this frequency was good, and the score is bad:
            # head back toward where it was good. What a hand on the knob
            # does -- "it was great at 0.35, now it is sloshing at 0.6".
            known = self.memory.best_amp(self.freq, now, self.amp_lock_min, self.amp_max)
            if forced is None and known is not None \
                    and known[1] > base + 0.25 * self.scale \
                    and resp < 0.5 * known[1] \
                    and abs(known[0] - self.current_amp) > self.step_max:
                gap = known[0] - self.current_amp
                forced = max(-self.step_max, min(self.step_max, gap))
        if at_ceiling:
            # Never hold the ceiling itself (that is the splash point), but
            # do not bounce a full step off it either: if the pattern is not
            # fully formed even here, the best this ceiling allows is just
            # below it. Step down two tastes; the map is told the top bin
            # is off limits, so its best settles right under the ceiling.
            forced = -2.0 * self.TASTE * self.step_min
            if self.dishmap is not None:
                self.dishmap.ceiling = True
            if not getattr(self, "_said_ceiling", False):
                self._said_ceiling = True
                if self.verbose:
                    d_now = teach[0] if teach is not None else 0.0
                    print(f"\n  === CEILING: {self.freq:.1f}Hz reaches the amp ceiling {self.amp_max:.2f} "
                          f"with definition {d_now:.2f} — the pattern needs more drive than the "
                          f"ceiling allows tonight; holding just below it. Raise the Amp ceiling in "
                          f"the start dialog if the dish can take it ===\n")
        # No reflex at the floor. It kicked the drive a full step up ("never
        # hold silence") -- but this learner's floor is the Lock floor, not
        # silence, and on 2026-10-14 at 42 Hz the floor (0.06) WAS the best
        # place: formed, least motion. The kick threw it off its best to
        # 0.12 every few answers. A truly silent floor needs no reflex: it
        # is worth nothing and the map moves up by itself.

        # ── the map of the dish decides ──
        # Every answer refines the map; the drive goes to the map's best
        # (big moves when far, small when near), and at the best it tastes
        # either side so the neighbours' estimates stay fresh. A collapse
        # or a splash drops a bin's worth and the best moves; nothing here
        # reacts to a single reading with a leap.
        definition_now = teach[0] if teach is not None \
            else max(0.0, min(1.0, (resp - base) / (0.25 * self.scale)))
        self._lost = self._lost + 1 if definition_now < 0.5 else 0
        taste = self._taste
        # A splash wipes the pattern out, so its definition falls under the
        # formed gate -- but it is not rings: the water is churning. Filed as
        # rings it walled off everything BELOW it (the safe side) and left
        # only up. It is judged on the frame change itself, not the
        # flow-limited stillness: on a faint dish the flow reads noise as
        # travel (still=0.00 at 4% motion), and a quiet faint answer must
        # never read as a splash.
        formed_now = self._formed(definition_now) > 0.0
        mx = getattr(self, "_last_motion_x", None) if teach is not None else None
        moving_now = teach is not None and (
            (formed_now and teach[1] < 0.5 and mx is not None and mx > self.STILL_X)
            or (not formed_now and mx is not None and mx >= self.MOVING_X))
        self.dishmap.update(self.current_amp, food,
                            gone=not formed_now and not moving_now,
                            moving=moving_now,
                            definition=definition_now,
                            stillness=(teach[1] if teach is not None else 1.0),
                            crisp=max(0.0, min(1.0, (resp - base) / (self.DEF_FULL * self.scale))))
        if self._local_carrier_step(now, teach):
            self._pre_score = resp
            self._save_map()
            return
        target, worth, _k = self.dishmap.target(self._map_target[0] if self._map_target else None)
        # The goal: if the best the map can find now is far below what this
        # frequency has achieved, do not wander -- go back to where it was
        # achieved and wait there, tasting. A goal that does not come back
        # after a dozen answers is doubted (halved) so different water
        # cannot hold the drive hostage to old glory.
        g = self.dishmap.goal
        if g is not None and g["worth"] >= self.SETTLE_FOOD and worth < 0.25 * g["worth"] \
                and self.amp_min <= g["amp"] <= self.amp_max:
            self._anchored = getattr(self, "_anchored", 0) + 1
            if self._anchored == 1 and self.verbose:
                print(f"\n  === GOAL: {self.freq:.1f}Hz has been worth {g['worth']:.2f} at amp={g['amp']:.3f} "
                      f"(still {g['still']:.2f}, crisp {g['crisp']:.2f}); the best now is {worth:.2f} — "
                      f"going back to {g['amp']:.3f} to wait for it ===\n")
            if self._anchored > 12 and abs(self.current_amp - g["amp"]) <= 2 * self.TASTE * self.step_min:
                g["worth"] *= 0.5
                self._anchored = 0
                if self.verbose:
                    print(f"  [goal] not coming back at {g['amp']:.3f}; the goal is doubted (now {g['worth']:.2f})")
            target = g["amp"]; _k = self.dishmap.idx(target)
            worth = float(self.dishmap.value()[_k])
        else:
            self._anchored = 0
        self._map_target = (target, worth)
        self._save_map()
        if forced is None:
            gap = target - self.current_amp
            if abs(gap) > 2.0 * self.TASTE * self.step_min + self.dishmap.BIN:
                # The glide: half a step through rings (nothing to miss
                # below the onset), a third of a step once anything is
                # formed (a still window can be 0.03 wide and a full step
                # walked straight over it).
                cap = (self.LEAP_ON_PATTERN if self._formed(definition_now) > 0.0 else 0.5) * self.step_max
                a = max(-cap, min(cap, gap))
                # Never leave good for worse: from a place that is paying,
                # creep toward an UNVISITED best one taste at a time -- the
                # neighbour is learned before anything further is tried.
                here = self.dishmap.idx(self.current_amp)
                v_here = float(self.dishmap.value()[here])
                if v_here >= 0.5 and self.dishmap.n[_k] == 0:
                    a = max(-taste, min(taste, gap))
                self._at_best = 0
                self._taste = self.TASTE * self.step_min
                self._resolved = False
            else:
                # At the best: centre, up, centre, down -- the best bin
                # itself is re-tested every other answer. After each full
                # cycle the map is asked whether the sides differ from the
                # centre: indistinguishable -> the taste halves (finer);
                # a side better -> the best moves there and the taste
                # doubles to re-explore. Below the finest level that could
                # matter, stop adjusting -- hold exactly -- and re-check
                # only every eighth answer.
                self._at_best += 1
                phase = self._at_best % 4
                formed_here = self.dishmap.dmean[_k] >= self.FORMED[0]
                still_here = self.dishmap.smean[_k] >= 0.1
                if phase == 0 and self._at_best >= 4 and formed_here:
                    # Bisection among formed candidates, whatever their
                    # absolute worth: a side that clearly wins becomes the
                    # centre at the SAME spacing (a walk at this resolution;
                    # re-widening is what made it jump); two wins the same
                    # way is a slope, and only then does the spacing double.
                    # A tie halves the spacing -- between the points, then
                    # between those -- down to the finest level. Rings
                    # never resolve (zero equals zero trivially).
                    v = self.dishmap.value()
                    kc = self.dishmap.idx(target)
                    ku = self.dishmap.idx(target + taste); kd = self.dishmap.idx(target - taste)
                    margin = max(0.002, 0.25 * float(v[kc]))
                    up_wins = v[ku] > v[kc] + margin; down_wins = v[kd] > v[kc] + margin
                    if up_wins or down_wins:
                        way = 1 if (up_wins and v[ku] >= v[kd]) else -1
                        if way == self._last_way:
                            self._taste = min(self.TASTE * self.step_min, 2.0 * taste)
                        self._last_way = way
                        self._resolved = False
                    else:
                        self._last_way = 0
                        finer = 0.5 * taste
                        if finer >= self.dishmap.BIN:
                            self._taste = finer
                        elif still_here:
                            self._resolved = True     # geometry AND stillness: done
                        else:
                            # Formed but still moving at the finest level:
                            # nothing to resolve here -- widen and keep
                            # looking for less motion.
                            self._taste = self.TASTE * self.step_min
                if not (formed_here and still_here):
                    self._resolved = False
                if self._resolved and (self._at_best % 8) not in (1, 3):
                    off = 0.0                      # nothing finer to learn: hold exactly
                else:
                    off = 0.0 if phase in (0, 2) else (taste if phase == 1 else -taste)
                a = (target + off) - self.current_amp
        else:
            a = forced
            self._at_best = 0
        holding = self._at_best >= 4 and (worth >= self.SETTLE_FOOD
                                          or self.dishmap.dmean[_k] >= self.FORMED[0])
        if holding and self._hold is None and self.verbose:
            print(f"\n  === HOLD: the map says {self.freq:.1f}Hz balances at amp={target:.3f} "
                  f"(worth {worth:.2f}, {self.dishmap.n[_k]:.0f} visits) — holding, "
                  f"tasting ±{taste:.3f} ===\n")
        elif not holding and self._hold is not None and self.verbose:
            print(f"\n  === HOLD RELEASED at {self._hold['amp']:.3f}: the map's best moved "
                  f"to {target:.3f} ===\n")
        if holding and self._resolved and not getattr(self, "_said_resolved", False) and self.verbose:
            print(f"\n  === RESOLVED: nothing finer to learn at {target:.3f} (sides within noise "
                  f"down to ±{taste:.4f}) — holding exactly, re-checking every 8th answer ===\n")
        self._said_resolved = self._resolved
        self._hold = {"amp": target, "food0": worth, "since": self._nudges, "sign": self._taste_sign} \
            if holding else None
        if cdx is not None and holding:
            cdx["amp"] = target
            self.codex.save()

        # ── the network learns on in the background; it does not steer ──
        # (Its whisper used to offset every taste by up to half a taste, so
        # the map's own best bin was never re-measured and stale worth
        # survived. The map must taste exactly where it means to.)
        x = self._features(resp, now)
        a_nn, mean, sig = self.policy.act(x, self._rng, probe=False)
        a = max(self.amp_min - self.current_amp, min(self.amp_max - self.current_amp, a))
        probe = False
        self._x, self._a, self._sig_used = x, a, None
        self._probe = probe
        law = None

        # ── bookkeeping the rest of the finder reads ──
        peak = self.memory.best_amp(self.freq, now, self.amp_lock_min, self.amp_max)
        if peak is not None:
            self.best_amp, self.best_score, _ = peak
        if self._map_target is not None:
            self.best_amp, self.best_score = self._map_target      # the chart's "best" line
        # On the peak = sitting at the map's best (the hold).
        self.on_peak = self._hold is not None
        if self.verbose:
            print(f"  [LEARN {self._nudges:3d}] amp={self.current_amp:.4f} -> "
                  f"score={resp:.4f} ({delta:+.4f})  "
                  f"{teacher_note + '  ' if teacher_note else ''}"
                  f"r={r:+.2f}  map best={target:.3f} worth={worth:.2f} n={self.dishmap.n[_k]:.0f}  "
                  f"taste={self._taste:.4f}{' resolved' if self._resolved else ''}  next {a:+.4f}"
                  f"{'  HOLD ' + format(self._hold['amp'], '.3f') if self._hold is not None else '  (reflex)' if forced is not None else ''}"
                  )
        self._pre_score = resp
        self._apply(self.current_amp + a, now)

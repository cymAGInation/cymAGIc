"""A physics neural network for the dish: the wave equations ARE the network.

After Hughes et al., "Wave physics as an analog recurrent neural network"
(wavetorch): a wave system stepped through time is an RNN whose hidden state
is the wave field and whose weights are physical constants. Here the state is
the energy in each band of wave spacing, the update rule is the standard
reduced model of a vibrated surface, and what is learned are that model's
constants, live, from the water's own answers. No images are kept and nothing
is labelled: the teacher is the next frame.

The model, per band k of wave spacing, at drive amplitude a:

    edge waves      e_k = b_k a^2
                    The wall's meniscus is forced at the drive frequency; its
                    waves follow the drive at once and in proportion to it,
                    so their energy goes as a^2. No threshold.

    Faraday waves   dn_k/dt = 2 (c_k a - d_k) n_k - 2 g_k n_k^2 + s
                    A pumped, damped oscillator (Mathieu), averaged over the
                    fast oscillation: the drive pumps the mode (c_k a), the
                    water damps it (d_k), and the mode's own size holds it
                    back (g_k). Below the threshold a* = d_k / c_k the mode
                    dies away; above it, it grows from the seed s to
                    n = (c_k a - d_k) / g_k, slowly near the threshold.

    what is seen    y_k = e_k + n_k   (band energy over the silent dish's)

So b, c, d, g are the weights, a few per band, each a named physical
constant. They are fitted by predicting each frame's band energies from the
frame before and the drive in between, and correcting on the error. The two
kinds of wave are told apart by how they BEHAVE (one follows the drive at
once, one has a threshold and takes its time), not by a spacing or a mark
chosen by hand.

It grades itself against the plainest possible witness, "nothing will
change": skill = 1 - (its error / that error). Above zero means the physics
is predicting the water better than assuming it stays as it is. Until that
holds on the real dish, nothing here should steer anything.
"""
import math

import numpy as np


class WavePNN:
    K = 16                  # bands of wave spacing, log-spaced
    LOOK_S = 0.5            # one look: this long of frames, averaged
    FORGET = 0.999          # least squares forgets slowly, so the water can change
    SEED = 1e-3             # the noise a mode grows from, in silent-dish units
    AFTER_STEP_S = 4.0      # "after a step": this long after the drive changes

    def __init__(self, n_bins, lo_bin=2, hi_bin=None):
        hi_bin = hi_bin or n_bins - 1
        edges = np.unique(np.round(np.geomspace(lo_bin, hi_bin, self.K + 1)).astype(int))
        self.edges = edges
        self.k = len(edges) - 1
        self.models = {}            # per drive frequency: its own constants
        self.prev = None            # (t, y, amp, freq)
        self.latest = None

    # ── the bands ──
    def bands(self, profile, silent):
        """Band energies as the excess over the silent dish, in its units."""
        p = np.add.reduceat(np.asarray(profile, float), self.edges[:-1])[:self.k]
        s = np.add.reduceat(np.asarray(silent, float), self.edges[:-1])[:self.k]
        return np.clip(p / np.maximum(s, 1e-12) - 1.0, 0.0, None)

    def _model(self, freq):
        key = round(float(freq), 1)
        m = self.models.get(key)
        if m is None:
            k = self.k
            m = self.models[key] = dict(
                b=np.zeros(k), c=np.full(k, 5.0), d=np.full(k, 1.0), g=np.full(k, 0.05),
Pb=np.full(k, 1e6),
                theta=np.tile([5.0, 1.0, 0.05], (k, 1)), P=np.tile(np.eye(3) * 100.0, (k, 1, 1)),
                err=None, err0=None, step_err=None, step_err0=None, seen=0)
        return m

    # ── the physics step: this is the network's forward pass ──
    @staticmethod
    def step(n, amp, dt, c, d, g, seed):
        """Faraday energy one time step on, by the amplitude equation
        dn/dt = r n - 2 g n^2 with r = 2 (c a - d): its exact (logistic)
        solution, so no time step can overshoot. The growth in one frame is
        bounded (a mode cannot grow or die by more than e^5 between two
        looks), which keeps a badly fitted constant from predicting infinity."""
        r = 2.0 * (c * amp - d)
        n = np.asarray(n, dtype=float) + seed * dt
        x = np.clip(r * dt, -5.0, 5.0)
        grow = np.exp(x)
        small = np.abs(r) < 1e-9
        ratio = np.where(small, dt, (grow - 1.0) / np.where(small, 1.0, r))   # (e^{rt} - 1) / r
        return n * grow / (1.0 + 2.0 * g * n * ratio)

    def observe(self, profile, silent, amp, freq, t):
        """One frame. Returns the reading (also kept as .latest), or None on
        the first frame, after a gap, or with the tone off."""
        # One look is the mean over LOOK_S of camera frames at one drive: the
        # camera films the wave off-rate, so single frames flicker with the
        # strobe beat, and a rate read off that flicker is not the water's.
        amp, freq = float(amp), float(freq)
        buf = getattr(self, "_buf", None)
        if buf is None or abs(buf[1] - amp) > 1e-9 or abs(buf[2] - freq) > 0.05 or t - buf[4] > 1.0:
            buf = self._buf = [t, amp, freq, [], t]
        buf[3].append(self.bands(profile, silent))
        buf[4] = t
        if t - buf[0] < self.LOOK_S or len(buf[3]) < 2:
            return self.latest
        y = np.mean(buf[3], axis=0)
        t = 0.5 * (buf[0] + t)
        self._buf = None
        prev, self.prev = self.prev, (t, y, amp, freq)
        if prev is None or abs(prev[3] - freq) > 0.05:
            self._changed = t                      # a new frequency: start over
            return None
        t0, y0, a0, _f = prev
        dt = t - t0
        if abs(amp - a0) > 1e-9:
            self._changed = t
        changed = getattr(self, "_changed", t)
        if dt <= 0 or dt > 3.0 or amp <= 0:
            return self.latest
        m = self._model(freq)
        b, c, d, g = m["b"], m["c"], m["d"], m["g"]
        # Forward: split the last frame into its two kinds of wave, step the
        # Faraday part by the physics, add the edge part at the new drive.
        n0 = np.clip(y0 - b * a0 * a0, 0.0, None)
        n1 = self.step(n0, amp, dt, c, d, g, self.SEED)
        pred = b * amp * amp + n1
        err = y - pred
        err0 = y - y0                              # "nothing will change"
        # Backward: each constant's share of the error, by the equation's own
        # derivatives (one step), normalised so no band outshouts another.
        scale = 1.0 + y
        e = err / scale
        if abs(amp - a0) > 1e-9:
            # The drive just changed. What changed WITH it, within this one
            # frame, is the edge waves' doing: they follow the drive at once,
            # and the Faraday pattern cannot (it grows and dies at its own
            # rate). So a step teaches b, and only b. Bigger steps count for
            # more; a step lost in the camera's noise teaches nothing.
            # Fitted by least squares over the steps seen (one unknown per
            # band), each step weighted against the camera's noise.
            da2 = amp * amp - a0 * a0
            wgt = 1.0 / (0.02 * scale) ** 2
            pb = m["Pb"]
            gain = pb * da2 * wgt / (1.0 + wgt * da2 * da2 * pb)
            # ... less what the Faraday pattern itself did in that frame, by
            # the model as it stands (well above threshold it moves fast).
            b += gain * ((y - y0) - (n1 - n0) - b * da2)
            pb *= 1.0 - gain * da2
            np.maximum(b, 0.0, out=b)
        else:
            # The drive is steady. Whatever is still changing is the Faraday
            # pattern growing or dying, and the amplitude equation is linear
            # in its constants: the growth rate seen this frame,
            #     r = (n1 - n0) / (2 dt n0)  =  c a - d - g n0,
            # is a straight-line fit in (a, -1, -n0). So they are fitted by
            # recursive least squares, one small problem per band, weighted by
            # how far the mode stands above the camera's noise (a rate read
            # off almost nothing is almost nothing). No step size to choose.
            n1 = np.clip(y - b * amp * amp, 0.0, None)
            noise = 0.02 * scale
            ok = n0 > 3.0 * noise
            if ok.any():
                r = (n1 - n0) / (2.0 * dt * np.maximum(n0, 1e-9))
                x = np.stack([np.full(self.k, amp), -np.ones(self.k), -n0], axis=1)    # (k, 3)
                wgt = np.where(ok, np.minimum((n0 / noise) ** 2 * dt * dt, 1e4), 0.0)
                th, P = m["theta"], m["P"]
                Px = np.einsum("kij,kj->ki", P, x)
                gain = Px * (wgt / (self.FORGET + wgt * np.einsum("ki,ki->k", x, Px)))[:, None]
                th += gain * (r - np.einsum("ki,ki->k", x, th))[:, None]
                P -= np.einsum("ki,kj->kij", gain, Px)
                P /= self.FORGET
                np.maximum(th, [0.0, 1e-3, 1e-6], out=th)
                c[:], d[:], g[:] = th[:, 0], th[:, 1], th[:, 2]
        # The scoreboard.
        # Scored only where there are waves: in an empty band both witnesses
        # are guessing at the camera's noise.
        lit = np.maximum(y, y0) > 3.0 * 0.02 * scale
        if not lit.any():
            lit = np.ones(self.k, bool)
        ae = float(np.mean(np.minimum(np.abs(e[lit]), 10.0)))
        ae0 = float(np.mean(np.minimum(np.abs((err0 / scale)[lit]), 10.0)))
        def ema(name, v, rate=0.02):
            m[name] = v if m[name] is None else m[name] + rate * (v - m[name])
        ema("err", ae); ema("err0", ae0)
        if t - changed <= self.AFTER_STEP_S:
            ema("step_err", ae, 0.05); ema("step_err0", ae0, 0.05)
        m["seen"] += 1
        # What the fitted physics says about now.
        n_now = np.clip(y - b * amp * amp, 0.0, None)
        edge_now = b * amp * amp
        lead = int(np.argmax(n_now)) if n_now.any() else None
        threshold = None
        if lead is not None and c[lead] > 1e-6:
            threshold = float(d[lead] / c[lead])
        far, edg = float(n_now.sum()), float(edge_now.sum())
        self.latest = dict(
            faraday=far, edge=edg, share=far / (far + edg + self.k),
            threshold=threshold,
            above=None if threshold is None or threshold <= 0 else (amp - threshold) / threshold,
            growth=None if lead is None else float(2.0 * (c[lead] * amp - d[lead])),
            skill=self._skill(m["err"], m["err0"]),
            step_skill=self._skill(m["step_err"], m["step_err0"]),
            seen=m["seen"])
        return self.latest

    @staticmethod
    def _skill(err, err0):
        if err is None or err0 is None or err0 <= 1e-9:
            return None
        return 1.0 - err / err0

    def status(self):
        s = self.latest
        if s is None:
            return "PNN: watching"
        pct = lambda v: "-" if v is None else f"{100 * v:+.0f}%"
        thr = "-" if s["threshold"] is None else f"{s['threshold']:.3f}"
        return (f"PNN: Faraday share {100 * s['share']:.0f}%  threshold {thr} (now {pct(s['above'])} above)"
                f"  predicts the water {pct(s['skill'])} better than 'no change'"
                f" ({pct(s['step_skill'])} after a step)  {s['seen']} looks")

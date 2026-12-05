"""The witness: it learns to see the dish from the dish, and improves itself
against the water. Nothing is labelled, no pictures are kept, and nobody picks
its readings.

Three parts, all running on the live stream in bounded memory:

  SEEING      A picture of "where the waves are and how strong" (the dish's
              fine texture, sign-free so the strobe's half-cycles look alike,
              over the silent dish) is reduced to a few numbers by components
              the witness finds for itself as it watches (incremental PCA).
              These are the dish's own shapes, not ones chosen for it.

  PREDICTING  A pool of candidates each predict the next look from the last
              look and the drive. One of them is always "nothing will
              change"; one remembers what the dish looked like the last time
              it was driven this way; the rest are learned responses to the
              drive, each with different settings.

  IMPROVING   The water grades every prediction. Every so often the worst
              learned candidate is replaced by a changed copy of the best
              one. The champion is whichever candidate the water has been
              proving right. Because "nothing will change" is always in the
              pool, the champion can never be worse than that: when the
              witness has learned nothing yet, it says so.

A look is LOOK_S of frames at one unchanged drive, averaged: single frames
flicker with the strobe beat.
"""
import math

import cv2
import numpy as np


class _NoChange:
    name = "nothing will change"
    learned = False
    def predict(self, z, a0, a1, f, dt): return z
    def learn(self, z, a0, a1, f, dt, z1): pass


class _Landscape:
    """What the dish looked like the last time it was driven like this."""
    name = "it will look as it did at this drive before"
    learned = False
    def __init__(self): self.seen = {}
    def _key(self, a, f): return (round(f, 1), int(round(a / 0.004)))
    def predict(self, z, a0, a1, f, dt):
        m = self.seen.get(self._key(a1, f))
        return z if m is None else m
    def learn(self, z, a0, a1, f, dt, z1):
        k = self._key(a1, f)
        m = self.seen.get(k)
        self.seen[k] = z1.copy() if m is None else m + 0.2 * (z1 - m)
        if len(self.seen) > 4000:
            self.seen.pop(next(iter(self.seen)))


class _Response:
    """A learned response: the change over one look as a linear function of
    the state and the drive, fitted by recursive least squares. `forget` is
    how fast old water is forgotten, `prior` how sure it starts out."""
    learned = True
    def __init__(self, k, forget, prior):
        self.forget, self.prior = float(forget), float(prior)
        self.m = k + 5
        self.W = np.zeros((k, self.m))
        self.P = np.eye(self.m) * self.prior
    @property
    def name(self): return f"learned response (forget {1 - self.forget:.3f}, prior {self.prior:g})"
    def _phi(self, z, a0, a1, f):
        return np.concatenate([z, [a1, a1 * a1, a1 - a0, f / 100.0, 1.0]])
    def predict(self, z, a0, a1, f, dt):
        return z + self.W @ self._phi(z, a0, a1, f)
    def learn(self, z, a0, a1, f, dt, z1):
        x = self._phi(z, a0, a1, f)
        Px = self.P @ x
        gain = Px / (self.forget + x @ Px)
        self.W += np.outer((z1 - z) - self.W @ x, gain)
        self.P = (self.P - np.outer(gain, Px)) / self.forget
        self.P = 0.5 * (self.P + self.P.T)
        if not np.isfinite(self.P).all() or np.trace(self.P) > 1e9:
            self.P = np.eye(self.m) * self.prior          # blown up: start its certainty over
    def child(self, rng):
        """A changed copy: same learning so far, different settings."""
        c = _Response(self.W.shape[0], 1 - (1 - self.forget) * math.exp(rng.normal(0, 0.7)),
                      self.prior * math.exp(rng.normal(0, 1.0)))
        c.forget = float(np.clip(c.forget, 0.9, 0.9999))
        c.W = self.W.copy()
        c.P = np.eye(c.m) * c.prior
        return c


class Witness:
    GRID = 24               # the texture picture is GRID x GRID
    K = 12                  # numbers a look is reduced to
    LOOK_S = 0.5
    EVOLVE_EVERY = 120      # looks between replacing the worst candidate (about a minute)
    AFTER_STEP_S = 4.0

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.silent = None          # the silent dish's texture picture (running mean)
        self.silent_n = 0
        self.mean = None            # running mean look, for the components
        self.V = None               # (K, GRID*GRID) components, learned
        self.n_looks = 0
        self.pool = [_NoChange(), _Landscape(),
                     _Response(self.K, 0.99, 10.0), _Response(self.K, 0.999, 10.0),
                     _Response(self.K, 0.99, 0.1), _Response(self.K, 0.9995, 1.0)]
        self.err = [None] * len(self.pool)
        self.step_err = [None] * len(self.pool)
        self.generation = 0
        self.prev = None            # (t, z, amp, freq)
        self.latest = None
        self._buf = None
        self._changed = 0.0
        self.view = None

    # ── seeing ──
    def texture(self, crop):
        g = np.asarray(crop, dtype=np.float32)
        hp = g - cv2.GaussianBlur(g, (0, 0), g.shape[0] / 8.0)
        return cv2.resize(np.abs(hp), (self.GRID, self.GRID), interpolation=cv2.INTER_AREA).ravel()

    def _components(self, x):
        """Candid covariance-free incremental PCA: the dish's own shapes,
        updated one look at a time, no pictures stored."""
        self.n_looks += 1
        n = self.n_looks
        self.mean = x.copy() if self.mean is None else self.mean + (x - self.mean) / min(n, 500)
        u = x - self.mean
        if self.V is None:
            self.V = np.zeros((self.K, x.size))
        rate = max(1.0 / n, 0.002)
        for i in range(self.K):
            v = self.V[i]
            norm = np.linalg.norm(v)
            if norm < 1e-9:
                # An empty component takes the first thing left over for it.
                if np.linalg.norm(u) > 1e-9:
                    v[:] = u
                break
            v += rate * ((u @ v) / norm * u - v)
            unit = v / (np.linalg.norm(v) + 1e-12)
            u = u - (u @ unit) * unit
        units = self.V / (np.linalg.norm(self.V, axis=1, keepdims=True) + 1e-12)
        return units @ (x - self.mean)

    # ── per frame ──
    def observe(self, crop, amp, freq, t, view=None, mixed=False):
        if view != self.view:                     # a moved mask is a different picture
            keep_pool = self.pool
            self.__init__()
            self.pool = keep_pool
            self.view = view
        amp, freq = float(amp), float(freq)
        tex = self.texture(crop)
        if amp <= 0 and not mixed:
            self.silent_n += 1
            self.silent = tex.copy() if self.silent is None else \
                self.silent + (tex - self.silent) / min(self.silent_n, 50)
        if self.silent is None or self.silent_n < 8 or mixed:
            return self.latest
        drive = (amp, round(freq, 2))
        if drive != getattr(self, "_drive", None):
            self._drive = drive
            self._changed = t
        buf = self._buf
        if buf is None or abs(buf[1] - amp) > 1e-9 or abs(buf[2] - freq) > 0.05 or t - buf[4] > 1.0:
            buf = self._buf = [t, amp, freq, [], t]
        buf[3].append(tex)
        buf[4] = t
        if t - buf[0] < self.LOOK_S or len(buf[3]) < 2:
            return self.latest
        scale = float(self.silent.mean()) + 1e-6
        x = (np.mean(buf[3], axis=0) - self.silent) / scale
        t_look = 0.5 * (buf[0] + t)
        self._buf = None
        z = self._components(x)
        prev, self.prev = self.prev, (t_look, z, amp, freq)
        if prev is None or self.n_looks < 20 or t_look - prev[0] > 3.0:
            return self.latest
        t0, z0, a0, f0 = prev
        dt = t_look - t0
        size = float(np.linalg.norm(z)) + 1.0
        after_step = t_look - self._changed <= self.AFTER_STEP_S
        for i, cand in enumerate(self.pool):
            try:
                guess = cand.predict(z0, a0, amp, freq, dt)
                e = float(np.linalg.norm(z - guess)) / size
                if not math.isfinite(e):
                    e = 10.0
            except Exception:
                e = 10.0
            e = min(e, 10.0)
            self.err[i] = e if self.err[i] is None else self.err[i] + 0.02 * (e - self.err[i])
            if after_step:
                self.step_err[i] = e if self.step_err[i] is None else \
                    self.step_err[i] + 0.05 * (e - self.step_err[i])
            cand.learn(z0, a0, amp, freq, dt, z)
        if self.n_looks % self.EVOLVE_EVERY == 0:
            self._evolve()
        best = int(np.argmin([e if e is not None else 1e9 for e in self.err]))
        base, base_step = self.err[0], self.step_err[0]
        skill = lambda e, b: None if e is None or b is None or b <= 1e-9 else 1.0 - e / b
        self.latest = dict(
            champion=self.pool[best].name, generation=self.generation,
            skill=skill(self.err[best], base),
            step_skill=skill(self.step_err[best], base_step),
            looks=self.n_looks, state=z,
            away_from_silent=float(np.linalg.norm(x)))
        return self.latest

    # ── improving ──
    def _evolve(self):
        learned = [i for i, c in enumerate(self.pool) if c.learned and self.err[i] is not None]
        if len(learned) < 2:
            return
        best = min(learned, key=lambda i: self.err[i])
        worst = max(learned, key=lambda i: self.err[i])
        if best == worst:
            return
        self.pool[worst] = self.pool[best].child(self.rng)
        self.err[worst] = self.err[best]          # it starts level with its parent
        self.step_err[worst] = self.step_err[best]
        self.generation += 1

    def status(self):
        s = self.latest
        if s is None:
            return "Witness: learning to see (needs the silent dish, then about 10 s of water)"
        pct = lambda v: "-" if v is None else f"{100 * v:+.0f}%"
        return (f"Witness gen {s['generation']}: best so far is \"{s['champion']}\", "
                f"{pct(s['skill'])} better than 'nothing will change' ({pct(s['step_skill'])} after a step); "
                f"{s['looks']} looks")

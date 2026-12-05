"""
A slime mold over the amplitude axis -- the resonance tuner as an organism.

Physarum polycephalum has no brain. Its network of tubes adapts by one local
rule (Tero, Kobayashi & Nakagaki 2007): each tube's conductivity D follows
the flow Q it carries,

        dD/dt = f(Q) - D

so a tube that is fed thickens and a tube that carries nothing atrophies.
The organism's "decision" is just where its body is thick.

Here the graph is the amplitude axis of one transducer: a chain of tubes,
one per amplitude bin. Food is the water's answer at the amplitude driven --
definition x stillness, the same teacher `NeuralNudger` uses (rings starve
it, the shape moving starves it, a still fully formed pattern feeds it).
The mouth (the drive) sits on the body and moves the way the flow goes:

  feed      the tubes under the mouth adapt toward f(food); a little of it
            leaks into the neighbours (an answer at 0.22 is evidence about
            0.21 and 0.23 too)
  starve    every tube everywhere thins slowly toward a thread, so a food
            source that dried up (the dish drifted) is forgotten and a
            place starved long ago is eventually re-tasted
  flow      once the mouth is on a fat tube, flow goes left or right to
            whichever neighbouring tube is thicker; the mouth follows.
            Until then the mold is foraging: the front keeps advancing the
            way it was going and retreats when the food falls -- the
            shuttle streaming of a mold that has not eaten yet
  step      as long as the body under the mouth is thin, so is the mold's
            grip: it takes full steps. On a thick tube the steps shrink.
            Nothing schedules this; it is read off the body each answer.

No gradient, no backprop, no replay: one profile over amplitude, updated
locally from live answers only. Memory across visits is the body itself,
saved per frequency and reloaded HALF thickness -- a prior about where to
look, never an authority; the water thickens or starves it in a few answers.

The codex (see nudge_controller.Codex) sits on top: one declared number
per frequency. The body decides where to go while searching; once the
recent fed answers agree on a place the codex declares it, holds it with
small tastes, tracks it, walks it off an edge, and releases it back to the
body when the water stops paying. Every answer feeds the body either way,
so the landscape keeps learning during a hold.
"""

import json
import math
import os

import numpy as np

from nudge_controller import NeuralNudger


class SlimeMoldNudger(NeuralNudger):
    BIN = 0.01                # amplitude per tube
    D_MIN = 0.05              # a thread: never been fed here
    ETA_FEED = 0.5            # how fast a fed tube adapts toward f(food)
    ETA_CUT = 1.0             # ... and how much faster it thins when starved: a place that
                              # feeds then collapses (a ghost below the onset) is worth less
                              # than one that feeds steadily, and only an asymmetry says so
    ETA_STARVE = 0.02         # slow thinning of the whole body, per answer
    FEED_SIGMA = 1.5          # bins; how far one answer's food leaks sideways
    PRIOR_BUMP = 0.25         # thickness the start amplitude is seeded with
    MEMORY_KEEP = 0.5         # how much of a saved body is believed on reload

    def __init__(self, *args, body_path=None, **kwargs):
        self.body_path = body_path
        self._store = {}
        if body_path:
            try:
                with open(body_path) as fh:
                    self._store = json.load(fh)
            except Exception:
                self._store = {}
        kwargs.setdefault("policy_path", None)
        super().__init__(*args, **kwargs)

    # ── the body ──
    def _init_state(self):
        super()._init_state()
        self.amp_min = max(self.amp_min, self.amp_lock_min)
        n = max(2, int(round((self.amp_max - self.amp_min) / self.BIN)) + 1)
        self.amps = self.amp_min + self.BIN * np.arange(n)
        self.D = np.full(n, self.D_MIN)
        self._last_food = 0.0                # last answer's food
        self._pre_food = None
        self._front = +1.0              # which way the foraging front is going
        self._move = 0.0                # the last move
        self._foods = []                # per answer, for the panel
        # Remembered body for this frequency, at half thickness.
        saved = self._store.get(self._key()) if hasattr(self, "_store") else None
        if saved:
            try:
                sa = np.asarray(saved["amps"], dtype=float)
                sd = np.asarray(saved["D"], dtype=float)
                D = np.interp(self.amps, sa, sd, left=self.D_MIN, right=self.D_MIN)
                self.D = self.D_MIN + self.MEMORY_KEEP * (D - self.D_MIN)
                self._remembered_body = True
            except Exception:
                self._remembered_body = False
        else:
            self._remembered_body = False

    def _key(self):
        return f"{self.freq:.1f}"

    def _save_body(self):
        if not self.body_path:
            return
        self._store[self._key()] = {"amps": [round(float(a), 4) for a in self.amps],
                                    "D": [round(float(d), 4) for d in self.D]}
        try:
            tmp = self.body_path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(self._store, fh)
            os.replace(tmp, self.body_path)
        except Exception:
            pass

    def _thickness(self, amp):
        """Conductivity of the body at an amplitude (interpolated)."""
        return float(np.interp(amp, self.amps, self.D))

    def _grip(self, amp):
        """How much body there is under the mouth, 0 (thread) .. 1 (fat)."""
        return max(0.0, min(1.0, (self._thickness(amp) - self.D_MIN) / (1.0 - self.D_MIN)))

    GROWTH_MU = 3.0           # tube rule steepness (Tero's type II)
    GROWTH_HALF = 0.6         # the meal that grows a tube to half its fat

    def _tube_growth(self, food):
        """The tube rule f(Q): the conductivity a tube adapts toward when it
        carries `food` (0 = rings or the shape moving, 1 = a still, fully
        formed pattern). Type II -- sigmoid in the food, rich-get-richer:
        below half a meal a tube hardly grows (0.3 -> 0.13), a formed but
        shimmering pattern grows a middling one (0.6 -> 0.61), and only a
        still one grows fat (0.9 -> 0.94). So a tube on a slightly moving
        pattern stays visibly thinner than its stiller neighbour and the
        flow keeps pulling the mouth toward the still side."""
        q = max(0.0, min(1.0, float(food))) ** self.GROWTH_MU
        k = self.GROWTH_HALF ** self.GROWTH_MU
        return q * (1.0 + k) / (q + k)

    def _feed(self, amp, food):
        w = np.exp(-((self.amps - amp) / (self.FEED_SIGMA * self.BIN)) ** 2)
        target = self._tube_growth(food)
        eta = np.where(target >= self.D, self.ETA_FEED, self.ETA_CUT)
        self.D += eta * w * (target - self.D)
        self.D += self.ETA_STARVE * (self.D_MIN - self.D)
        self.D = np.clip(self.D, 0.0, 1.0)

    def _start_search(self, now):
        super()._start_search(now)
        # The start amplitude the map or rig profile chose is a hint: seed a
        # thin bump there so the front sets off from something, not nothing.
        if not self._remembered_body:
            w = np.exp(-((self.amps - self._target_amp) / (3 * self.BIN)) ** 2)
            self.D = np.maximum(self.D, self.D_MIN + self.PRIOR_BUMP * w)
        self._front = +1.0

    # ── one answer ──
    def _on_answer(self, now):
        tail = np.asarray(self._resp[-self.ANSWER_FRAMES:], dtype=float)
        resp = float(tail.mean()) if tail.size else float(self._pre_score or 0.0)
        if tail.size >= 3:
            self._noise = 0.8 * self._noise + 0.2 * max(float(tail.std()), 1e-3)
        self.current_amp = self._target_amp
        amp = self.current_amp
        self.memory.add(now, self.freq, amp, resp)
        self.results.append((amp, resp))
        self.scale = max(self.scale, 0.8 * resp)
        self._floor(resp)
        lifted = self._lifted(resp)
        base = self._baseline_score or 0.0

        # ── food: the water's verdict on this amplitude ──
        teach = self._teacher(resp)
        if teach is not None:
            definition, stillness = teach
            self._last_teacher = teach
            food = self._food(resp, definition, stillness)
            act = float(np.mean([s[0] for s in self._sense[-10:]])) if self._sense else 0.0
            tl = self._topo_last
            note = (f"def={definition:.2f} still={stillness:.2f} "
                    + (f"lattice={tl[0]:.2f}({tl[2]:.0f} cells,{tl[3]} tubes) " if tl else "")
                    + f"act={act:.3f}")
            self._drift = []; self._travel = []
        else:
            # No detector (offline harness): definition alone, off the score.
            food = max(0.0, min(1.0, (resp - base) / (0.25 * self.scale)))
            note = ""
        self._sense = []
        at_ceiling = amp >= self.amp_max - 1e-6
        at_floor = amp <= self.amp_min + 1e-6
        if at_ceiling:
            food = 0.0                  # the ceiling is the splash point: poison
        self._foods.append(food)
        self._foods = self._foods[-400:]
        self._rewards.append(food)      # the panel's history reads this

        # ── nothing lifted anywhere up to the ceiling: not a resonance ──
        if not lifted and at_ceiling \
                and not any(s > base + 0.25 * self.scale
                            for _t, _f, _a, s in self.memory._rows[-12:]
                            if abs(_f - self.freq) < 0.6):
            self.found = True; self.not_found = True
            self.best_amp = 0.0; self.current_amp = self._target_amp = 0.0
            if self.verbose:
                print(f"\n  === RESONANCE NOT FOUND at {self.freq:.1f}Hz (nothing "
                      f"lifted off rest up to amp {self.amp_max:.2f}) — tone off ===\n")
            return

        # ── the codex: fold this answer into the number; hold, track, declare ──
        cdx = self.codex.update(self.freq, amp, food, self.step_max) \
            if self.codex is not None else None
        definition_now = teach[0] if teach is not None \
            else max(0.0, min(1.0, (resp - base) / (0.25 * self.scale)))
        self._lost = self._lost + 1 if definition_now < 0.5 else 0
        self._rewards[-1] = food
        held = self._codex_step(cdx, food, definition_now,
                                teach[1] if teach is not None else 1.0, None)

        # ── feed the body, then follow the flow ──
        self._feed(amp, food)
        grip = self._grip(amp)
        step = self.step_max * (1.0 - grip)
        step = max(self.step_min, step)
        d_left = self._thickness(amp - step)
        d_right = self._thickness(amp + step)
        pre_food = self._pre_food if self._pre_food is not None else food
        if self._move != 0.0 and food < pre_food - 0.15:
            self._front = -math.copysign(1.0, self._move)     # retreat
        if grip >= 0.5 and abs(d_right - d_left) > 0.02:
            direction = 1.0 if d_right > d_left else -1.0     # follow the flow
        else:
            # Half-fed is not fed: a tube that only ever carried a trickle
            # (rings just below onset) must not hold the front. Until the
            # mouth is on a fat tube the mold is foraging, and a forager
            # keeps going the way it was going until the food falls.
            direction = self._front
        if at_ceiling:
            direction = -1.0
        elif at_floor:
            direction = +1.0
        move = direction * step
        if held is not None:
            move = held                    # the codex holds the number
        self._front = direction
        self._pre_food = food
        self._move = move
        self._last_food = food
        self._a = move                  # what the base panel calls "nudge"
        self._save_body()

        # ── bookkeeping the rest of the finder reads ──
        k = int(np.argmax(self.D))
        self.best_amp = float(self.amps[k])
        self.best_score = float(self.D[k])
        if self._hold is not None:
            self.best_amp = self._hold["amp"]      # the chart's "best" line
        near = grip > 0.5 and abs(self.best_amp - amp) <= 2 * self.step_max
        self._peak_streak = self._peak_streak + 1 if near else 0
        was = self.on_peak
        self.on_peak = self._peak_streak >= 3 or self._hold is not None
        if self.on_peak and not was and self.verbose:
            print(f"\n  === ON PEAK: amp≈{amp:.4f} (body thickest at "
                  f"{self.best_amp:.3f}, D {self.best_score:.2f}) — holding ===\n")
        if self.verbose:
            print(f"  [MOLD {self._nudges:3d}] amp={amp:.4f} -> score={resp:.4f}  "
                  f"{note + '  ' if note else ''}food={food:.2f}  "
                  f"grip={grip:.2f} L={d_left:.2f} R={d_right:.2f}  next {move:+.4f}"
                  f"{'  HOLD ' + format(self._hold['amp'], '.3f') if self._hold is not None else ('  ON PEAK' if self.on_peak else '')}"
                  f"{'  codex=' + format(cdx['amp'], '.3f') + ' fed=' + str(cdx['fed']) if cdx is not None else ''}")
        self._pre_score = resp
        self._apply(amp + move, now)

    # ── what the display reads ──
    def status(self):
        if self._phase == "BASELINE":
            return "BASELINE"
        if self._hold is not None:
            return f"HOLD {self._hold['amp']:.3f} taste={self._move:+.3f} n={self._nudges}"
        tag = "ON PEAK" if self.on_peak else "MOLD"
        return (f"{tag} move={self._move:+.3f} grip={self._grip(self.current_amp):.2f} "
                f"food={self._last_food:.2f} n={self._nudges}")

    def panel_state(self):
        return {
            "kind": "slime",
            "phase": self._phase,
            "amp": self.current_amp,
            "move": self._move,
            "grip": self._grip(self.current_amp),
            "food": self._last_food,
            "teacher": self._last_teacher,
            "activity": float(np.mean([s[0] for s in self._sense[-10:]])) if self._sense else None,
            "calib": self.calib,
            "topo": ({"still": self._topo_last[0], "structure": self._topo_last[1],
                      "cells": self._topo_last[2], "tubes": self._topo_last[3]}
                     if self._topo_last else None),
            "body_amps": [float(a) for a in self.amps],
            "body": [float(d) for d in self.D],
            "d_min": self.D_MIN,
            "foods": list(self._foods[-80:]),
            "amps": [a for a, _s in self.results[-80:]],
            "on_peak": self.on_peak,
            "step_max": self.step_max,
            "remembered": self._remembered_body,
            "n": self._nudges,
            "motion_x": getattr(self, "_last_motion_x", None),
            "noise": getattr(self, "_mot_base", None),
            "still_x": self.STILL_X, "moving_x": self.MOVING_X,
            "codex": (dict(self.codex.get(self.freq) or {}) if self.codex is not None else None),
            "holding": self._hold is not None,
        }

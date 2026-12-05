"""Focused carrier direction/lock/wait tests; no devices or real-time waits."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np

import sys
ROOT = Path(__file__).resolve().parents[1]
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'nudge_controller.py'
tree = ast.parse(SRC.read_text())
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'NeuralNudger')
methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in
           ('_local_carrier_step', '_keep_fixed_pattern', '_answered', '_churn', '_formed_mark', '_at_edge',
            '_note_still', '_return_to_still', '_count', 'tally_text')]
# The overshoot's way back keeps its state in class defaults (live reload).
defaults = [n for n in cls.body if isinstance(n, ast.Assign) and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ('_still_at', '_flat_at', '_return',
                                                                      '_tally_by', '_visit', 'TALLY_KEYS')]
ns = {'np': np, 'math': math}
exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name='Carrier', bases=[], keywords=[],
                                        body=defaults + methods,
                                        decorator_list=[])], type_ignores=[])), '<carrier>', 'exec'), ns)
Carrier = ns['Carrier']
c = Carrier()
c.current_amp = .15
c.freq = 45.0
c.amp_min, c.amp_max, c.step_min = .01, .85, .004
c.FORMED, c.STILL_X, c.MOVING_X = (.6, .9), .08, .4
c.FLAT_RAISES, c.FLAT_STEP, c.FLAT_STEP_MAX, c.RESPONSE = 3, .06, .20, .30
c._fixed_lock = None
c._lowered_from = c._floor_at = None          # set in the learner's __init__, which is not run here
c.verbose = False
c._nudges = 0
c.dishmap = SimpleNamespace(value=lambda: np.ones(1), idx=lambda amp: 0)
c._apply = lambda amp, now: setattr(c, 'target', amp)
c._last_motion_x = .15
c._local_carrier_step(0, (1, .75))
assert .145 <= c.target < .15, 'moderate motion must lower, never chase map'
c._last_motion_x = .02
c._local_carrier_step(1, (.4, 1))
assert .15 < c.target <= .154, 'quiet missing detail must raise a small step'
for t in (2, 12, 22):
    c._local_carrier_step(t, (1, 1))
    assert c.target == .15
assert c._fixed_lock['locked']
# One noisy answer cannot release a lock or perturb the amplitude.
c._last_motion_x = .2
c._local_carrier_step(23, (1, .3))
assert c.target == .15 and c._fixed_lock['locked']
for t in (27, 31, 34):
    c._local_carrier_step(t, (1, .3))
assert c.target < .15 and c._fixed_lock is None
# Full definition while still is the target: no climbing past it, however low
# the next answers read, until the sustained-loss evidence is in.
def fresh(amp):
    c.current_amp = c.target = amp
    c._fixed_lock = c._full_at = c._low_since = None
    c._low_count = 0
    c._last_motion_x = .02
fresh(.06)
c._local_carrier_step(100, (1, 1))
assert c.target == .06 and c._full_at[1] == .06 and c._fixed_lock
c._local_carrier_step(105, (.3, 1))          # a dip while confirming: no raise, still confirming
assert c.target == .06 and c._fixed_lock
for t in (110, 115, 120):
    c._local_carrier_step(t, (1, 1))
assert c._fixed_lock['locked'], 'a dip in definition must not stop the lock forming'
fresh(.06)
c._local_carrier_step(200, (1, 1))
c._fixed_lock = None                          # only the ceiling rule is under test here
for t in (205, 206, 207):
    c._local_carrier_step(t, (.3, 1))
    c._fixed_lock = None
    assert c.target == .06, 'still, already full here: wait, do not raise'
c._local_carrier_step(216, (.3, 1))
assert .06 < c.target <= .0618 and c._full_at is None, 'sustained loss: it was not full here'
c.current_amp = c.target
c._local_carrier_step(217, (.3, 1))
assert c.target > c.current_amp - 1e-9 and c._a > 0, 'once the ceiling is gone, raising does not wait again'
# One false full reading on flat water costs one wait, not a wait per step.
fresh(.0969)
def water(amp, now):
    c.current_amp = c.target = amp
c._apply, c._nudges = water, 0
t, reads = 500, 0
while c.current_amp < .16 and reads < 60:
    c._local_carrier_step(t, (1 if reads == 0 else .09, 1))
    t, reads = t + 3, reads + 1
assert c.current_amp >= .16, f'climb stalled at {c.current_amp:.4f} after {reads} answers'
c._apply = lambda amp, now: setattr(c, 'target', amp)
# Motion lowers and takes the ceiling with it; a return raise stops at the ceiling.
fresh(.06)
c._local_carrier_step(300, (1, 1))
c._fixed_lock = None
c._last_motion_x = .2
c._local_carrier_step(301, (1, .5))
low = c.target
assert low < .06 and c._full_at[1] == low
c.current_amp = low * .99
c._last_motion_x = .02
c._local_carrier_step(302, (.3, 1))
assert c.target == low, 'a return raise never passes the ceiling'
# Flow alone cannot lower a quiet dish, and flicker cannot earn a step up.
fresh(.16)
c._local_carrier_step(350, (1, 1))
for t, still in zip(range(351, 356), (.4, .5, .3, .4, .4)):
    c._local_carrier_step(t, (1, still))
    assert c.target == .16, 'motion is 2%: a flow verdict alone must not lower'
fresh(.16)
c._local_carrier_step(360, (1, 1))
c._fixed_lock = None
for t, d in zip(range(361, 391, 3), (.3, .3, .3, .7, .3, .3, .3, .7, .3, .3)):
    c._local_carrier_step(t, (d, 1))
    c._fixed_lock = None
    assert c.target == .16, 'def flickering back over .6 is not sustained loss'
# Drops are sized to the motion.
fresh(.1)
c._last_motion_x = .09
c._local_carrier_step(400, (1, 1))
touch = .1 - c.target
fresh(.1)
c._last_motion_x = .4
c._local_carrier_step(401, (1, 0))
assert touch < .002 and .09 <= c.target < .095, 'small motion a touch, big motion a turn'
# Flat water earns a growing step; any response or motion takes it back.
# Water model from the 12:29 75 Hz log: def after a step is about 28 x the step,
# fading by about a third per answer; a pattern appears at the edge and stays.
def dish(edge, top=None, start=.06, limit=60):
    fresh(start)
    c._flat_raises, c._flat_careful, c._kick = -1, False, math.inf
    c._apply = water
    t, n, kick, trail = 800, 0, .75, []
    while n < limit:
        amp = c.current_amp
        moved = top is not None and amp > top
        c._last_motion_x = .3 if moved else .01
        d = 1. if edge <= amp and not moved else min(1., .05 + kick)
        c._local_carrier_step(t, (d, .5 if moved else 1))
        n, t = n + 1, t + 2
        trail.append(c.current_amp)
        kick = .65 * kick + 28 * max(0., c.current_amp - amp)
        if c._fixed_lock:
            return n, c._fixed_lock['amp'], trail
    return n, None, trail
n, at, trail = dish(.1988)
assert at and n <= 26 and at <= .1988 * 1.21, (n, at, trail)
n, at, trail = dish(.157, top=.164)
assert at and .157 <= at <= .164, ('narrow window must be found', n, at, trail)
assert n <= 40, (n, trail)
c._last_motion_x = .02
def climb(amp):
    fresh(amp)
    c._flat_raises, c._flat_careful, c._kick = -1, False, None
    c._apply = water
climb(.06)
t, steps = 600, []
while c.current_amp < .197 and len(steps) < 60:
    before = c.current_amp
    c._local_carrier_step(t, (.09, 1))
    steps.append(c.current_amp / before - 1)
    t += 3
assert len(steps) <= 14, f'flat climb took {len(steps)} answers'
assert max(steps[:3]) <= .0301 and max(steps[3:]) > .15 and max(steps) <= .2001, steps
climb(.15)
for t in range(700, 706):
    c._local_carrier_step(t, (.09, 1))
big = c.current_amp
c._local_carrier_step(706, (.5, 1))           # right after a big step: read it again first
assert c.current_amp == big, 'a high reading after a big step is checked, not acted on'
c._local_carrier_step(707, (.5, 1))           # it stayed: 0.5 is plainly not flat
assert 0 < c.current_amp - big <= .004 + 1e-9 and c._flat_raises == 0, 'a forming pattern must not be sped through'
climb(.15)
for t in range(710, 716):
    c._local_carrier_step(t, (.09, 1))
big = c.current_amp
c._local_carrier_step(716, (.8, 1))
assert c.current_amp == big
c._local_carrier_step(717, (.4, 1))           # it fell: a kick, not a response
assert c.current_amp / big > 1.1, 'once the kick has faded the climb carries on'
climb(.15)
for t in range(720, 726):
    c._local_carrier_step(t, (.09, 1))
c._last_motion_x = .3
c._local_carrier_step(726, (.09, .5))
c._last_motion_x = .02
for t in range(727, 737):
    before = c.current_amp
    c._local_carrier_step(t, (.09, 1))
    assert c.current_amp - before <= .004 + 1e-9, 'after motion it only creeps back up'
c._apply = lambda amp, now: setattr(c, 'target', amp)
# The water says when it has answered; no timer.
c._window, c.MIN_FRAMES, c.SETTLE_FRAMES, c.SETTLE_T, c.ANSWER_FRAMES = 20, 5, 15, 2, 5
c._nudge_t = 0
c._sense = []
c._resp = [1.] * 25
assert c._answered(0.1), 'a settled quiet score is an answer however soon'
c._resp = [1.] * 20
assert not c._answered(1000), 'timeout cannot approve stale samples'
c._resp = list(np.arange(40, dtype=float))
assert not c._answered(1000), 'timeout cannot approve a trending dish'
def frames(*levels):
    rng = np.random.default_rng(1)
    return [(0, 0, v + rng.normal(0, .005)) for v in levels for _ in range(10)]
c._resp = list(np.arange(20, dtype=float))     # the score alone would say wait
c._sense = frames(.2, .2)
assert c._answered(0), 'steady thrashing has answered: lower'
c._sense = frames(.1, .2)
assert c._answered(0), 'worsening has answered: lower'
c._sense = frames(.3, .15)
assert not c._answered(0), 'falling: the last correction is working, no stacked drop'
c._sense = frames(.2, .2)
c._resp = [1.] * 19
assert not c._answered(0), 'old amplitude samples still in the score window'
# Churn: a formed pattern whose red/blue spots do not stay put is moving,
# whatever frame motion says. Readings are the [DIV] standing values logged on
# 2026-11-13 (silent dish 0.49): the churning 60 Hz lock, and the steady 45 and
# 75 Hz locks. Flat water and forming patterns must not be pushed down.
import re
c._apply = lambda amp, now: setattr(c, 'target', amp)
c._stand_base = .49
c.FLOWING = 3.0
c._flow_base, c._last_div_flow = .003, .03          # the water is flowing, unless a case says not
def locked_at(amp, t):
    fresh(amp)
    c._last_standing = .8
    for dt in (0, 10, 21):
        c._local_carrier_step(t + dt, (1, 1))
    assert c._fixed_lock['locked']
def replay(amp, t, readings):
    locked_at(amp, t)
    for i, st in enumerate(readings):
        c._last_motion_x, c._last_standing = .04, st
        c._local_carrier_step(t + 25 + 5 * i, (1, 1))
        if c.target < amp:
            return i + 1
    return None
hz60 = [.44, .33, .26, .33, .71, .36, .40, .40, .47, .47, .55, .32, .51, .46, .35, .26]
hz75 = [.74, .76, .77, .81, .80, .75, .75, .77, .70, .71, .73, .72, .75, .71, .72, .76]
hz45 = [.71, .66, .57, .57, .80, .70, .71, .71, .68, .67]
n = replay(.2126, 2000, hz60)
assert n is not None and n <= 6, f'the churning 60 Hz lock must let go and lower (took {n})'
assert c._full_at[1] == c.target, 'and the ceiling comes down with it'
assert replay(.3427, 3000, hz75) is None and c._fixed_lock['locked'], 'the steady 75 Hz lock holds'
assert replay(.1652, 4000, hz45) is None and c._fixed_lock['locked'], 'the steady 45 Hz lock holds'
fresh(.1)                                    # flat water reads about the silent mark: raise as before
c._last_standing = .40
c._local_carrier_step(5000, (.1, 1))
assert c.target > .1, 'flat water below the silent mark is not churn'
fresh(.15)                                   # forming: high standing, no lowering
c._last_standing = .85
c._local_carrier_step(5100, (1, 1))
assert c.target == .15
fresh(.18)                                   # 45 Hz just past the edge: .25 -> a real turn down
c._last_motion_x, c._last_standing = .03, .25
c._local_carrier_step(5200, (1, 1))
assert abs(c.target - .18 * .99) < 1e-9, 'churn alone is a 1% touch'
fresh(.06)                                   # the tone starting: first answer at this level
c._stand_n, c._kick = 1, math.inf
c._flat_careful = False
c._last_motion_x, c._last_standing = .01, .38
c._local_carrier_step(5250, (1, 1))
assert c.target == .06 and not getattr(c, '_flat_careful', False), 'a first answer is never churn'
c._stand_n = 2
fresh(.18)
c._last_standing = None                      # no reading: frame motion alone decides, as before
c._local_carrier_step(5300, (1, 1))
assert c.target == .18
fresh(.2023)                                 # still water under a full web: standing is noise
c._last_motion_x, c._last_standing, c._last_div_flow = .01, .24, .006
c._local_carrier_step(5400, (1, 1))
assert c.target == .2023 and c._fixed_lock, 'no flow, no churn: it stays and confirms'
c._last_standing = c._last_div_flow = None
# The physics reading as definition (faraday.py): it never reads "full",
# because the wall's edge waves are always there. The lock forms on a formed
# pattern (Faraday carries more than the edge waves: 0.5) at the edge motion
# found, and never on rings (0.22-0.29 on the rig), however still.
c.faraday = .75
fresh(.21)
c._edge = None
c._last_motion_x = .12                        # moving: step down, and remember the edge
c._local_carrier_step(6000, (.75, .9))
edge = c.target
assert edge < .21 and c._edge == (c.freq, edge)
c.current_amp = edge
c._last_motion_x = .02
for t in (6005, 6016, 6027):
    c._local_carrier_step(t, (.75, 1))
    assert c.target == edge
assert c._fixed_lock['locked'], 'still and formed at the edge: lock, though definition is 0.75'
fresh(.2324)                                  # rings at 30 Hz: still, at an edge, never a lock
c._edge = (c.freq, .2324)
c.faraday = .25
c._local_carrier_step(6100, (.25, 1))
assert c._fixed_lock is None and c.target > .2324, 'rings are not the pattern: keep looking'
fresh(.2)                                     # formed and still, but no edge found yet: keep creeping up
c._edge = None
c.faraday = .6
c._local_carrier_step(6200, (.6, 1))
assert c._fixed_lock is None and .2 < c.target <= .2 * 1.03
del c.faraday
source = (ROOT / 'build/cymatic_resonance_finder_hypergraph.py').read_text()
assert '"--music", action=argparse.BooleanOptionalAction, default=False' in source
assert '"--midi", action=argparse.BooleanOptionalAction, default=False' in source
assert 'if not getattr(args, "autostart", False):\n        controller.abort()' in source
print('Carrier local direction, lock, sustained drift, settling and startup checks passed')

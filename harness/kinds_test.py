"""kinds.py on the rig's own pictures (harness/data, cut from Jeff's screenshots
of 2026-11-13), each shown turned to random angles, at several strengths, with
camera noise, the silent dish's lamp left where it is.

Checks: every turn of one pattern lands in one kind (the reading ignores how a
pattern is turned); the same pattern stronger or weaker is still one kind
(kinds are kinds, not degrees); clearly different patterns are different
kinds; the kinds' strongest orders match what modes.py reads; nothing is
formed before the water's spread is measured.

    python3 harness/kinds_test.py
"""
import os, sys
import cv2
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import modes
import kinds

rng = np.random.default_rng(1)
load = lambda n: cv2.imread(os.path.join(HERE, "data", f"dish_{n}.png"), 0).astype(np.float32)
sil = load("silent")
C = (sil.shape[1] - 1) / 2.0, (sil.shape[0] - 1) / 2.0

def turned(pattern, angle, strength):
    """The pattern turned about the dish's centre and scaled; the lamp (in
    the silent dish) stays put. The dish's modes turn about the dish's
    centre, and these crops were cut centred on the dish: modes.py finds
    the least lopsided centre exactly there for four of the six patterns
    (the 30 Hz one's 3 px offset is its own lopsidedness)."""
    diff = pattern - sil
    M = cv2.getRotationMatrix2D(C, angle, 1.0)
    diff = cv2.warpAffine(diff, M, diff.shape[::-1], flags=cv2.INTER_LINEAR)
    return sil + strength * diff + rng.normal(0, 1.5, sil.shape)

mv = modes.ModeAnalyzer()
k = kinds.Kinds(mv)
t = 0.0
def frame(img, hz, amp, definition=None):
    global t
    mv.update(img, hz, amp, t, view=1)
    k.update(img, hz, amp, t, view=1, definition=definition)
    t += 0.1

assert k.status() == "Kinds: waiting for the silent dish"
k.update(sil, 60, 0.2, t, view=1)
assert k.latest is None, "nothing before the silent dish"
for _ in range(12):
    frame(sil + rng.normal(0, 1.5, sil.shape), 60, 0.0)

# Each pattern at its own drive, as on the dish. Now and then the water
# switches pattern at an unchanged drive (one look in 36): the spread must
# stay the water's restlessness, not the size of a switch.
shown = [("rings30", 30, 0.12), ("full30", 30, 0.20), ("half60", 60, 0.14),
         ("perfect60", 60, 0.16), ("full75", 75, 0.25), ("churn75", 75, 0.30)]
pics = {name: load(name) for name, _hz, _amp in shown}
landed = {}
for rnd in range(4):
    for i, (name, hz, amp) in enumerate(shown):
        for look in range(6):
            angle = rng.uniform(0, 360)
            strength = (0.6, 1.0, 1.4, 1.0, 0.8, 1.2)[look]
            other = rnd >= 1 and look == 3 and i == rnd
            show = shown[(i + 3) % len(shown)][0] if other else name
            for _ in range(6):          # 0.6 s of frames at one drive and one turn: one look
                frame(turned(pics[show], angle, strength), hz, amp)
            if k.latest is not None and not other:
                landed.setdefault(name, []).append(k.latest["kind"])
    if rnd == 0:
        assert len(k.pairs) >= k.MIN_PAIRS and k.spread is not None

print(f"spread from the water: {k.spread:.3f} ({len(k.pairs)} look pairs)")
assert k.spread < 0.4, "the spread is the water's restlessness, below the gap between patterns (0.42+)"
print(k.table())
final = {n: max(set(v), key=v.count) for n, v in landed.items()}
for name, ids in landed.items():
    # later looks, once the kinds have settled
    # (after a switch, modes.py's centre takes a look or two to move to
    # the new pattern's own centre; the 30 Hz pattern sits 3 px off)
    late = ids[len(ids) // 3:]
    share = late.count(final[name]) / len(late)
    print(f"{name:10s} -> #{final[name]} ({100 * share:.0f}% of its later looks)  {ids}")
    assert share >= 0.75, f"{name}: turns and strengths of one pattern should be one kind"

distinct = ["rings30", "full30", "half60", "full75"]
assert len({final[n] for n in distinct}) == len(distinct), \
    "rings, the 30 Hz pattern, the 60 Hz half pattern and the 75 Hz pattern are different kinds"

# The kinds' strongest orders agree with the mode analysis of the same pictures.
for name, want in (("half60", (10, "(5,3)")), ("full75", (10, "(5,4)"))):
    rec = k.kinds[final[name]]
    q, _sh, _where, _ = k.shape(rec)
    assert (q, k.physics(rec)) == want, f"{name}: kind reads {q}-fold = {k.physics(rec)}, modes.py says {want}"
rec = k.kinds[final["rings30"]]
assert k.shape(rec)[3][0] > 0.25 and k.physics(rec) is None, "rings: mostly order 0, and no dish mode"
ok, n, luck = k.matched()
print(k.status())
print(f"{ok} of {n} kinds match a dish mode; luck alone would give {luck:.1f}")
for hz in (30, 60, 75): print(f"  chance a random order matches at {hz} Hz: one mode {k.chance(hz):.0%}, a mode or a pair {k.chance(hz, pairs=True):.0%}")
assert ok > luck, "more kinds match a single dish mode than luck would give"

# The mask moving forgets everything.
k.update(sil, 60, 0.2, t, view=2)
assert not k.kinds and k.spread is None
print("Kinds checks passed")

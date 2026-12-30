"""Which strand goes over: read from the water's own up and down.

Jeff, 2026-12-30: "Can we use the up and down node and antinodes of the cymatics for the weaving?" Where two strands
of the braid (braid.py) cross, they lie on the same thread of the pattern, so the water is as high under one as under
the other. But they come from opposite sides of the thread and go to opposite sides. Picture each as a string pulled
tight between the two spots of the surface it runs between: the one whose two ends are higher, taken together, passes
over the other. So over and under is the twist of the surface along the thread: how much its slope across changes from
one end to the other.

The camera sees light, not height. The wave stands at half the drive, and the part of the light that swings at just
that rhythm follows the bend of the surface, which for ripples of one size goes with its height. The camera is too
slow to see the swing itself, but its beat against the camera's 30 pictures a second is there (runs/relations; Jeff's
"could it depend on the phase?").

Up and down change places every half swing, so there is no over and under that holds all the time; and the crossings
do not even change places together. What is given is one frozen moment of the swing, the same moment from look to
look. Freeze it half a swing later and the whole knot is its own mirror image.

Measured on recordings (12-30): with the pictures split in two halves that share none, the clearer half of the
crossings have the same strand on top 92 to 96% of the time (wrong rhythms: 45 to 49%). At 41.5 and 50.5 Hz they still
do 36 s later in 84%; at 40.6 Hz, while the pattern moved, 59%. With the live camera's 13 pictures a second (33 Hz) this
file reads some two thirds of the crossings, and the two halves agreed on all of them. Against the weaving rule
(over, under, over) the water is a coin toss.
"""
import collections
import threading

import cv2
import numpy as np

import braid

CAMERA = 30.02        # pictures a second the camera takes (water_learner.py)
SMALL = 128           # px: the pictures are kept this big
LOOK_S = 11.0         # s of pictures one reading takes
ENOUGH = 25           # pictures at least
SLOW_S = 1.2          # what changes slower than this is not the swing
ASIDE = 8.0           # px of 480: the surface is read this far to either side of the thread
WRONG = (2.3, 3.1, 4.1, 6.2, 7.0, 8.3, 11.6, 12.6, 13.6)     # rhythms that are nobody's: how much of a twist chance gives
ALIKE = .5            # how alike two readings that share no picture must be
CLEAR = 1.0           # the twist must be this many times what chance gives (the frozen moment is only one part of it: 1.4 of its own spread)
KEEP = .65            # of what was read before, when a new reading comes in
STEPS = 21


class UpDown:
    def __init__(self, side=braid.SIDE):
        self.side = side
        self.lock = threading.Lock()
        y, x = np.mgrid[:SMALL, :SMALL] - (SMALL - 1) / 2
        self.inside = np.hypot(x, y) < .43 * SMALL
        self.pics = collections.deque()
        self.forget()

    def forget(self):
        """Another tone, or another pattern."""
        with self.lock:
            self.pics.clear()
            self.ref, self.twist, self.floor = None, {}, 0.0
            self.why = "gathering pictures"

    def add(self, gray, now):
        """A picture of the water (gray square), and when it was taken (s): to about a hundredth of a second."""
        small = cv2.resize(gray, (SMALL, SMALL), interpolation=cv2.INTER_AREA).astype(np.float32)
        with self.lock:
            self.pics.append((float(now), small))
            while self.pics and now - self.pics[0][0] > LOOK_S:
                self.pics.popleft()

    def read(self, b, hz):
        """Read the twist at every crossing of the braid b: self.twist, by the crossing's name; its real part is
        the frozen moment. True if the swing is there to be read."""
        with self.lock:
            pics = list(self.pics)
        lines, names = threads(b)
        if len(pics) < ENOUGH or pics[-1][0] - pics[0][0] < .6 * LOOK_S or not len(names):
            self.why = "gathering pictures"
            return False
        T, P = np.array([p[0] for p in pics]), np.array([p[1] for p in pics])
        near = np.exp(-.5 * ((T[:, None] - T[None]) / SLOW_S) ** 2)
        D = (P - np.tensordot(near / near.sum(1, keepdims=True), P, 1)).astype(np.float32)
        own, double = _beats(hz)
        if _apart(own, 0) < .6:
            self.why = "at this tone the camera can't see the swing"
            return False
        w = np.sin(np.pi * np.clip((T - T[0] + .2) / (T[-1] - T[0] + .4), 0, 1)) ** 2
        T0 = T[0]

        def field(beat, some=slice(None)):
            return np.tensordot((w * np.exp(2j * np.pi * beat * T))[some].astype(np.complex64) / w[some].sum(), D[some], 1)
        wrong = [x for x in WRONG if min(_apart(x, own), _apart(x, double)) > .7][:4]
        floor = float(np.sqrt(np.mean([np.mean(np.abs(self._twists(field(x), lines)) ** 2) for x in wrong])))
        c = field(own)
        twist = self._twists(c, lines)
        # Every other picture, and the rest: two readings that share no picture must tell the same.
        one, other = (self._twists(field(own, slice(h, None, 2)), lines) for h in (0, 1))
        floor = max(floor, float(np.sqrt(np.mean(np.abs(one - other) ** 2))) / 2)
        alike = np.vdot(one, other).real / (np.linalg.norm(one) * np.linalg.norm(other) + 1e-9)
        if alike < ALIKE or np.sqrt(np.mean(np.abs(twist) ** 2)) < 1.4 * floor:
            self.why = "the water's swing doesn't stand out"
            return False
        m = self.inside
        if self.ref is None:
            turn = np.angle((c[m] ** 2).sum()) / 2                   # frozen at the moment most of the dish is at its highest
        else:
            turn = np.angle(np.vdot(self.ref[m], c[m]))              # and from then on at the same moment
        c, twist = c * np.exp(-1j * turn), twist * np.exp(-1j * turn)
        if self.ref is None and np.mean(twist.real > 0) > .5:        # half a swing earlier is as good: the one more like the weaving rule
            c, twist = -c, -twist
        with self.lock:
            if not self.pics or self.pics[-1][0] < T0:               # the tone changed meanwhile
                return False
            self.ref = c if self.ref is None else KEEP * self.ref + (1 - KEEP) * c
            old = self.twist
            self.twist = {n: (KEEP * old[n] + (1 - KEEP) * z if n in old else z) for n, z in zip(names.tolist(), twist)}
            self.floor = floor if not self.floor else KEEP * self.floor + (1 - KEEP) * floor
            self.why = None
        return True

    def over(self):
        """For every crossing the water is clear about: its name, and whether the other strand goes over than by the
        weaving rule."""
        with self.lock:
            return {n: bool(z.real > 0) for n, z in self.twist.items() if abs(z.real) > CLEAR * self.floor}

    def _twists(self, c, lines):
        """How much higher the strand is that comes from the right-hand side of each thread and leaves to the left."""
        go = np.gradient(lines, axis=1)
        go /= np.hypot(go[..., 0], go[..., 1])[..., None] + 1e-9
        aside = ASIDE * self.side / 480 * np.stack([go[..., 1], -go[..., 0]], -1)
        k = SMALL / self.side
        parts = []
        for part in (c.real, c.imag):
            up = [cv2.remap(part.astype(np.float32), ((q[..., 1] + .5) * k - .5).astype(np.float32), ((q[..., 0] + .5) * k - .5).astype(np.float32),
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for q in (lines + aside, lines - aside)]
            parts.append(((up[0] - up[1]) * np.cos(np.linspace(0, np.pi, STEPS))).mean(1))
        return parts[0] + 1j * parts[1]


def threads(b):
    """The braid's threads that have a crossing, each at even steps the way its crossing's edge runs: threads x STEPS x (y, x); and
    the crossings' names."""
    lines, names = [], []
    X, chains, crossed, called = b.X, b.chains, b.crossed, b.names
    if X is None:
        return np.zeros((0, STEPS, 2)), np.zeros(0, int)
    for chain in chains:
        at = [(i, ahead) for i, ahead in chain if crossed[i]]
        if not at:
            continue
        way = [X[i] if ahead else X[i, ::-1] for i, ahead in chain]
        line = np.concatenate([way[0]] + [w[1:] for w in way[1:]])
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
        t = np.linspace(0, d[-1], STEPS)
        lines.append(np.stack([np.interp(t, d, line[:, k]) for k in (0, 1)], 1))
        names.append(called[at[0][0]])
    return np.array(lines).reshape(-1, STEPS, 2), np.array(names, int)


def _beats(hz):
    """Where the camera sees the swing (half the drive), and twice the swing."""
    return CAMERA - hz / 2 % CAMERA, CAMERA - hz % CAMERA


def _apart(x, y):
    """How far two rhythms are from each other for the camera, which can't tell x from CAMERA - x."""
    return min(abs(x - y), abs(CAMERA - x - y))

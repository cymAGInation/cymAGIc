"""How the threads move and light up while the wave rocks once (Jeff, 12-29: "could it
smoothly follow the cymatics?").

A standing wave rocks many times a second, far too fast for the camera, so a braid laid on
the average picture hardly moves. But every picture catches the water at some moment of its
rock, and a few seconds of pictures go round the same loop again and again (phase_view.py):
the two strongest ways they change are like the cos and sin of the moment. Sorted by it, they
make MOMENTS clean pictures of one single rock. On those each rope's thread is looked for
again, a little to either side, on the smoothest path that comes back to where it began:

    sideways   how far the thread lies from the rope at each moment (a few px of 480)
    light      how bright the thread is at each moment. This is most of it: in a standing
               wave threads light up and fade more than they travel.

Both are kept as HARMONICS slow waves round the cycle, so whoever draws the ropes can play
the rock at any speed, without steps. The result is a map over the dish, not a list of
ropes: it can be read at any point, and lasts when the braid is woven anew.

The pictures don't say which way round the loop time runs; one way is chosen and kept.
"""
import collections
import threading

import cv2
import numpy as np

import braid
import knotwork

SMALL = 60               # px a picture is cut down to, to find its moment
WINDOW = 90              # pictures looked at together (about ten seconds)
ENOUGH = 32              # before this many: no reading
MOMENTS = 16
HARMONICS = 2
SHARP = 10.0             # how sharply a picture belongs to its own moment (von Mises)
REACH = 12               # px (of 480) a thread is looked for to either side
STIFF, PULL = .01, .004  # what a step between two moments costs, and lying far from the rope
CELL = 3.0               # px between the points of the map
TOGETHER = 4.0           # px: ropes this close move as one
GAP = np.pi / 3          # the pictures must not leave a bigger hole in the cycle


class Sway:
    """add() every picture; work_out() now and then; read() at the ropes' points."""

    def __init__(self, side=braid.SIDE):
        self.side = side
        self.lock = threading.Lock()
        y, x = np.mgrid[:SMALL, :SMALL] - (SMALL - 1) / 2
        self.disc = np.hypot(x, y) < .43 * SMALL
        self.inside = knotwork.disc(side)
        self.fine = braid.LOOK["fine"] * side / 480
        self.version = 0
        self.pics = collections.deque(maxlen=WINDOW)
        self.forget()

    def forget(self, before=None):
        """Another tone, or another pattern: the pictures (from before that time) are no use now."""
        with self.lock:
            if before is not None:
                while self.pics and self.pics[0][0] < before:
                    self.pics.popleft()
                return
            self.pics.clear()
            if getattr(self, "map", None) is not None:
                self.version += 1
            self.map = self.loop = None
            self.why = "gathering pictures"

    def add(self, gray, now):
        pic = gray if len(gray) == self.side else cv2.resize(gray, (self.side, self.side), interpolation=cv2.INTER_AREA if len(gray) > self.side else cv2.INTER_CUBIC)
        small = cv2.resize(pic, (SMALL, SMALL), interpolation=cv2.INTER_AREA).astype(np.float32)[self.disc]
        with self.lock:
            self.pics.append((now, small, pic))

    def _moments(self, A):
        """Each picture's moment of the cycle, or None (and why). Kept in step with the last reading."""
        A = A - A.mean(0)
        worth, U = np.linalg.eigh(A @ A.T)
        if worth[-2:].sum() < 6 / (len(A) - 1) * worth.sum():        # camera noise alone would give 2/(n-1)
            self.why = "the pictures don't go round a loop"
            return None
        u = U[:, -2:] / (U[:, -2:].std(0) + 1e-9)
        phi = np.arctan2(u[:, 0], u[:, 1])
        s = np.sort(phi)
        if np.percentile(np.hypot(*u.T), 10) < .35 or np.diff(np.r_[s, s[0] + 2 * np.pi]).max() > GAP:
            self.why = "the pictures don't cover the whole cycle"
            return None
        loop = np.exp(-1j * phi) @ A / len(A)
        if self.loop is not None:
            same, turned = np.vdot(self.loop, loop), np.vdot(self.loop, loop.conj())
            if abs(turned) > abs(same):                              # read the other way round
                phi, loop, same = -phi, loop.conj(), turned
            phi, loop = phi + np.angle(same), loop * np.exp(-1j * np.angle(same))
        self.loop = loop
        return phi

    def work_out(self, X):
        """Read the rock of the wave for ropes lying at X (edge x steps x (y, x)). True if there is one."""
        with self.lock:
            pics = list(self.pics)
        if len(pics) < ENOUGH:
            return False
        phi = self._moments(np.array([p[1] for p in pics]))
        if phi is None:
            if self.map is not None:
                self.map, self.version = None, self.version + 1
            return False
        at = 2 * np.pi * np.arange(MOMENTS) / MOMENTS
        w = np.exp(SHARP * (np.cos(at[:, None] - phi) - 1))
        w = (w / w.sum(1, keepdims=True)).astype(np.float32)
        G = []
        for row in w:
            pic = np.zeros((self.side, self.side), np.float32)
            for k in np.flatnonzero(row > .002):
                pic += row[k] * pics[k][2]
            G.append(knotwork._relief(pic, self.inside, self.fine).astype(np.float32))
        off, light = self._follow(X, G)
        fresh = self._chart(X, off, light)
        with self.lock:
            if not self.pics or self.pics[-1][0] < pics[0][0]:       # the tone changed meanwhile
                return False
            self.map = fresh if self.map is None else .5 * self.map + .5 * fresh
            self.version += 1
        self.why = None
        return True

    def _follow(self, X, G):
        """For every point of the ropes, at every moment: where its thread is (y, x, from the rope) and how bright."""
        n, m, k, unit = len(X), X.shape[1], len(G), self.side / 480
        off = np.arange(-REACH, REACH + 1.)
        side = braid._sideways(X)
        at = (X[:, :, None] + side[:, :, None] * (off * unit)[:, None]).reshape(n, -1, 2)
        V = np.stack([braid._at(g, at) for g in G], -1).reshape(n, m, len(off), k)       # edge, step, sideways, moment
        V = cv2.GaussianBlur(V.transpose(1, 0, 2, 3).reshape(m, -1), (0, 0), sigmaX=1e-3, sigmaY=1.5).reshape(m, n, len(off), k).transpose(1, 0, 2, 3)
        good = np.minimum(V, 2.) - (PULL * off ** 2)[:, None]
        cost = STIFF * (off[:, None] - off) ** 2
        # The best way round the cycle that ends where it began: go round twice and keep the middle.
        score, back = good[..., 0], []
        for j in range(1, 2 * k + 1):
            c = score[..., None, :] - cost
            best = c.argmax(-1)
            back.append(best)
            score = np.take_along_axis(c, best[..., None], -1)[..., 0] + good[..., j % k]
        i, path = score.argmax(-1), np.zeros((n, m, k), int)
        for j in range(2 * k - 1, k // 2 - 1, -1):
            i = np.take_along_axis(back[j], i[..., None], -1)[..., 0]
            if j < k // 2 + k:
                path[..., j % k] = i
        light = np.take_along_axis(V, path[:, :, None], 2)[:, :, 0]
        return side[:, :, None] * (off[path] * unit)[..., None], np.maximum(light, 0)

    def _chart(self, X, off, light):
        """Both as slow waves round the cycle, on a map of the dish: for each harmonic cos and sin of y and
        of x (px), then the light's middle and its cos and sin (1: as bright as the brighter threads get)."""
        k = light.shape[-1]
        turn = [np.ones(k)] + [f(2 * np.pi * h * np.arange(k) / k) * 2 for h in range(1, HARMONICS + 1) for f in (np.cos, np.sin)]
        turn = np.array(turn) / k
        sure = light + .05
        sure /= sure.mean()
        light = light / (np.percentile(light, 90) + 1e-6)
        cell = CELL * self.side / 480
        m = int(self.side / cell) + 2
        at = np.clip(np.rint(X / cell).astype(int), 0, m - 1).reshape(-1, 2)

        def spread(v):                       # v: point x moment
            grid = np.zeros((m, m, k), np.float32)
            np.add.at(grid, (at[:, 0], at[:, 1]), v)
            return np.dstack([cv2.GaussianBlur(grid[..., i:i + 4], (0, 0), TOGETHER / CELL) for i in range(0, k, 4)])
        S, flat = sure.reshape(-1, k), lambda v: v.reshape(-1, k)
        by, one = spread(S), spread(np.ones_like(S))
        far = [spread(flat(off[..., d]) * S) / (by + 1e-3) for d in (0, 1)]
        lit = spread(flat(light)) / (one + 1e-3)
        lit = lit + .65 * np.clip(1 - 20 * one, 0, 1)                # no rope near: as with no reading
        return np.concatenate([far[0] @ turn[1:].T, far[1] @ turn[1:].T, lit @ turn.T], -1).astype(np.float32)

    def read(self, at):
        """The map at points (y, x): 4 H waves of the way (y: cos, sin, cos 2, sin 2; x the same), 2 H + 1 of the light."""
        if self.map is None:
            return None
        cell = CELL * self.side / 480
        X = np.asarray(at)[None] / cell
        return np.stack([braid._at(np.ascontiguousarray(self.map[..., i]), X)[0] for i in range(self.map.shape[-1])], -1)


def at_moment(waves, angle):
    """(way from the rope (y, x), light) of read()'s rows at one moment of the cycle."""
    h = np.arange(1, HARMONICS + 1)
    turn = np.stack([np.cos(h * angle), np.sin(h * angle)], -1).ravel()
    n = 2 * HARMONICS
    return np.stack([waves[:, :n] @ turn, waves[:, n:2 * n] @ turn], -1), waves[:, 2 * n] + waves[:, 2 * n + 1:] @ turn

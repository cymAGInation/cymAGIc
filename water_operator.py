"""A neural operator that looks at the water and guesses it a few seconds ahead.

    ~/cymAGInation/.venv-neuralop/bin/python water_operator.py

It reads what the finder's "Record relations" box saved (runs/relations), learns
from the last second of pictures plus the volume now and the volume to come, and
draws the pattern 2 to 8 seconds later. The operator is a Fourier Neural Operator
(the neuraloperator package), which works on whole waves instead of single pixels.

GRADED FAIRLY. One frequency at a time is hidden from it completely, and it is
marked only on that one, against guesses that need no learning machine:

    same      the pattern will look as it does now
    line      the same, blurred as much as a straight-line fit says to
    formula   for the warning "this is about to change": a plain formula on the
              volume, its next step, and how much the water changed lately

It is READY only if it beats the best of these on most hidden frequencies. Until
then nothing in the finder uses it. Results: runs/operator_models/report.json.

2026-12-28, the first try (13 stretches, 4 frequencies): not ready, 0 of 4 both
ways. Its picture of what was coming was never better than "same", and at 38.3 Hz
far worse; the formula warned better on three frequencies and tied on one. First
practising on 163 runs of cymatic_sim.py only brought it level with "same". On
made-up water with a future that can be learned it wins easily (0.77 against 0.41,
harness/water_operator_test.py), so what it lacks is recordings: the recorder had
filled up with silent water that afternoon (fixed the same day).

The same day with 40.6, 36.9, 43, 32.1 and 48.2 Hz added (19 stretches, 9
frequencies): still not ready, 0 of 5 both ways. It no longer fails badly on any
hidden frequency; it now draws about what "same" does.

water_learner.py goes on from here: it is told the phase angle, and learns play by play.
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")      # neuraloperator brings wandb: nothing is sent

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
N = 64                       # pictures are learned at this size
LAGS = (2, 4, 6, 8)          # seconds ahead
SOUNDING, LOUD = .01, .10    # command amplitude: any sound; loud enough to be near a pattern
CHANGED = .30                # a big change: the match with the picture now drops by this much
FOLDS = 5                    # at most this many rounds of hiding
MIN_HZ, MIN_PAIRS = 3, 300   # fewer than this and there is nothing to grade
CLEAR = .02                  # a win smaller than this is only a cleaner copy of the picture now

_y, _x = np.mgrid[:N, :N]
RADIUS = np.hypot(_x - (N - 1) / 2, _y - (N - 1) / 2)
WATER = RADIUS < .90 * N / 2


def looks(data):
    """Each unbroken stretch of sound: dict(hz, t, amp, pics [looks, 4, N, N])."""
    out = []
    for folder in sorted(Path(data).glob("*/")):
        rows = []
        for path in sorted(folder.glob("*.npz")):
            with np.load(path, allow_pickle=False) as d:
                drive = d["frame_drives"][:, -1]
                for k in np.flatnonzero(drive[:, 1] > SOUNDING):
                    rows.append((float(d["t"][k]), float(drive[k, 0]), float(drive[k, 1]), k, path))
        cache = {}
        run = None
        for t, hz, amp, k, path in rows:
            if path not in cache:
                with np.load(path, allow_pickle=False) as d:
                    cache = {path: d["frames"]}
            pic = np.stack([cv2.resize(p, (N, N), interpolation=cv2.INTER_AREA) for p in cache[path][k]]).astype(np.float32)
            if run is None or hz != run["hz"] or not 0 < t - run["t"][-1] < 6:
                run = dict(hz=hz, t=[], amp=[], pics=[])
                out.append(run)
            run["t"].append(t)
            run["amp"].append(amp)
            run["pics"].append((pic - pic[:, WATER].mean()) / (pic[:, WATER].std() + 1e-3) * WATER)
    return [r for r in out if len(r["t"]) >= 5]


def pairs(stretches):
    """X [looks, 4, N, N]; P rows (now, later, seconds, hz, volume now, volume later); C the formula's clues."""
    X, P, C, base = [], [], [], 0
    for r in stretches:
        t, amp = np.array(r["t"]), np.array(r["amp"])
        pics = np.stack(r["pics"])
        flat = _unit(pics.mean(1)[:, WATER])
        each = _unit(pics[:, :, WATER])
        restless = 1 - np.mean([(each[:, a] * each[:, b]).sum(1) for a in range(4) for b in range(a)], axis=0)
        for i in range(len(t)):
            before = [1 - float(flat[i] @ flat[max(0, i - k)]) for k in (2, 5)]
            for lag in LAGS:
                j = int(np.searchsorted(t, t[i] + lag))
                if j < len(t) and abs(t[j] - t[i] - lag) < .7 and min(amp[i], amp[j]) > LOUD:
                    P.append((base + i, base + j, t[j] - t[i], r["hz"], amp[i], amp[j]))
                    step = (amp[j] - amp[i]) * 30
                    C.append((restless[i], *before, abs(step), step, (amp[i] - .17) * 20, (lag - 5) / 3, np.log1p(i) / 3))
        X.append(pics)
        base += len(t)
    return np.concatenate(X).astype(np.float32), np.array(P), np.array(C)


def _unit(v):
    v = v - v.mean(-1, keepdims=True)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6)


def _share(hz):
    """Every frequency counts the same, however long it was played."""
    w = np.array([1.0 / (hz == h).sum() for h in hz])
    return w / w.sum()


def auc(score, truth):
    """1.0 warns perfectly, 0.5 is a coin toss; None if nothing (or everything) changed."""
    if truth.all() or not truth.any():
        return None
    from scipy.stats import rankdata
    r, n = rankdata(score), truth.sum()
    return float((r[truth].sum() - n * (n + 1) / 2) / (n * (~truth).sum()))


def formula(C, truth, hz):
    """A plain logistic formula on the clues."""
    mu, sd = C.mean(0), C.std(0) + 1e-6
    see = lambda c: np.c_[(c - mu) / sd, np.ones(len(c))]
    A, share, w = see(C), _share(hz), np.zeros(C.shape[1] + 1)
    for _ in range(600):
        w -= A.T @ (share * (1 / (1 + np.exp(-A @ w)) - truth)) + .003 * np.r_[w[:-1], 0]
    return lambda c: see(c) @ w


def _spread(pic):
    """The straight-line guess sees the picture, two blurs of it, and its rings."""
    ring = np.minimum(RADIUS.astype(int), 45).ravel()
    rings = (np.bincount(ring, pic.ravel(), 46) / np.maximum(np.bincount(ring, minlength=46), 1))[ring].reshape(N, N)
    return np.stack([pic, cv2.GaussianBlur(pic, (0, 0), 1), cv2.GaussianBlur(pic, (0, 0), 2.5), rings], -1)[WATER]


class Operator:
    """The Fourier Neural Operator and its training. Input: the four looks, their
    mean, the seconds ahead, the volume now, later, and its step."""

    def __init__(self, seed=0):
        import torch
        from neuralop.models import FNO
        torch.manual_seed(seed)
        self.t = torch
        self.rng = np.random.default_rng(seed)
        self.dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        self.net = FNO(n_modes=(20, 20), in_channels=9, out_channels=1, hidden_channels=32, n_layers=4).to(self.dev)
        self.gate = torch.nn.Parameter(torch.zeros(1, device=self.dev))     # starts as "same"
        self.water = torch.tensor(WATER.astype(np.float32), device=self.dev)[None, None]

    def _batch(self, X, P, turn):
        t = self.t
        now, later = P[:, 0].astype(int), P[:, 1].astype(int)
        z = t.tensor(np.concatenate([X[now], X[later].mean(1, keepdims=True)], 1), device=self.dev)
        if turn:     # the dish is round: any turn or flip of a run is a run it could have made
            a = t.tensor(self.rng.uniform(0, 2 * np.pi, len(P)), dtype=t.float32)
            s = t.tensor(self.rng.choice([-1., 1.], len(P)), dtype=t.float32)
            A = t.stack([t.stack([s * a.cos(), -a.sin(), 0 * a], 1), t.stack([s * a.sin(), a.cos(), 0 * a], 1)], 1).to(self.dev)
            F = t.nn.functional
            z = F.grid_sample(z, F.affine_grid(A, z.shape, align_corners=False), align_corners=False)
        c = np.stack([(P[:, 2] - 5) / 3, (P[:, 4] - .17) * 20, (P[:, 5] - .17) * 20, (P[:, 5] - P[:, 4]) * 50], 1)
        c = t.tensor(c, dtype=t.float32, device=self.dev)[:, :, None, None].expand(-1, -1, N, N)
        mean = z[:, :4].mean(1, keepdim=True)
        return t.cat([z[:, :4], mean, c], 1), mean, z[:, 4:]

    def _guess(self, x, mean):
        return (mean + self.gate * self.net(x)) * self.water

    def learn(self, X, P, steps):
        t = self.t
        params = [*self.net.parameters(), self.gate]
        opt = t.optim.AdamW(params, 1e-3, weight_decay=1e-2)
        pace = t.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
        share = _share(P[:, 3])
        for _ in range(steps):
            x, mean, later = self._batch(X, P[self.rng.choice(len(P), 24, p=share)], True)
            loss = (((self._guess(x, mean) - later) * self.water) ** 2).sum() / self.water.sum() / 24
            opt.zero_grad()
            loss.backward()
            t.nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
            pace.step()
        return self

    def guess(self, X, P):
        with self.t.no_grad():
            return np.concatenate([self._guess(*self._batch(X, P[k:k + 64], False)[:2]).cpu().numpy()[:, 0]
                                   for k in range(0, len(P), 64)])


def grade(X, P, C, hidden, steps, seed=0):
    """Train without the hidden frequencies; mark every guess on them alone."""
    out = np.isin(P[:, 3], hidden)
    now, later = X[P[:, 0].astype(int)].mean(1), X[P[:, 1].astype(int)].mean(1)
    match = lambda a, b: (_unit(a[:, WATER]) * _unit(b[:, WATER])).sum(1)
    changed = 1 - match(now, later) > CHANGED
    guess = Operator(seed).learn(X, P[~out], steps).guess(X, P[out])
    some = np.random.default_rng(seed).choice(np.flatnonzero(~out), min(250, int((~out).sum())), p=_share(P[~out, 3]), replace=False)
    fit = np.linalg.lstsq(np.concatenate([_spread(m) for m in now[some]]), later[some][:, WATER].ravel(), rcond=None)[0]
    line = np.zeros_like(now[out])
    line[:, WATER] = np.stack([_spread(m) @ fit for m in now[out]])
    picture = dict(operator=match(guess, later[out]), same=match(now[out], later[out]), line=match(line, later[out]))
    warning = dict(operator=auc(1 - match(guess, now[out]), changed[out]),
                   formula=auc(formula(C[~out], changed[~out], P[~out, 3])(C[out]), changed[out]))
    return dict(hidden_hz=[float(h) for h in hidden], pairs=int(out.sum()), big_changes=int(changed[out].sum()),
                picture_match={k: round(float(v.mean()), 3) for k, v in picture.items()},
                warning={k: None if v is None else round(v, 3) for k, v in warning.items()})


def verdict(rounds):
    """What it earned: 'picture' and 'warning' each need a clear win on most hidden frequencies."""
    won = dict(picture=[r["picture_match"]["operator"] > max(r["picture_match"]["same"], r["picture_match"]["line"]) + CLEAR for r in rounds],
               warning=[r["warning"]["operator"] > r["warning"]["formula"] + CLEAR for r in rounds if r["warning"]["operator"] is not None])
    ready = {k: len(v) >= MIN_HZ and sum(v) > len(v) / 2 for k, v in won.items()}
    return dict(ready=ready, won={k: f"{sum(v)} of {len(v)}" for k, v in won.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=ROOT / "runs/relations")
    p.add_argument("--out", type=Path, default=ROOT / "runs/operator_models")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    began = time.time()
    stretches = looks(a.data)
    X, P, C = pairs(stretches) if stretches else (None, np.zeros((0, 6)), None)
    hz = sorted(set(P[:, 3]))
    print(f"{len(stretches)} stretches of sound, {len(P)} before-and-after pairs, {len(hz)} frequencies: {', '.join(f'{h:g}' for h in hz)} Hz")
    if len(hz) < MIN_HZ or len(P) < MIN_PAIRS:
        raise SystemExit(f"Not enough yet: it needs {MIN_PAIRS} pairs at {MIN_HZ} frequencies. Play with 'Record relations' ticked.")
    folds = min(FOLDS, len(hz))
    rounds = []
    for k in range(folds):
        r = grade(X, P, C, hz[k::folds], a.steps, a.seed)
        rounds.append(r)
        m, w = r["picture_match"], r["warning"]
        print(f"hiding {', '.join(f'{h:g}' for h in r['hidden_hz'])} Hz: picture match operator {m['operator']:.2f}, same {m['same']:.2f}, line {m['line']:.2f}"
              f" | warning operator {w['operator']}, formula {w['formula']} ({r['big_changes']} big changes)", flush=True)
    result = verdict(rounds)
    a.out.mkdir(parents=True, exist_ok=True)
    report = dict(made=time.strftime("%Y-%m-%d %H:%M"), stretches=len(stretches), pairs=len(P), hz=[float(h) for h in hz],
                  steps=a.steps, seed=a.seed, rounds=rounds, **result)
    if any(result["ready"].values()):      # worth keeping: learn once more from everything
        op = Operator(a.seed).learn(X, P, a.steps)
        op.t.save(dict(net={k: v.cpu() for k, v in op.net.state_dict().items() if hasattr(v, "cpu")}, gate=op.gate.detach().cpu(), n=N), a.out / "operator.pt")
        report["model"] = str(a.out / "operator.pt")
    temp = a.out / "report.tmp"
    temp.write_text(json.dumps(report, indent=2))
    os.replace(temp, a.out / "report.json")
    for k, name in (("picture", "drawing the pattern to come"), ("warning", "warning of a change")):
        print(f"{'READY' if result['ready'][k] else 'Not ready'} for {name}: it beat the simple guesses on {result['won'][k]} hidden frequencies.")
    print(f"{time.time() - began:.0f} s")


if __name__ == "__main__":
    main()

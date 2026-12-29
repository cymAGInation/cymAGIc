"""A neural operator that keeps learning from the dish.

    ~/cymAGInation/.venv-neuralop/bin/python water_learner.py            learn from what is new
    ~/cymAGInation/.venv-neuralop/bin/python water_learner.py --again    start over, oldest play first
    ~/cymAGInation/.venv-neuralop/bin/python water_learner.py --stay     stay, and learn after every play

It draws the water 2 to 8 seconds ahead from the last few seconds of pictures.
What it is told besides the pictures:

    waves across   how many waves fit across the dish at this frequency. The water
                   does not care about hertz or millimetres by themselves: a higher
                   tone in this dish is, nearly, the same thing as a bigger dish. So
                   this one number stands for both, and every new frequency also
                   teaches it something about other sizes.
    volume         now, and at the moment it has to draw
    phase angle    the water rocks at half the tone, so a still pattern looks
                   different from picture to picture. The past pictures are sorted by
                   their angle to the moment it has to draw.

HOW IT KEEPS LEARNING. Each play of a frequency is first an EXAM, before it has
seen any of it, then a LESSON. Two thirds of every lesson is old plays, every frequency
counting the same, so the new does not wash out the old. The last part of every play
is never taught, only used as a MEMORY check: a lesson that makes it worse at what
it already knew is thrown away.

GRADED FAIRLY. The exam mark is how well its drawing matches the real picture,
against two simple guesses: the past pictures of the same phase angle, averaged, and
the best straight-line blend of everything it is shown, fitted on the old plays. It is TRUSTED only when it clearly beats both on most of its last
frequencies that were new to it. Until then nothing in the finder should use it.

WHAT IT CANNOT KNOW YET. It has only ever seen one dish. Other sizes come in through
"waves across" alone, which is good physics but has not been checked on a second
dish. The size in millimetres is read off the pictures (size_of) and is only sure up
to a constant factor: the finder's own reading of the same dish is about 10% less.
Practising on cymatic_sim.py was tried and left out: its pictures are scattered
dots of light where the real water shows lace.

Kept in runs/operator_models: learner.pt and learner.json (its marks).
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")

import cv2
import numpy as np

import water_operator as wo
from water_operator import N, WATER, _share, _unit

HOME = wo.ROOT / "runs/operator_models"
CAMERA = 30.02               # pictures a second, measured from the recordings' own rhythm
PAST, MOST = 4.5, 16         # it looks back this many seconds, at this many pictures at most
LAGS = (2, 3, 4, 6, 8)       # seconds ahead
PER_PLAY = 240               # questions from one play, at most
KEEP = .2                    # the last part of a play, for the memory check
FORGOT = .01                 # a lesson may cost the old plays this much, no more
CLEAR, LAST = .01, 8         # a clear win; judged over this many frequencies new to it
STEPS = 60                   # one lesson
NEAR = .75                   # a frequency closer than this to an old one is not new


def law(hz, depth=None):
    """Waves per mm of a pattern that rocks at half of `hz` (clean water)."""
    from cymatic_sim import k_of_omega
    return k_of_omega(math.pi * hz, depth or 50.) / (2 * math.pi)


def count_waves(pics):
    """How many waves fit across the dish, read off the pictures themselves."""
    y, x = np.mgrid[:N, :N] - (N - 1) / 2
    r = np.hypot(x, y)
    window = np.where(r < .44 * N, np.cos(np.pi * r / (.88 * N)) ** 2, 0)
    f = np.fft.fftfreq(256) * N
    k = np.hypot(f[:, None], f[None])
    edge = np.geomspace(2.5, 16, 60)
    mid, where = np.sqrt(edge[1:] * edge[:-1]), np.digitize(k.ravel(), edge)
    count = np.bincount(where, minlength=61)[1:-1]
    total = 0
    for p in pics:
        p = (p - (p * window).sum() / window.sum()) * window
        s = np.bincount(where, np.abs(np.fft.fft2(p, (256, 256))).ravel() ** 2, 61)[1:-1] / np.maximum(count, 1) * mid ** 2
        total = total + s / s.sum()
    return float(mid[1:-1][np.argmax(total[1:-1])])


def size_of(plays):
    """The dish's width in mm, from its waves: the middle answer over its frequencies."""
    out = []
    for hz in sorted({p["hz"] for p in plays}):
        pics = [q for p in plays if p["hz"] == hz for q in p["pics"]]
        few = [np.mean(pics[i:i + 4], 0) for i in np.linspace(0, max(0, len(pics) - 4), 30).astype(int)]
        out.append(count_waves(few) / law(hz))
    return float(np.median(out))


def recordings(data=None):
    """Every play in the finder's recordings, oldest first:
    dict(name, hz, t, amp, pics, beat, waves)."""
    out = []
    for folder in sorted(Path(data or wo.ROOT / "runs/relations").glob("*/")):
        rows = {}
        for path in sorted(folder.glob("*.npz")):
            with np.load(path, allow_pickle=False) as d:
                drive, frames, when = d["frame_drives"], d["frames"], d["frame_times"]
            for k in np.flatnonzero(drive[:, :, 1].min(1) > wo.LOUD):
                for b in range(4):
                    rows[float(when[k, b])] = (float(drive[k, b, 0]), float(drive[k, b, 1]), frames[k, b])
        plays, last = [], None
        for t in sorted(rows):
            hz, amp, pic = rows[t]
            if last is None or hz != plays[-1]["hz"] or t - last > 6:
                plays.append(dict(name=f"{folder.name} {t:.0f}", hz=hz, t=[], amp=[], pics=[], beat=CAMERA - hz / 2))
            last = t
            plays[-1]["t"].append(t)
            plays[-1]["amp"].append(amp)
            plays[-1]["pics"].append(_even(cv2.resize(pic, (N, N), interpolation=cv2.INTER_AREA)))
        plays = [p for p in plays if len(p["t"]) >= 40]
        if plays:
            mm = size_of(plays)
            for p in plays:
                p["mm"], p["waves"] = mm, mm * law(p["hz"])
        out += plays
    return out


def _even(pic):
    pic = pic.astype(np.float32)
    return ((pic - pic[WATER].mean()) / (pic[WATER].std() + 1e-3) * WATER).astype(np.float16)


def questions(play, seed=0, most=PER_PLAY):
    """(pictures in, numbers in, the real picture) from one play, in time order.
    Pictures: the past at the same angle, the opposite, a quarter either side, all of it, the last one."""
    t, amp, pics = np.asarray(play["t"]), np.asarray(play["amp"]), np.asarray(play["pics"], np.float32)
    rng = np.random.default_rng(seed)
    P, C, Y = [], [], []
    for j in np.unique(np.linspace(0, len(t) - 1, most * 2).astype(int)):
        lag = rng.choice(LAGS)
        i = np.flatnonzero((t <= t[j] - lag) & (t > t[j] - lag - PAST))[-MOST:]
        if len(i) < 8 or t[j] - t[i[-1]] - lag > 1:
            continue
        angle = 2 * np.pi * play["beat"] * (t[i] - t[j])
        near = [np.exp(3 * np.cos(angle - turn)) for turn in (0, np.pi, np.pi / 2, -np.pi / 2)]
        P.append(np.stack([np.tensordot(w / w.sum(), pics[i], 1) for w in near] + [pics[i].mean(0), pics[i[-1]]]))
        now = amp[i[-1]]
        C.append([(t[j] - t[i[-1]] - 5) / 3, (now - .17) * 20, (amp[j] - .17) * 20, (amp[j] - now) * 50, (play["waves"] - 8) / 2])
        Y.append(pics[j])
    if not P:
        return None
    pick = np.linspace(0, len(P) - 1, min(most, len(P))).astype(int)
    return np.stack(P)[pick].astype(np.float32), np.array(C, np.float32)[pick], np.stack(Y)[pick].astype(np.float32)


def match(a, b):
    return (_unit(a[:, WATER]) * _unit(b[:, WATER])).sum(1)


def _blurs(P):
    """What the straight-line rival sees: the six pictures, each sharp and twice blurred."""
    return np.concatenate([np.stack([p, cv2.GaussianBlur(p, (0, 0), .7), cv2.GaussianBlur(p, (0, 0), 1.5)], -1)[WATER] for p in P], 1)


def blend(taught, P, rng, most=240):
    """The best straight-line mix of the same pictures, fitted on the old plays."""
    share = _share(np.array([hz for hz, _ in taught]))
    A, b = [], []
    for k in rng.choice(len(taught), most, p=share):
        q = taught[k][1]
        i = rng.integers(0, len(q[0]))
        A.append(_blurs(q[0][i])[::3])
        b.append(q[2][i][WATER][::3])
    mix = np.linalg.lstsq(np.concatenate(A), np.concatenate(b), rcond=None)[0]
    out = np.zeros((len(P), N, N), np.float32)
    out[:, WATER] = np.stack([_blurs(p) @ mix for p in P])
    return out


class Learner:
    """The Fourier Neural Operator, what it was taught, and its marks."""

    def __init__(self, seed=0, blind=()):
        import torch
        from neuralop.models import FNO
        torch.manual_seed(seed)
        self.t, self.rng, self.blind = torch, np.random.default_rng(seed), blind       # blind: numbers it is not told (for tests)
        self.dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        self.net = FNO(n_modes=(20, 20), in_channels=11, out_channels=1, hidden_channels=32, n_layers=4).to(self.dev)
        self.gate = torch.nn.Parameter(torch.zeros(1, device=self.dev))                 # starts as the same-angle guess
        self.water = torch.tensor(WATER.astype(np.float32), device=self.dev)[None, None]
        self.opt = None
        self.seen, self.marks = [], []

    def _run(self, P, C, Y=None):
        t = self.t
        z = t.tensor(P if Y is None else np.concatenate([P, Y[:, None]], 1), device=self.dev)
        if Y is not None:            # the dish is round: any turn or flip is a play it could have made
            a = t.tensor(self.rng.uniform(0, 2 * np.pi, len(P)), dtype=t.float32)
            s = t.tensor(self.rng.choice([-1., 1.], len(P)), dtype=t.float32)
            A = t.stack([t.stack([s * a.cos(), -a.sin(), 0 * a], 1), t.stack([s * a.sin(), a.cos(), 0 * a], 1)], 1).to(self.dev)
            F = t.nn.functional
            z = F.grid_sample(z, F.affine_grid(A, z.shape, align_corners=False), align_corners=False)
        C = C.copy()
        C[:, list(self.blind)] = 0
        c = t.tensor(C, device=self.dev)[:, :, None, None].expand(-1, -1, N, N)
        guess = (z[:, :1] + self.gate * self.net(t.cat([z[:, :6], c], 1))) * self.water
        return guess, None if Y is None else z[:, 6:] * self.water

    def guess(self, P, C):
        with self.t.no_grad():
            return np.concatenate([self._run(P[k:k + 64], C[k:k + 64])[0].cpu().numpy()[:, 0] for k in range(0, len(P), 64)])

    def study(self, steps, draw, rate):
        """`draw()` hands over one batch (P, C, Y)."""
        t, params = self.t, [*self.net.parameters(), self.gate]
        opt = t.optim.AdamW(params, rate / 3, weight_decay=1e-2)
        pace = t.optim.lr_scheduler.OneCycleLR(opt, rate, total_steps=steps)
        for _ in range(steps):
            guess, real = self._run(*draw())
            loss = ((guess - real) ** 2).sum() / self.water.sum() / len(guess)
            opt.zero_grad()
            loss.backward()
            t.nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
            pace.step()

    def copy(self):
        return {k: v.detach().clone() for k, v in self.net.state_dict().items() if hasattr(v, "clone")}, self.gate.detach().clone()

    def back_to(self, kept):
        self.net.load_state_dict(kept[0], strict=False)
        self.gate.data.copy_(kept[1])

    def save(self, folder=HOME):
        folder.mkdir(parents=True, exist_ok=True)
        net, gate = self.copy()
        self.t.save(dict(net={k: v.cpu() for k, v in net.items()}, gate=gate.cpu()), folder / "learner.tmp")
        os.replace(folder / "learner.tmp", folder / "learner.pt")
        (folder / "learner.part").write_text(json.dumps(dict(at=time.strftime("%Y-%m-%d %H:%M"), seen=self.seen, marks=self.marks, **self.trust()), indent=1))
        os.replace(folder / "learner.part", folder / "learner.json")

    def load(self, folder=HOME):
        if (folder / "learner.pt").exists() and (folder / "learner.json").exists():
            d = self.t.load(folder / "learner.pt", map_location=self.dev, weights_only=True)
            self.back_to((d["net"], d["gate"]))
            book = json.loads((folder / "learner.json").read_text())
            self.seen, self.marks = book["seen"], book["marks"]
        return self

    def trust(self):
        new = [m for m in self.marks if m["new"]][-LAST:]
        won = sum(m["operator"] > max(m["same_angle"], m["blend"]) + CLEAR for m in new)
        return dict(trusted=len(new) >= 5 and won > len(new) / 2, won=f"{won} of its last {len(new)} new frequencies")


def keep_learning(learner, plays, steps=STEPS, say=print):
    """Exam, lesson, memory check, for every play it has not had yet."""
    taught, checks = [], []

    def file(play, q):
        cut = max(1, int(len(q[0]) * (1 - KEEP)))
        taught.append((play["hz"], [a[:cut] for a in q]))
        checks.append((play["hz"], [a[cut:] for a in q]))

    def recall():
        by = {}
        for hz, q in checks[:-1]:
            if len(q[0]):
                by.setdefault(hz, []).append(match(learner.guess(q[0], q[1]), q[2]).mean())
        return np.mean([np.mean(v) for v in by.values()]) if by else None

    for play in plays:
        q = questions(play)
        if q is None or len(q[0]) < 10:
            continue
        if play["name"] in learner.seen:
            file(play, q)
            continue
        new = all(abs(play["hz"] - hz) > NEAR for hz, _ in taught)
        mark = dict(play=play["name"], hz=round(play["hz"], 2), waves=round(play["waves"], 2), new=new, n=len(q[0]),
                    operator=match(learner.guess(q[0], q[1]), q[2]), same_angle=match(q[0][:, 0], q[2]),
                    blend=match(blend(taught, q[0], learner.rng), q[2]) if taught else match(q[0][:, 0], q[2]),
                    average=match(q[0][:, 4], q[2]), last=match(q[0][:, 5], q[2]))
        mark = {k: round(float(v.mean()), 4) if isinstance(v, np.ndarray) else v for k, v in mark.items()}
        file(play, q)
        old = _share(np.array([hz for hz, _ in taught[:-1]])) if len(taught) > 1 else None

        def draw():
            parts = [(taught[-1][1], 24 if old is None else 8)]
            if old is not None:
                parts += [(taught[k][1], 2) for k in learner.rng.choice(len(old), 8, p=old)]
            got = [[a[k] for a in part] for part, n in parts for k in (learner.rng.integers(0, len(part[0]), n),)]
            return [np.concatenate([g[i] for g in got]) for i in range(3)]

        before, kept = recall(), learner.copy()
        learner.study(steps, draw, 1e-3)
        after = recall()
        mark["memory"] = None if before is None else [round(float(before), 4), round(float(after), 4)]
        mark["kept"] = bool(before is None or after > before - FORGOT)
        if not mark["kept"]:
            learner.back_to(kept)
        learner.seen.append(play["name"])
        learner.marks.append(mark)
        if say:
            say(f"{play['hz']:5.1f} Hz {'NEW ' if new else 'seen'} {mark['waves']:4.1f} waves | exam: operator {mark['operator']:.3f}, same angle {mark['same_angle']:.3f}, "
                f"blend {mark['blend']:.3f} | memory {mark['memory']}{'' if mark['kept'] else '  lesson thrown away'}", flush=True)
    return learner


def quiet(data=None, seconds=60):
    """Nothing recorded for a while: whoever was playing has finished."""
    newest = max((p.stat().st_mtime for p in Path(data or wo.ROOT / "runs/relations").glob("*/*.npz")), default=0)
    return time.time() - newest > seconds, newest


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--again", action="store_true")
    p.add_argument("--stay", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    learner = Learner(a.seed)
    if not a.again:
        learner.load()
    done = None
    while True:
        still, newest = quiet()
        if not a.stay or (still and newest != done):
            had = len(learner.seen)
            keep_learning(learner, recordings())
            done = newest
            if len(learner.seen) > had or not a.stay:
                learner.save()
                t = learner.trust()
                print(("TRUSTED" if t["trusted"] else "Not trusted yet") + f": it clearly beat both simple guesses on {t['won']}.", flush=True)
        if not a.stay:
            return
        time.sleep(20)


if __name__ == "__main__":
    main()

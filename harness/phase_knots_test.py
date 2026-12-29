"""phase_view.py's knot points and braid, on fake water with known answers
and on Jeff's saved 42.1 Hz frames of 12-14.

Fakes (40 pictures at scattered moments of the cycle, camera noise on top):
    lattice    three waves crossing at 120 deg: a lattice of knot points,
               alternating ways round, at known places
    standing   a plain standing wave (everything in or out of step): no knot
               points, only still lines
    arms       a 4-arm pattern turning round the centre: four knot points
               round the middle, all the same way
    orbit      two knot points going slowly round each other over the
               seconds: one braid crossing
    still      the same two held still: no crossing
Knot lines through the cycle (knot points followed moment by moment):
    knots turning  two knot points going round each other once a cycle: linked
    knots still    the same two held still: not linked
    lattice        the three-wave lattice: knot lines straight through, none linked
    part cycle     pictures that cover only part of the cycle: no reading
Real: the rings, the blobby rings, the full pattern and the drive off.

    python3 harness/phase_knots_test.py [out.png]
"""
import os
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if os.path.exists(os.path.join(HERE, "phase_view.py")):
    sys.path.insert(0, HERE)            # a working copy beside this file
else:
    sys.path.insert(0, ROOT)
import numpy as np
import cv2
import phase_view as pv

pv.SAY_S = 1e20
N = pv.RES
yy, xx = np.mgrid[:N, :N].astype(float)
C = (N - 1) / 2.0
rng = np.random.default_rng(3)
DATA = Path(ROOT) \
    / "harness" / "data" / "dish_2026-12-14_42Hz"


def movie(field, frames=40, t0=0):
    """Pictures of the complex field c (c may change with the frame number)
    caught at scattered moments of its cycle."""
    out = []
    for k in range(t0, t0 + frames):
        c = field(k)
        th = 2 * np.pi * ((k * 0.37) % 1.0)
        g = 128 + 45 * np.real(c * np.exp(-1j * th)) / np.abs(c).max() + rng.normal(0, 3, (N, N))
        out.append(np.clip(g, 0, 255).astype(np.uint8))
    return out


def lattice(k):
    lam = 26.0
    kk = 2 * np.pi / lam
    return sum(np.exp(1j * kk * ((xx - C) * np.cos(a) + (yy - C) * np.sin(a)))
               for a in (0.0, 2 * np.pi / 3, 4 * np.pi / 3))


def standing(k):
    kk = 2 * np.pi / 26.0
    return np.cos(kk * (xx - C)) * np.cos(kk * (yy - C)) + 0j


def arms(k):
    z = ((xx - C) + 1j * (yy - C)) / 40.0
    return (z ** 4 - 0.5 ** 4) * np.exp(-np.abs(z) ** 2 / 2)


def pair(turn_per_frame):
    def f(k):
        a = 0.6 + turn_per_frame * k
        z = (xx - C) + 1j * (yy - C)
        p = 22 * np.exp(1j * a)
        return (z - p) * (z + p) * np.exp(-np.abs(z) ** 2 / (2 * 55.0 ** 2))
    return f


def knot_movie(F, frames=40, step=0.37):
    """Pictures Re(F(theta)) of a complex wave F (forward-turning parts only),
    caught at scattered moments (step of a turn)."""
    out = []
    top = max(np.abs(F(t)).max() for t in np.linspace(0, 2 * np.pi, 8))
    for k in range(frames):
        th = 2 * np.pi * ((k * step) % 1.0)
        g = 128 + 100 * np.real(F(th)) / top + rng.normal(0, 3, (N, N))
        out.append(np.clip(g, 0, 255).astype(np.uint8))
    return out


def two_knots(a, turning):
    """Two knot points a px from the centre, going round each other once a
    cycle (turning) or held still."""
    z = (xx - C) + 1j * (yy - C)
    env = np.exp(-np.abs(z) ** 2 / (2 * 45.0 ** 2))
    def F(th):
        p = a * np.exp(1j * th) if turning else a + 0j
        return (z - p) * (z + p) * np.exp(1j * th) * env      # z^2 e^(i th) - a^2 e^(3i th): both forward
    return F


def view_of(frames, hz=42.1, amp=0.2, every=8):
    """Feed the pictures in; work the picture out every `every` frames (the
    finder's once a second at 8 fps) once there are enough."""
    v = pv.PhaseView()
    for i, g in enumerate(frames):
        v.update(g, hz, amp, t=i / 8.0)
        if i + 1 >= pv.WINDOW // 2 and (i + 1) % every == 0:
            v._work_out()
    return v


def exact_points(field):
    return pv._knot_points(pv._smooth(field(0)), np.zeros((N, N)), pv._disc(N))


def line(name, v, extra=""):
    pts = v.knot_pts
    n = "no loop" if pts is None else f"{len(pts)} knot points (+{int((pts[:, 2] > 0).sum())} / -{int((pts[:, 2] < 0).sum())}), turns {int(pts[:, 2].sum()):+d}"
    print(f"{name:13s} {n:52s} scrambled {v.knot_twin:3d}   braid {v.braid()}  {extra}")


def main(out):
    tiles, fails = [], []

    v = view_of(movie(lattice))
    ex = exact_points(lattice)
    line("lattice", v, f"(the field itself has {len(ex)})")
    found = v.knot_pts
    if found is None or abs(len(found) - len(ex)) > 0.1 * len(ex):
        fails.append("lattice: count off")
    else:
        d = np.hypot(found[:, None, 0] - ex[None, :, 0], found[:, None, 1] - ex[None, :, 1])
        j = d.argmin(1)
        agree = np.sign(found[:, 2]) == np.sign(ex[j, 2])
        if agree.mean() < 0.5:
            agree = ~agree              # the cycle can be read either way round: all ways flip together
        same = (d.min(1) < 2.0) & agree
        print(f"{'':13s} {same.mean():.0%} land within 2 px of a true one, the same way round (up to one flip of all)")
        if same.mean() < 0.9:
            fails.append("lattice: places/ways wrong")
    if v.knot_twin > 0.05 * max(len(ex), 1):
        fails.append("lattice: scrambled gives too many")
    tiles.append(("lattice", movie(lattice, 1)[0], v.rgb))

    v = view_of(movie(standing))
    line("standing", v)
    if v.knot_pts is not None and len(v.knot_pts) > 2:
        fails.append("standing: knot points on a plain standing wave")
    tiles.append(("standing", movie(standing, 1)[0], v.rgb))

    v = view_of(movie(arms))
    line("arms", v)
    near = v.knot_pts[np.hypot(v.knot_pts[:, 0] - C, v.knot_pts[:, 1] - C) < 30] if v.knot_pts is not None else np.zeros((0, 3))
    print(f"{'':13s} turns within 30 px of the centre: {int(near[:, 2].sum()):+d} (4 expected, either sign)")
    if abs(int(near[:, 2].sum())) != 4:
        fails.append("arms: centre does not turn 4 times")
    tiles.append(("4 arms turning", movie(arms, 1)[0], v.rgb))

    frames = 8 * 40                                   # 40 seconds at 8 fps
    v = view_of(movie(pair(1.5 * np.pi / frames), frames))  # three quarters of a turn round each other
    line("orbit", v)
    if v.braid()[1] != 1:
        fails.append("orbit: not one crossing")
    tiles.append(("pair going round", movie(pair(1.5 * np.pi / frames), 1, frames - 1)[0], v.rgb))

    v = view_of(movie(pair(0.0), frames))
    line("still", v)
    if v.braid()[1] != 0:
        fails.append("still: crossings with nothing moving")

    for name, movie_, want in [("knots turning", knot_movie(two_knots(14.0, True)), (2, 1, 1)),
                               ("knots still", knot_movie(two_knots(14.0, False)), (2, 1, 0)),
                               ("lattice", movie(lattice), (None, None, 0))]:
        v = view_of(movie_)
        c, t = v.cyc or {}, v.cyc_twin or {}
        print(f"{name:13s} {v.cycle_words().replace(chr(10), '; ')}")
        got = (c.get("closed"), c.get("pairs"), c.get("linked"))
        if any(w is not None and g != w for g, w in zip(got, want)):
            fails.append(f"{name}: closed/pairs/linked {got}, wanted {want}")
        if t.get("linked", 0):
            fails.append(f"{name}: scrambled pictures link")
        if name != "lattice":
            tiles.append((name, movie_[0], v.rgb))
    v = view_of(knot_movie(two_knots(14.0, True), step=0.004))
    print(f"{'part cycle':13s} {v.cycle_words()}")
    if not (v.cyc and "why" in v.cyc):
        fails.append("part cycle: read a braid from part of a cycle")

    for name, folder in [("rings", "rings_amp0.146"), ("blobby", "blobby_amp0.18"),
                         ("full pattern", "pattern_amp0.20"), ("drive off", "flat_drive_off")]:
        files = sorted((DATA / folder).glob("*.jpg"))
        if not files:
            print(f"{name:13s} (no saved frames)")
            continue
        imgs = []
        for f in files:
            g = cv2.imread(str(f), 0)
            n = g.shape[0]
            r = int(n / 2 / 1.08)
            imgs.append(g[n // 2 - r:n // 2 + r, n // 2 - r:n // 2 + r])
        v = view_of(imgs)
        line(name, v, f"({len(files)} frames)")
        print(f"{'':13s} {v.cycle_words().replace(chr(10), '; ')}")
        tiles.append((name + " (real)", cv2.resize(imgs[-1], (N, N), interpolation=cv2.INTER_AREA), v.rgb))

    W = N
    sheet = np.full((2 * W + 40, len(tiles) * (W + 10) + 10, 3), 16, np.uint8)
    for j, (name, cam, rgb) in enumerate(tiles):
        x = 10 + j * (W + 10)
        sheet[30:30 + W, x:x + W] = cv2.cvtColor(cam, cv2.COLOR_GRAY2RGB)
        sheet[40 + W:40 + 2 * W, x:x + W] = rgb if rgb is not None else 0
        cv2.putText(sheet, name, (x, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 240), 1, cv2.LINE_AA)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cv2.imwrite(out, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print("picture:", out)
    print("FAILED: " + "; ".join(fails) if fails else "PHASE KNOTS: passed")
    return not fails


if __name__ == "__main__":
    o = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "tmp", "phase_knots.png")
    sys.exit(0 if main(o) else 1)

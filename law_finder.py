"""Can the law of motion be found in the water? Step 1 of finding the laws
underneath a cymatic, tried first on the simulation, where the law is known.

WHAT IT DOES
1. Runs the physics (cymatic_sim.py) from flat water. The shaking is raised
   and lowered partway through, so the law has something to explain.
2. Measures, from the water's height at points across the dish alone, the
   main pattern's shape and how strong it is at every moment, a(t). (The
   strongest shared shape in the recording; no physics used.)
3. Searches for the law: which combination of candidate pieces explains how
   the strength changes, a''. The pieces are the strength a, its speed a',
   the shaking D = G cos(W t) (known: it is what we drive with), and their
   products and powers. Every combination of up to five pieces is tried; the
   best of each size is kept, simplest first.
4. Compares the constants it found with what the physics says they should
   be. If the search works, the law it picks should be the pumped swing
   (Mathieu, with a cap):

       a'' = -w0^2 a  - 2 gamma a'  + kappa D a  - beta a^3

   w0^2 from the water-wave law at the pattern's k, kappa = k tanh(k h).

Run:   python3 law_finder.py             (a window; buttons for 30-75 Hz)
       python3 law_finder.py --text --hz 45
"""
import argparse
import itertools
import math
import time

import numpy as np
from scipy import optimize, signal, special

import cymatic_sim as sim

G = sim.G


# ── 1. the physics, recorded ──
def record(hz, seed=0, spacing=1.0, schedule=((0.0, 1.4), (40.0, 1.9), (55.0, 1.15)), end=70.0,
           progress=None):
    """Run the simulation at `hz` from flat water with the shaking stepped as
    in `schedule` [(from time s, x onset)], recording the water's height on
    an even grid of points (`spacing` mm apart) over the whole dish, 32 times
    per drive period. Returns a dict. (The heights are kept as the mix of the
    dish's modes that makes them, which is the same water, stored smaller.)"""
    dish = sim.Dish(hz, seed=seed)
    onset = dish.onset_g()
    ax = np.arange(-dish.radius, dish.radius + 1e-9, spacing)
    gx, gy = np.meshgrid(ax, ax)
    inside = np.hypot(gx, gy) < dish.radius
    x, y = gx[inside], gy[inside]
    r, th = np.hypot(x, y), np.arctan2(y, x)
    # The height at these points is a fixed mix of each mode's amount.
    basis = np.array([dish._shape(m, k, o, r, th)[0] / dish.norm[i]
                      for i, (m, n, k, o, kind) in enumerate(dish.modes)])
    dt = 1.0 / (hz * 32)
    steps = int(end / dt)
    amounts = np.zeros((steps, len(dish.modes)))
    shake = np.zeros(steps)
    times = np.zeros(steps)
    level = np.zeros(steps)
    size = np.zeros(steps)                            # how much the water moves, for the window
    gram = basis @ basis.T / basis.shape[1]           # size^2 = q . gram . q
    for i in range(steps):
        t_now = (i + 1) * dt
        mult = [x for (t0, x) in schedule if t_now - dt >= t0 - 1e-12][-1]
        dish.drive_g = mult * onset
        dish.advance(dt)
        amounts[i] = dish.q
        times[i] = dish.t
        shake[i] = dish.drive_g * G * math.cos(dish.W * dish.t)
        level[i] = mult
        size[i] = math.sqrt(max(float(dish.q @ gram @ dish.q), 0.0))
        if progress and (i % 2000 == 0 or i == steps - 1):
            progress(f"Running the physics at {hz:g} Hz: {dish.t:.0f} of {end:.0f} seconds of water. "
                     "The pattern grows out of flat water...",
                     live=dict(t=times[:i + 1].copy(), size=size[:i + 1].copy(), level=level[:i + 1].copy(),
                               x=x, y=y, water=dish.q @ basis, end=end))
    m, n, _ = dish.strongest(1)[0]
    i0 = [i for i, md in enumerate(dish.modes) if md[:2] == (m, n)][0]
    truth = dict(m=m, n=n, k=dish.k[i0], w0=float(dish.w[i0]), gamma=float(dish.gamma[i0]),
                 kappa=float(dish.kappa[i0]), damping=dish.damping, hz=hz, onset=onset)
    return dict(r=r, th=th, t=times, amounts=amounts, basis=basis, D=shake, level=level, dt=dt,
                truth=truth, radius=dish.radius, depth=dish.depth, size=size)


# ── 2. measuring the pattern from the water ──
def measure(rec):
    """The main shared shape across the recording (its spatial pattern) and
    how strong it is at every moment, by principal components; then the
    shape's k and m fitted as a dish shape J_m(k r) cos(m theta - a)."""
    Q, B = rec["amounts"], rec["basis"]            # heights = Q @ B
    C = B.T @ (Q.T @ Q) @ B
    vals, vecs = np.linalg.eigh(C)
    u = vecs[:, -1]
    a = Q @ (B @ u)
    if np.abs(a).max() > 0:
        u, a = u / np.abs(a).max(), a / np.abs(a).max()
    # Which dish shape is it: J_m(k r) cos(m theta - alpha), best over m and k.
    r, th = rec["r"], rec["th"]
    best = (np.inf, 0, 0.0)
    for m in range(0, 25):
        for k in np.linspace(0.05, 2.5, 250):
            jm = special.jv(m, k * r)
            A = np.c_[jm * np.cos(m * th), jm * np.sin(m * th)] if m else jm[:, None]
            c, *_ = np.linalg.lstsq(A, u, rcond=None)
            err = float(np.sum((A @ c - u) ** 2))
            if err < best[0]:
                best = (err, m, k)
    _, m, k0 = best

    def err_k(k):
        jm = special.jv(m, k * r)
        A = np.c_[jm * np.cos(m * th), jm * np.sin(m * th)] if m else jm[:, None]
        c, *_ = np.linalg.lstsq(A, u, rcond=None)
        return float(np.sum((A @ c - u) ** 2))
    k = optimize.minimize_scalar(err_k, bounds=(k0 - 0.02, k0 + 0.02), method="bounded").x
    fit = 1 - err_k(k) / float(np.sum((u - u.mean()) ** 2))
    return dict(a=a, u=u, m=m, k=float(k), shape_fit=fit)


# ── 3. searching for the law ──
def library(a, v, D, S):
    """The candidate pieces, named."""
    return {
        "a": a, "a'": v, "a²": a * a, "a·a'": a * v, "a'²": v * v, "a³": a ** 3,
        "a²·a'": a * a * v, "a·a'²": a * v * v, "a'³": v ** 3, "1": np.ones_like(a),
        "D": D, "D·a": D * a, "D·a'": D * v, "D·a²": D * a * a, "D·a³": D * a ** 3,
        "S·a": S * a,
    }


def derivatives(a, dt):
    # Speed and push from the height: a curve of order 8 through 11 samples
    # (a third of a drive period). Lower orders blunt the fastest wiggles,
    # where the pumping shows: order 5 over 9 samples read the pumping 0.3%
    # low, enough to move where one pattern takes over from another.
    v = signal.savgol_filter(a, 11, 8, deriv=1, delta=dt)
    acc = signal.savgol_filter(a, 11, 8, deriv=2, delta=dt)
    return v, acc


def away_from_steps(rec):
    """Moments not within 0.1 s of a change in the shaking (the push jumps
    there, and no smooth curve through the samples can follow a jump)."""
    t = rec["t"]
    starts = np.array([s for s, _ in rec.get("schedule", ((0.0, 0.0),))][1:])
    if not len(starts):
        return np.ones(len(t), bool)
    return np.min(np.abs(t[:, None] - starts[None, :]), axis=1) >= 0.1


def search(rec, meas, max_terms=6, progress=None):
    """Every combination of up to `max_terms` pieces, fitted to a'' by least
    squares; the best of each size, simplest first."""
    a = meas["a"]
    dt = rec["dt"]
    v, acc = derivatives(a, dt)
    D = rec["D"]
    W = 2 * math.pi * rec["truth"]["hz"]
    S = np.abs(D).max() * np.sin(W * rec["t"])      # the shaking's quarter-turned partner
    # Only where there is a pattern to read, and away from the ends.
    env = np.abs(signal.hilbert(a))
    use = (env > 0.02 * env.max())
    use[:20] = use[-20:] = False
    lib = library(a, v, D, S)
    names = list(lib)
    M = np.stack([lib[n][use] for n in names], axis=1)
    y = acc[use]
    scale = np.linalg.norm(M, axis=0)
    scale[scale == 0] = 1.0
    Mn = M / scale
    ys = float(np.sum((y - y.mean()) ** 2))
    fame = {}
    tried = 0
    for size in range(1, max_terms + 1):
        for combo in itertools.combinations(range(len(names)), size):
            A = Mn[:, combo]
            c, res, rank, _ = np.linalg.lstsq(A, y, rcond=None)
            if rank < size:
                continue
            sse = float(res[0]) if len(res) else float(np.sum((A @ c - y) ** 2))
            tried += 1
            if size not in fame or sse < fame[size][0]:
                fame[size] = (sse, combo, c / scale[list(combo)])
        if progress:
            partial = [dict(size=sz, explained=1 - fame[sz][0] / ys,
                            terms=[(names[i], float(c)) for i, c in zip(fame[sz][1], fame[sz][2])])
                       for sz in sorted(fame)]
            progress(f"Searching for the law: {tried:,} combinations tried, up to {size} ingredients...",
                     hall=partial, pred=dict(a=a, v=v, acc=acc, D=D))
    out = []
    for size in sorted(fame):
        sse, combo, coef = fame[size]
        out.append(dict(size=size, explained=1 - sse / ys,
                        terms=[(names[i], float(c)) for i, c in zip(combo, coef)]))
    return out, dict(a=a, v=v, acc=acc, use=use, tried=tried)


def choose(hall_):
    """PySR's "score" rule: the law whose last piece cut the unexplained part
    the most (score = -log(loss ratio) per piece added). Fraction explained
    is no guide here: the spring-back term alone explains 99.7% of a'', and
    all the rest of the physics lives in what remains."""
    loss = [max(1 - h["explained"], 1e-15) for h in hall_]
    best, best_score = hall_[0], -math.inf
    for i, h in enumerate(hall_):
        score = (-math.log(loss[i] / loss[i - 1]) / (h["size"] - hall_[i - 1]["size"])
                 if i else 0.0)
        h["score"] = score
        if score > best_score:
            best, best_score = h, score
    return best


def law_text(h):
    parts = []
    for name, c in h["terms"]:
        mag = f"{abs(c):.4g}"
        parts.append(f"{'-' if c < 0 else '+'} {mag}·{name}" if name != "1" else f"{'-' if c < 0 else '+'} {mag}")
    s = " ".join(parts)
    return "a'' = " + (s[2:] if s.startswith("+ ") else s)


# ── 4. against the physics ──
def judge(h, meas, rec):
    tr = rec["truth"]
    depth, radius = rec["depth"], rec["radius"]
    k = meas["k"]
    coef = dict(h["terms"])
    w0_law = float(sim.omega_of_k(k, depth))
    kappa_law = k * math.tanh(k * depth)
    gamma_sim = tr["gamma"]
    allowed = special.jnp_zeros(meas["m"], 40) / radius if meas["m"] else special.jnp_zeros(0, 40) / radius
    k_near = float(allowed[np.argmin(np.abs(allowed - k))])
    rows = []
    rows.append(("the pattern's shape", abs(k / k_near - 1) < 0.01 and meas["shape_fit"] > 0.95,
                 f"measured J{meas['m']}({k:.4f}·r)·cos({meas['m']}θ); the dish allows k = {k_near:.4f}"))
    rows.append(("springs back at its own frequency", "a" in coef and abs(-coef["a"] / w0_law ** 2 - 1) < 0.02,
                 f"found {-coef.get('a', 0):.0f}·a; the wave law at k gives w0² = {w0_law ** 2:.0f}"))
    rows.append(("pumped by the shaking", "D·a" in coef and abs(coef["D·a"] / kappa_law - 1) < 0.03,
                 f"found {coef.get('D·a', 0):.4f}·D·a; k·tanh(k·h) = {kappa_law:.4f}"))
    rows.append(("fades", "a'" in coef and abs(-coef["a'"] / (2 * gamma_sim) - 1) < 0.1,
                 f"found {-coef.get(chr(97) + chr(39), 0):.3f}·a'; 2γ = {2 * gamma_sim:.3f} "
                 f"(water's viscosity 2νk² x the sim's damping {tr['damping']:g})"))
    rows.append(("caps its growth", "a³" in coef and coef["a³"] < 0,
                 f"found {coef.get('a³', 0):.4g}·a³ (negative = growth slows as it gets big)"))
    expected = {"a", "a'", "D·a", "a³"}
    extra = sorted(set(coef) - expected)
    missing = sorted(expected - set(coef))
    # D alone is the shaking pushing directly: the wall's rings, which move at
    # the drive frequency and leak a little into the measured strength.
    unexplained = [e for e in extra if e != "D"]
    note = ("exactly the four pieces of the pumped swing" if not extra else
            "the four pieces of the pumped swing, plus D: the shaking pushing directly "
            "(the wall's rings leaking into the measurement)" if extra == ["D"] else
            f"extra: {', '.join(extra)}")
    rows.append(("nothing unexplained", not missing and not unexplained,
                 note if not missing else f"missing: {', '.join(missing)}; {note}"))
    return rows


PLAIN = {
    "a": ("SPRING", "pulls the water back to flat (gravity, surface tension)"),
    "a'": ("FRICTION", "slows it down (the water's stickiness)"),
    "D·a": ("PUMPING", "the shaking pushes it higher every swing"),
    "a³": ("LIMIT", "stops it growing too big"),
}
TERM_LABEL = {"a": "spring", "a'": "friction", "D·a": "pumping", "a³": "limit",
              "D": "wall rings"}


def labelled(prefix, parts, centre=True):
    """An equation line and a line of labels, each label under its term
    (monospace). parts: [(term text, label)]."""
    eq, lab = prefix, " " * len(prefix)
    for i, (term, label) in enumerate(parts):
        w = max(len(term), len(label))
        sep = "  " if i else ""
        eq += sep + (term.center(w) if centre else term.ljust(w))
        lab += sep + (label.center(w) if centre else label.ljust(w))
    return eq.rstrip(), lab.rstrip()


def motion_equation(h):
    parts = []
    for i, (name, c) in enumerate(h["terms"]):
        mag = f"{abs(c):.4g}"
        sign = "−" if c < 0 else "+"
        term = (f"{'−' if c < 0 else ''}{mag}·{name}" if i == 0 else f"{sign} {mag}·{name}") \
            if name != "1" else f"{sign} {mag}"
        parts.append((term, TERM_LABEL.get(name, "junk")))
    return labelled("a'' = ", parts)


def shape_equation(meas):
    m, k = meas["m"], meas["k"]
    shape = f"J{m}({k:.4f}·r)" + (f" · cos({m}θ)" if m > 1 else " · cos(θ)" if m == 1 else "")
    what = ("rings" if m == 0 else f"the {2 * m}-lobe shape, one the dish allows")
    return labelled("η   = ", [("a(t) ·", "how big"), (shape, what)], centre=False)


def shape_words(m):
    if m == 0:
        return "rings"
    if m == 1:
        return "2 lobes: one side up while the other side is down"
    return f"{2 * m} lobes around the dish: {m} up while the other {m} are down"


def plain_report(h, meas, rec, hall_):
    """(works, verdict, [(ok, line)], ladder) in plain words."""
    ok = {name: good for name, good, _ in judge(h, meas, rec)}
    coef = dict(h["terms"])
    k, depth = meas["k"], rec["depth"]
    w0_law = float(sim.omega_of_k(k, depth))
    kappa_law = k * math.tanh(k * depth)
    gamma = rec["truth"]["gamma"]

    def off(found, law):
        return abs(found / law - 1)
    lines = []
    shape_ok = ok["the pattern's shape"]
    lines.append((shape_ok, f"THE SHAPE: {shape_words(meas['m'])}. "
                  + ("It is one of the shapes this dish allows." if shape_ok
                     else "That is NOT a shape this dish allows.")))
    checks = [("a", ok["springs back at its own frequency"], lambda c: off(-c, w0_law ** 2)),
              ("a'", ok["fades"], lambda c: off(-c, 2 * gamma)),
              ("D·a", ok["pumped by the shaking"], lambda c: off(c, kappa_law)),
              ("a³", ok["caps its growth"], None)]
    for name, good, err in checks:
        title, what = PLAIN[name]
        if name not in coef:
            lines.append((False, f"{title}: {what}. NOT FOUND."))
        elif err is None:
            lines.append((good, f"{title}: {what}. Found." if good
                          else f"{title}: {what}. Found, but pointing the wrong way."))
        else:
            e = err(coef[name])
            lines.append((good, f"{title}: {what}. Found; its strength matches the physics "
                                f"(off by {max(e, 0.001):.1%})." if good
                          else f"{title}: {what}. Found, but its strength is off from the physics by {e:.0%}."))
    others = len(library(*(np.zeros(1),) * 4)) - len(PLAIN)
    extra = [n for n in coef if n not in PLAIN]
    junk = [n for n in extra if n != "D"]
    if not extra:
        lines.append((True, f"LEFT OUT: all {others} other ingredients it was offered. Correct: none of them belong."))
    elif not junk:
        lines.append((True, "ALSO KEPT: the shaking pushing on its own. That is the wall's rings leaking "
                            "into the measurement: real, just not part of the pattern."))
    else:
        lines.append((False, f"ALSO KEPT: {len(junk)} ingredient(s) that don't belong."))
    works = all(g for g, _ in lines)
    verdict = ("IT WORKS: it found the equation, and every number in it matches the physics." if works
               else "NOT WORKING YET: see the red lines below.")
    steps = []
    for i, hh in enumerate(hall_):
        word = ("rough" if i == 0 else "much better" if hh["score"] > 1.5
                else "a bit better" if hh["score"] > 0.5 else "no real gain")
        steps.append(f"{hh['size']}: {word}" + ("  [picked]" if hh is h else ""))
    ladder = "How many ingredients the law needs (best law with 1, 2, 3... ingredients):\n" + "  ->  ".join(steps)
    return works, verdict, lines, ladder


def run(hz, seed=0, progress=None):
    rec = record(hz, seed=seed, progress=progress)
    if progress:
        progress("Finding the pattern's shape in the water...")
    meas = measure(rec)
    if progress:
        progress(f"Found the shape: {shape_words(meas['m'])}. Now searching for the law...", meas=meas)
    hall_, extra = search(rec, meas, progress=progress)
    h = choose(hall_)
    return rec, meas, hall_, h, judge(h, meas, rec), extra


# ── the window ──
def ingredient_words(terms):
    out = []
    for name, c in terms:
        if name in PLAIN:
            out.append(PLAIN[name][0].lower())
        elif name == "D":
            out.append("the shaking alone")
        else:
            out.append(f"junk ({name})")
    return " + ".join(out)


def window(hz=30.0, seed=0, show=True):
    """Everything on screen while it happens. With show=False returns
    (fig, frame, state, start) for testing."""
    import threading
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.widgets import Button

    fig = plt.figure("Finding what drives a cymatic", figsize=(14, 8.8))
    ax_a = fig.add_axes([0.05, 0.66, 0.55, 0.27])
    ax_z = fig.add_axes([0.05, 0.45, 0.55, 0.14])
    ax_s = fig.add_axes([0.66, 0.45, 0.3, 0.48])
    status = fig.text(0.05, 0.415, "", fontsize=10, va="top")
    # The equations, big, each with a line of plain labels under its terms.
    eq_txt = [fig.text(0.05, 0.38 - 0.032 * i - (0.012 if i >= 2 else 0), "", fontsize=12.5,
                       family="monospace", va="top", color="black" if i % 2 == 0 else "#7a7a7a")
              for i in range(4)]
    verdict_txt = fig.text(0.05, 0.235, "", fontsize=12, weight="bold", va="top")
    check_txt = [fig.text(0.05, 0.198 - 0.025 * i, "", fontsize=9, va="top") for i in range(7)]
    fame_title = fig.text(0.62, 0.415, "", fontsize=9, va="top")
    fame_lines = [fig.text(0.62, 0.388 - 0.028 * i, "", fontsize=7.5, family="monospace", va="top")
                  for i in range(6)]
    fame_txt = fig.text(0.05, 0.008, "", fontsize=8, va="bottom", color="0.35")
    st = {"run": 0, "status": "", "live": None, "meas": None, "hall": None, "pred": None,
          "result": None, "ver": 0, "drawn": -1}

    def blank():
        for ax, title in ((ax_a, "1. How big the pattern is, moment by moment"),
                          (ax_z, "2. Does the law it found predict the real water?"),
                          (ax_s, "3. The water")):
            ax.clear()
            ax.set_title(title, fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
        ax_s.set_aspect("equal")
        verdict_txt.set_text("")
        fame_txt.set_text("")
        fame_title.set_text("")
        for t in check_txt + eq_txt + fame_lines:
            t.set_text("")

    def worker(run_id, hz):
        def progress(msg, **data):
            if run_id != st["run"]:
                return
            st["status"] = msg
            for key in ("live", "meas", "hall", "pred"):
                if key in data:
                    st[key] = data[key]
            st["ver"] += 1
        try:
            res = run(hz, seed, progress)
        except Exception as e:
            st["status"] = f"failed: {e!r}"
            st["ver"] += 1
            return
        if run_id == st["run"]:
            st["result"] = res
            st["status"] = (f"{hz:g} Hz: done. Tried {res[5]['tried']:,} combinations of 16 ingredients "
                            "(it was told nothing about which matter).")
            st["ver"] += 1

    def start(hz):
        st["run"] += 1
        for key in ("live", "meas", "hall", "pred", "result"):
            st[key] = None
        st["status"] = f"Starting {hz:g} Hz..."
        st["ver"] += 1
        blank()
        threading.Thread(target=worker, args=(st["run"], hz), daemon=True).start()

    buttons = []
    for i, h in enumerate((30.0, 45.0, 60.0, 75.0)):
        b = Button(fig.add_axes([0.66 + 0.075 * i, 0.03, 0.07, 0.045]), f"{h:g} Hz")
        b.on_clicked(lambda _e, hh=h: start(hh))
        buttons.append(b)
    fig._buttons = buttons

    def draw_size(t, size, level, end):
        ax_a.clear()
        ax_a.set_title("1. How big the pattern is, moment by moment (blue). It grows out of flat water.\n"
                       "Orange: how hard the dish is shaken (raised, then lowered, to test the law).",
                       fontsize=9.5)
        ax_a.plot(t, size, lw=0.6, color="#2b6cb0")
        ax_a.set_xlim(0, end)
        ax_a.set_ylim(0, max(float(size.max()), 1e-9) * 1.15)
        ax_a.set_yticks([])
        ax_a.set_xlabel("seconds of water", fontsize=8)
        tw = ax_a.twinx()
        tw.plot(t, level, color="#c05621", lw=1.5)
        tw.set_yticks([])
        tw.set_ylim(0, 2.2)

    def draw_water(x, y, z, title):
        ax_s.clear()
        ax_s.set_title(title, fontsize=9.5)
        vmax = max(float(np.abs(z).max()), 1e-12)
        ax_s.scatter(x, y, c=z, cmap="RdBu_r", vmin=-vmax, vmax=vmax, s=18)
        R = float(np.hypot(x, y).max()) + 0.5
        ax_s.add_patch(plt.Circle((0, 0), R, fill=False, color="0.4"))
        ax_s.set_xlim(-R * 1.05, R * 1.05); ax_s.set_ylim(-R * 1.05, R * 1.05)
        ax_s.set_xticks([]); ax_s.set_yticks([]); ax_s.set_aspect("equal")

    def draw_prediction(t, terms, pred_data, D):
        a, v, acc = pred_data["a"], pred_data["v"], pred_data["acc"]
        lib = library(a, v, D, np.zeros_like(a))
        pred = sum(c * lib[n] for n, c in terms if n in lib)
        i0 = int(np.searchsorted(t, 50.0))
        sl = slice(i0, i0 + 32 * 6)
        ax_z.clear()
        ax_z.plot(t[sl], acc[sl], ".", ms=4, color="#2b6cb0", label="the real water")
        ax_z.plot(t[sl], pred[sl], "-", lw=1.4, color="#c53030", label="what the law predicts")
        ax_z.legend(fontsize=8, loc="upper right")
        ax_z.set_xticks([]); ax_z.set_yticks([])
        ax_z.set_title("2. Does the law it found predict the real water? "
                       "(a close-up of a few swings: dots on the line = yes)", fontsize=9.5)

    def compact(h):
        out = []
        for i, (name, c) in enumerate(h["terms"]):
            mag = f"{abs(c):.0f}" if abs(c) >= 100 else f"{abs(c):.3g}"
            sign = "−" if c < 0 else ("" if i == 0 else "+")
            out.append(f"{sign}{mag}{name.replace('·', '')}" if name != "1" else f"{sign}{mag}")
        return "a'' = " + " ".join(out)

    def show_equations(meas, h, searching):
        e1, l1 = shape_equation(meas) if meas is not None else ("", "")
        e2, l2 = motion_equation(h) if h is not None else ("", "")
        for t, txt in zip(eq_txt, (e1, l1, e2, l2)):
            t.set_text(txt)
        eq_txt[2].set_color("0.45" if searching else "black")

    def show_list(hall_, picked):
        fame_title.set_text("Best law with 1, 2, 3... ingredients, simplest first:")
        for i, t in enumerate(fame_lines):
            if i < len(hall_):
                hh = hall_[i]
                word = ("rough" if hh["size"] == 1 else "much better" if hh["score"] > 1.5
                        else "a bit better" if hh["score"] > 0.5 else "no real gain")
                t.set_text(f"{hh['size']}: {compact(hh)}  ({word})" + ("  <- picked" if hh is picked else ""))
                t.set_color("#127a2a" if hh is picked else "0.2")
            else:
                t.set_text("")

    def frame(_):
        status.set_text(st["status"])
        if st["drawn"] == st["ver"]:
            return [status]
        st["drawn"] = st["ver"]
        res = st["result"]
        if st["live"] is not None and res is None:
            lv = st["live"]
            draw_size(lv["t"], lv["size"], lv["level"], lv["end"])
            if st["meas"] is None:
                draw_water(lv["x"], lv["y"], lv["water"], "3. The water right now (red = up, blue = down)")
        if st["meas"] is not None and st["live"] is not None:
            lv, me = st["live"], st["meas"]
            draw_water(lv["x"], lv["y"], me["u"],
                       f"3. The pattern's shape: {shape_words(me['m']).split(':')[0]}\n"
                       "(red = water up, blue = water down)")
        if st["meas"] is not None and res is None and st["hall"] is None:
            show_equations(st["meas"], None, True)
        if st["hall"] is not None and res is None:
            hall_ = [dict(h) for h in st["hall"]]
            best = choose(hall_)
            show_equations(st["meas"], best, True)
            show_list(hall_, best)
            verdict_txt.set_text("Searching... the law so far is in grey above; "
                                 "the verdict comes when every combination has been tried.")
            verdict_txt.set_color("0.4")
            if st["pred"] is not None and st["live"] is not None:
                draw_prediction(st["live"]["t"], best["terms"], st["pred"], st["pred"]["D"])
        if res is not None:
            rec, meas, hall_, h, checks, extra = res
            works, verdict, lines, ladder = plain_report(h, meas, rec, hall_)
            draw_size(rec["t"], rec["size"], rec["level"], rec["t"][-1])
            draw_water(rec["r"] * np.cos(rec["th"]), rec["r"] * np.sin(rec["th"]), meas["u"],
                       f"3. The pattern's shape: {shape_words(meas['m']).split(':')[0]}\n"
                       "(red = water up, blue = water down)")
            draw_prediction(rec["t"], h["terms"], extra, rec["D"])
            show_equations(meas, h, False)
            show_list(hall_, h)
            verdict_txt.set_text(verdict.replace("\n", " "))
            verdict_txt.set_color("#127a2a" if works else "#b3261e")
            for i, tt in enumerate(check_txt):
                if i < len(lines):
                    ok, text = lines[i]
                    tt.set_text(("✓  " if ok else "✗  ") + text)
                    tt.set_color("#127a2a" if ok else "#b3261e")
                else:
                    tt.set_text("")
            fame_txt.set_text("η: the water's height anywhere in the dish.  a: how strongly the pattern is "
                              "pushed up or down right now.  a'': how hard it is being pushed.  "
                              "D: the shaking.")
        return [status]

    blank()
    start(hz)
    if not show:
        return fig, frame, st, start
    fig._anim = FuncAnimation(fig, frame, interval=300, blit=False, cache_frame_data=False)
    print("Window open: it runs the physics, then searches for the law. Close it to stop.", flush=True)
    plt.show()


# ── 5. several patterns at once: the shaking raised 0 → 100% and back ──
# The same law holds at every amount of shaking (the amount is inside D).
# What changes is which pattern is in charge, so each pattern gets its own
# strength and its own law, and the law may use the other patterns'
# strengths (how they push on each other).
SWEEP_LEVELS = tuple(i / 10 for i in range(11)) + tuple(i / 10 for i in range(9, -1, -1))
LETTERS = "abcefg"                       # no d: D is the shaking
COLOURS = ("#2b6cb0", "#c53030", "#2f855a", "#805ad5", "#b7791f", "#d53f8c")
SUP = {1: "", 2: "²", 3: "³"}


def sweep_record(hz, seed=0, top=3.0, step_s=8.0, progress=None):
    """The shaking 0 → 100% → 0 in 10% steps of `step_s` seconds; 100% is
    `top` times the shaking where the first pattern can start."""
    schedule = tuple((j * step_s, top * p) for j, p in enumerate(SWEEP_LEVELS))
    end = len(SWEEP_LEVELS) * step_s
    rec = record(hz, seed=seed, schedule=schedule, end=end, progress=progress)
    d = sim.Dish(hz, seed=seed)
    rec.update(levels=np.array(SWEEP_LEVELS), step_s=step_s, top=top, schedule=schedule,
               settings=dict(damping=d.damping, saturation=d.saturation, coupling=d.coupling,
                             meniscus=d.meniscus))
    return rec


def fit_shape(r, th, u):
    """Which dish shape J_m(k r) cos(m theta - alpha) a measured shape is."""
    uu = float(u @ u)
    ks = np.linspace(0.05, 2.5, 250)
    best = (np.inf, 0, 0.0)
    for m in range(0, 25):
        J = special.jv(m, np.outer(ks, r))
        if m == 0:
            Ju = J @ u
            err = uu - Ju ** 2 / np.maximum(np.einsum("ij,ij->i", J, J), 1e-300)
        else:
            c, s = np.cos(m * th), np.sin(m * th)
            A1, A2 = J * c, J * s
            g11, g12, g22 = (np.einsum("ij,ij->i", A1, A1), np.einsum("ij,ij->i", A1, A2),
                             np.einsum("ij,ij->i", A2, A2))
            b1, b2 = A1 @ u, A2 @ u
            det = np.maximum(g11 * g22 - g12 ** 2, 1e-300)
            err = uu - (g22 * b1 ** 2 - 2 * g12 * b1 * b2 + g11 * b2 ** 2) / det
        i = int(np.argmin(err))
        if err[i] < best[0]:
            best = (float(err[i]), m, float(ks[i]))
    _, m, k0 = best

    def err_k(k):
        jm = special.jv(m, k * r)
        A = np.c_[jm * np.cos(m * th), jm * np.sin(m * th)] if m else jm[:, None]
        c, *_ = np.linalg.lstsq(A, u, rcond=None)
        return float(np.sum((A @ c - u) ** 2))
    k = optimize.minimize_scalar(err_k, bounds=(k0 - 0.02, k0 + 0.02), method="bounded").x
    return m, float(k), 1 - err_k(k) / float(np.sum((u - u.mean()) ** 2))


def split(rec, most=5):
    """The water split into its patterns: the strongest shared shapes in the
    recording (principal components; no physics used), each with its
    strength at every moment (mm: its height averaged over the dish)."""
    Q, B, dt = rec["amounts"], rec["basis"], rec["dt"]
    P = B.shape[1]
    C = B.T @ (Q.T @ Q) @ B
    vals, vecs = np.linalg.eigh(C)
    vals, vecs = vals[::-1], vecs[:, ::-1]
    pats = []
    for j in range(min(most, len(vals))):
        if vals[j] < 1e-6 * vals[0]:
            break
        u = vecs[:, j] * np.sign(vecs[np.argmax(np.abs(vecs[:, j])), j])
        a = Q @ (B @ u) / math.sqrt(P)
        v, acc = derivatives(a, dt)
        m, k, fit = fit_shape(rec["r"], rec["th"], u)
        spec = np.abs(np.fft.rfft(a))
        seen = float(np.fft.rfftfreq(len(a), dt)[int(np.argmax(spec[1:])) + 1])
        hz = rec["truth"]["hz"]
        kind = ("faraday" if abs(seen / (hz / 2) - 1) < 0.1 else
                "rings" if abs(seen / hz - 1) < 0.1 else "other")
        pats.append(dict(letter=LETTERS[len(pats)], colour=COLOURS[len(pats)], a=a, v=v, acc=acc,
                         u=u * math.sqrt(P), m=m, k=k, shape_fit=fit, share=float(vals[j] / vals.sum()),
                         seen_hz=seen, kind=kind, env=np.abs(signal.hilbert(a))))
    return pats


def law_miss(rec, pats, i):
    """How much of pattern i's a'' the whole ingredient list cannot explain
    (least squares with every piece at once)."""
    p = pats[i]
    a = p["a"]
    use = (p["env"] > 0.02 * p["env"].max()) & away_from_steps(rec)
    use[:20] = use[-20:] = False
    rms_own = math.sqrt(float(np.mean(a[use] ** 2)))
    others = [q["letter"] for q in pats
              if q is not p and math.sqrt(float(np.mean(q["a"][use] ** 2))) > 0.01 * rms_own]
    var = sweep_vars(rec, pats)
    M = np.stack([piece_value(e, var)[use] for _, e in piece_list(p["letter"], others)], axis=1)
    M = M / np.maximum(np.linalg.norm(M, axis=0), 1e-300)
    y = p["acc"][use]
    c, *_ = np.linalg.lstsq(M, y, rcond=None)
    return float(np.sum((M @ c - y) ** 2) / np.sum((y - y.mean()) ** 2))


def align_pairs(rec, pats, progress=None):
    """Two patterns with the same shape are the same pattern turned two ways.
    Principal components split them at an arbitrary angle, which blends
    them; turn each pair to the angle where their laws fit best (the angle
    the water itself picks). Changes pats in place; returns the turns."""
    turns = []
    for i in range(len(pats)):
        for j in range(i + 1, len(pats)):
            p, q = pats[i], pats[j]
            if not (p["m"] == q["m"] and p["m"] > 0 and abs(p["k"] - q["k"]) < 0.01):
                continue
            base = {key: (p[key].copy(), q[key].copy()) for key in ("a", "v", "acc", "u")}
            # The same moments for every angle: wherever the pair (either way
            # round) is moving; its total size does not change when turned.
            pair = np.abs(signal.hilbert(np.hypot(p["a"], q["a"]) ** 2))
            rows = (pair > 0.02 ** 2 * pair.max()) & away_from_steps(rec)
            rows[:20] = rows[-20:] = False
            others = [x["letter"] for x in pats if x is not p and x is not q]

            def turned(phi):
                c, s = math.cos(phi), math.sin(phi)
                for key, (x, y) in base.items():
                    p[key], q[key] = c * x + s * y, -s * x + c * y
                p["env"], q["env"] = np.abs(signal.hilbert(p["a"])), np.abs(signal.hilbert(q["a"]))

            def miss(phi):
                # Total miss of both laws (not each as a fraction of its own
                # size, which would let the small one borrow from the big one).
                turned(phi)
                var = sweep_vars(rec, pats)
                out = 0.0
                for x, y in ((p, q), (q, p)):
                    plist = piece_list(x["letter"], others + [y["letter"]])
                    M = np.stack([piece_value(e, var)[rows] for _, e in plist], axis=1)
                    M = M / np.maximum(np.linalg.norm(M, axis=0), 1e-300)
                    c, *_ = np.linalg.lstsq(M, x["acc"][rows], rcond=None)
                    out += float(np.sum((M @ c - x["acc"][rows]) ** 2))
                return out
            if progress:
                progress(f"Patterns {p['letter']} and {q['letter']} are the same shape turned two ways: "
                         "turning the pair to where their laws fit best...")
            grid = np.linspace(-0.4, 0.4, 9)
            vals = [miss(g) for g in grid]
            g0 = float(grid[int(np.argmin(vals))])
            res = optimize.minimize_scalar(miss, bounds=(g0 - 0.1, g0 + 0.1), method="bounded",
                                           options=dict(xatol=1e-4))
            turned(res.x)
            for x in (p, q):
                x["m"], x["k"], x["shape_fit"] = fit_shape(rec["r"], rec["th"], x["u"])
            turns.append((p["letter"], q["letter"], math.degrees(res.x) / p["m"], vals[4], res.fun))
    return turns


def piece_name(e, own):
    if not e:
        return "1"
    rank = {"D": 0, "S": 1, own: 3, own + "'": 4}
    order = sorted(e, key=lambda n: (rank.get(n, 2), n))
    return "·".join(f"{n}{SUP[e[n]]}" for n in order)


def piece_list(own, others):
    """The candidate pieces for one pattern's law: its own strength and
    speed, the shaking, and the other patterns' strengths."""
    o, v = own, own + "'"
    exps = [{o: 1}, {v: 1}, {o: 2}, {o: 1, v: 1}, {v: 2}, {o: 3}, {o: 2, v: 1}, {o: 1, v: 2},
            {v: 3}, {}, {"D": 1}, {"D": 1, o: 1}, {"D": 1, v: 1}, {"D": 1, o: 2}, {"D": 1, o: 3},
            {"S": 1, o: 1}]
    for q in others:
        exps += [{q: 2, o: 1}, {q: 1, o: 1}, {q: 1}, {"D": 1, q: 1}]
    return [(piece_name(e, own), e) for e in exps]


def piece_value(e, var):
    out = np.ones_like(var["D"])
    for n, p in e.items():
        out = out * var[n] ** p
    return out


def sweep_vars(rec, pats):
    W = 2 * math.pi * rec["truth"]["hz"]
    var = {"D": rec["D"], "S": np.abs(rec["D"]).max() * np.sin(W * rec["t"])}
    for p in pats:
        var[p["letter"]] = p["a"]
        var[p["letter"] + "'"] = p["v"]
    return var


def search_pattern(rec, pats, i, max_terms=7, progress=None):
    """Every combination of up to `max_terms` pieces for pattern i's a'',
    the best of each size (least squares, solved through the pieces' overlap
    table so millions of combinations take seconds)."""
    p = pats[i]
    own, a = p["letter"], p["a"]
    use = (p["env"] > 0.02 * p["env"].max()) & away_from_steps(rec)
    use[:20] = use[-20:] = False
    rms_own = math.sqrt(float(np.mean(a[use] ** 2)))
    others = [q["letter"] for q in pats
              if q is not p and math.sqrt(float(np.mean(q["a"][use] ** 2))) > 0.01 * rms_own]
    plist = piece_list(own, others)
    var = sweep_vars(rec, pats)
    M = np.stack([piece_value(e, var)[use] for _, e in plist], axis=1)
    y = p["acc"][use]
    scale = np.linalg.norm(M, axis=0)
    scale[scale == 0] = 1.0
    Mn = M / scale
    G, b = Mn.T @ Mn, Mn.T @ y
    yy = float(y @ y)
    var_y = float(np.sum((y - y.mean()) ** 2))
    n = len(plist)
    hall_, tried = [], 0
    for size in range(1, min(max_terms, n) + 1):
        cands = []
        combos = itertools.combinations(range(n), size)
        while True:
            chunk = np.array(list(itertools.islice(combos, 100000)), dtype=int)
            if not len(chunk):
                break
            Gs = G[chunk[:, :, None], chunk[:, None, :]]
            bs = b[chunk]
            ok = np.linalg.det(Gs) > 1e-10
            c = np.zeros_like(bs)
            if ok.any():
                c[ok] = np.linalg.solve(Gs[ok], bs[ok][..., None])[..., 0]
            sse = np.where(ok, yy - np.einsum("ij,ij->i", c, bs), np.inf)
            tried += int(ok.sum())
            for k in np.argsort(sse)[:5]:
                cands.append((float(sse[k]), tuple(chunk[k])))
        # The best few, solved again directly (no rounding from the table).
        best = None
        for _, combo in sorted(cands)[:8]:
            A = Mn[:, combo]
            c, *_ = np.linalg.lstsq(A, y, rcond=None)
            sse = float(np.sum((A @ c - y) ** 2))
            if best is None or sse < best[0]:
                best = (sse, combo, c / scale[list(combo)])
        sse, combo, coef = best
        hall_.append(dict(size=size, explained=1 - sse / var_y,
                          terms=[(plist[j][0], float(cc)) for j, cc in zip(combo, coef)],
                          exps=[plist[j][1] for j in combo]))
        if progress:
            progress(f"Searching for pattern {own}'s law: {tried:,} combinations of {n} ingredients "
                     f"tried, up to {size}...", pattern=i, hall=[dict(h) for h in hall_])
    return hall_, dict(use=use, pieces=n, tried=tried, others=others)


def fill_by_symmetry(pats, laws, turns):
    """A turned copy is the same pattern (the dish is round), so it pushes,
    and is pushed, the same. Where the water never showed two patterns
    together, the law has no number for that push; fill it in from the
    turned twin's. Marks each filled piece. Returns new laws."""
    import copy
    twin = {}
    for x, y, *_ in turns:
        twin[x], twin[y] = y, x
    out = [copy.deepcopy(h) for h in laws]
    for h in out:
        h["filled"] = {}

    def pushes(h, own):
        for (n, c), e in zip(h["terms"], h["exps"]):
            q = [k for k in e if k not in (own, own + "'")]
            if len(q) == 1 and e[q[0]] == 2 and e.get(own) == 1 and len(e) == 2:
                yield q[0], c
    letters = [p["letter"] for p in pats]
    for i, p in enumerate(pats):
        x = p["letter"]
        have = {n for n, _ in out[i]["terms"]}
        # Pushed by a twin the same as by the pattern it copies.
        for q, c in list(pushes(laws[i], x)):
            t = twin.get(q)
            name = f"{t}²·{x}" if t else None
            if t and t != x and name not in have:
                out[i]["terms"].append((name, c)); out[i]["exps"].append({t: 2, x: 1})
                out[i]["filled"][name] = q; have.add(name)
        # Pushed the same as my twin is.
        if x in twin and twin[x] in letters:
            y = twin[x]
            j = letters.index(y)
            for q, c in pushes(laws[j], y):
                name = f"{q}²·{x}"
                if q != x and name not in have:
                    out[i]["terms"].append((name, c)); out[i]["exps"].append({q: 2, x: 1})
                    out[i]["filled"][name] = y; have.add(name)
    return out


def term_label(name, e, own, kind):
    o, v = own, own + "'"
    if e == {o: 1}:
        return "spring"
    if e == {v: 1}:
        return "friction"
    if e == {"D": 1, o: 1}:
        return "pumping"
    if e == {o: 3}:
        return "limit"
    if e == {"D": 1}:
        return "shaking pushes it" if kind == "rings" else "wall rings"
    if len(e) == 2 and e.get(o) == 1 and sum(e.values()) == 3:
        q = [n for n in e if n != o][0]
        if e[q] == 2:
            return f"pushed by {q}"
    return "junk"


def sweep_equation(h, own, kind):
    parts = []
    for i, ((name, c), e) in enumerate(zip(h["terms"], h["exps"])):
        mag = f"{abs(c):.0f}" if abs(c) >= 100 else f"{abs(c):.4g}"
        sign = "−" if c < 0 else "+"
        term = (f"{'−' if c < 0 else ''}{mag}·{name}" if i == 0 else f"{sign} {mag}·{name}") \
            if name != "1" else f"{sign} {mag}"
        label = term_label(name, e, own, kind)
        if name in h.get("filled", {}):
            label += "*"
        parts.append((term, label))
    return labelled(f"{own}'' = ", parts)


def judge_pattern(h, p, rec, pats):
    """[(ok, short words)] for one pattern's law against the physics. The
    spring and pumping come from the water-wave law at the measured k; the
    friction, limit and pushes from the simulation's settings."""
    own, kind, k, m = p["letter"], p["kind"], p["k"], p["m"]
    depth, radius, setg = rec["depth"], rec["radius"], rec["settings"]
    coef = {name: c for name, c in h["terms"]}
    by_label = {}
    for (name, c), e in zip(h["terms"], h["exps"]):
        by_label.setdefault(term_label(name, e, own, kind), []).append((name, c, e))
    w0 = float(sim.omega_of_k(k, depth))
    two_gamma = 2 * 2 * sim.NU * k ** 2 * setg["damping"]
    allowed = special.jnp_zeros(m, 40) / radius if m else special.jnp_zeros(0, 40) / radius
    k_near = float(allowed[np.argmin(np.abs(allowed - k))])
    rows = [(abs(k / k_near - 1) < 0.01 and p["shape_fit"] > 0.95, "shape the dish allows")]

    def check(label, law, tol, flip=1.0):
        if label not in by_label:
            rows.append((False, f"{label}: NOT FOUND"))
            return
        found = flip * by_label[label][0][1]
        err = abs(found / law - 1)
        rows.append((err < tol, f"{label} {'matches' if err < tol else 'OFF'} ({err:.1%} off)"))
    check("spring", w0 ** 2, 0.02, -1)
    check("friction", two_gamma, 0.10, -1)
    if kind == "faraday":
        check("pumping", k * math.tanh(k * depth), 0.03)
        check("limit", setg["saturation"] * w0 ** 2 * k ** 2, 0.10, -1)
        for name, c, e in by_label.get("wall rings", []):
            pass
        for q in pats:
            lab = f"pushed by {q['letter']}"
            if lab not in by_label:
                continue
            if q["kind"] != "faraday":
                rows.append((False, f"{lab}: rings don't push"))
                continue
            law = setg["coupling"] * setg["saturation"] * w0 ** 2 * q["k"] ** 2
            name = by_label[lab][0][0]
            err = abs(-by_label[lab][0][1] / law - 1)
            how = f", copied from {h['filled'][name]}*" if name in h.get("filled", {}) else ""
            rows.append((err < 0.15, f"{lab} {'matches' if err < 0.15 else 'OFF'} ({err:.0%}{how})"))
    elif kind == "rings":
        rows.append(("pumping" not in by_label, "no pumping: moves with the shaking"))
        jr = special.jv(0, k * rec["r"])
        wall = special.jv(0, k * radius) / math.sqrt(float(np.mean(jr ** 2)))
        law = abs(setg["meniscus"] * wall)
        if "shaking pushes it" in by_label:
            err = abs(abs(by_label["shaking pushes it"][0][1]) / law - 1)
            rows.append((err < 0.10, f"shaking push {'matches' if err < 0.10 else 'OFF'} ({err:.1%} off)"))
        else:
            rows.append((False, "shaking push: NOT FOUND"))
    else:
        rows.append((False, f"moves at {p['seen_hz']:.1f} Hz: not half the shaking, not the shaking"))
    junk = [lab for lab in by_label if lab == "junk"]
    rows.append((not junk, "nothing that doesn't belong" if not junk
                 else f"{len(by_label['junk'])} piece(s) that don't belong"))
    return rows


def replay(rec, pats, laws, steps_per_period=16, seed=1, progress=None):
    """The laws found, run on their own: every pattern from the water's
    starting state, the same shaking, and kicked as jittery as the water was
    at 0% shaking (measured). Returns the strengths on the record's times."""
    hz = rec["truth"]["hz"]
    W = 2 * math.pi * hz
    dt = 1.0 / (hz * steps_per_period)
    end = float(rec["t"][-1])
    onset = rec["truth"]["onset"]
    sched = rec["schedule"]
    Dmax = float(np.abs(rec["D"]).max())
    K = len(pats)
    names = [p["letter"] for p in pats] + [p["letter"] + "'" for p in pats] + ["D", "S"]
    col = {n: i for i, n in enumerate(names)}
    E, owner, coef = [], [], []
    for i, h in enumerate(laws):
        for (_, c), e in zip(h["terms"], h["exps"]):
            row = np.zeros(len(names))
            for n, pw in e.items():
                row[col[n]] = pw
            E.append(row)
            owner.append(i)
            coef.append(c)
    E, owner, coef = np.array(E), np.array(owner), np.array(coef)
    # The water's jitter at 0% shaking, measured in the first step.
    quiet = (rec["t"] > 1.0) & (rec["t"] < rec["step_s"])
    floor = np.array([math.sqrt(float(np.mean(p["a"][quiet] ** 2))) for p in pats])
    fr = []
    for h, p in zip(laws, pats):
        c = [cc for (n, cc) in h["terms"] if n == p["letter"] + "'"]
        fr.append(max(-c[0] / 2, 0.05) if c else 0.5)
    kick = floor * np.sqrt(4 * np.array(fr) * dt)
    rng = np.random.default_rng(seed)

    def accel(t, x, v):
        level = [m for (t0, m) in sched if t >= t0 - 1e-12][-1]
        D = level * onset * G * math.cos(W * t)
        vals = np.concatenate([x, v, [D, Dmax * math.sin(W * t)]])
        mono = np.prod(np.power(vals[None, :], E), axis=1)
        return np.bincount(owner, weights=coef * mono, minlength=K)

    x = np.array([p["a"][0] for p in pats])
    v = np.array([p["v"][0] for p in pats])
    n = int(end / dt)
    tt = np.zeros(n)
    xs = np.zeros((n, K))
    big = 50 * max(float(np.abs(p["a"]).max()) for p in pats)
    blew = False
    t = 0.0
    for i in range(n):
        k1v = accel(t, x, v); k1x = v
        k2v = accel(t + dt / 2, x + dt / 2 * k1x, v + dt / 2 * k1v); k2x = v + dt / 2 * k1v
        k3v = accel(t + dt / 2, x + dt / 2 * k2x, v + dt / 2 * k2v); k3x = v + dt / 2 * k2v
        k4v = accel(t + dt, x + dt * k3x, v + dt * k3v); k4x = v + dt * k3v
        x = x + dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
        v = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        x = x + kick * rng.standard_normal(K)
        t += dt
        tt[i], xs[i] = t, x
        if not np.all(np.isfinite(x)) or np.abs(x).max() > big:
            blew = True
            xs[i:] = np.nan
            tt[i:] = t + dt * np.arange(n - i)
            break
        if progress and (i % 4000 == 0):
            progress(f"Running the laws it found on their own, from flat water, with the same shaking: "
                     f"{t:.0f} of {end:.0f} seconds...", replay=(tt[:i + 1].copy(), xs[:i + 1].copy()))
    return tt, xs, blew


def in_charge(t, strengths, pats, step_s, levels):
    """For each shaking step, which pattern family is in charge (by its
    size over the second half of the step), or None when the water is flat.
    A family is one shape; its turned copy counts as the same."""
    fams = []
    for p in pats:
        f = next((j for j, q in enumerate(pats[:len(fams)])
                  if q["m"] == p["m"] and abs(q["k"] - p["k"]) < 0.01), len(fams))
        fams.append(f)
    sizes = np.zeros((len(levels), len(pats)))
    for s in range(len(levels)):
        sel = (t >= s * step_s + step_s / 2) & (t < (s + 1) * step_s)
        for i, p in enumerate(pats):
            if p["kind"] == "faraday" and sel.any():
                vals = strengths[i][sel]
                vals = vals[np.isfinite(vals)]
                sizes[s, i] = math.sqrt(float(np.mean(vals ** 2))) if len(vals) else 0.0
    top = np.nanmax(sizes) if np.isfinite(sizes).any() else 0.0
    out = []
    for s in range(len(levels)):
        by_f = {}
        for i in range(len(pats)):
            by_f[fams[i]] = by_f.get(fams[i], 0.0) + sizes[s, i] ** 2
        f, sz = max(by_f.items(), key=lambda kv: kv[1]) if by_f else (None, 0.0)
        out.append(f if math.sqrt(sz) > 0.05 * top and top > 0 else None)
    return out, fams


def history_words(seq, pats, levels):
    """The water's story through the sweep, in words."""
    def name(f):
        return "flat" if f is None else f"the {2 * pats[f]['m']}-lobe pattern" if pats[f]["m"] else "rings"
    up = [(levels[s], seq[s]) for s in range(len(levels)) if s <= len(levels) // 2]
    down = [(levels[s], seq[s]) for s in range(len(levels)) if s > len(levels) // 2]
    out = []
    for part, word in ((up, "Going up"), (down, "Coming down")):
        bits, last = [], "start"
        for lv, f in part:
            if f != last:
                bits.append(f"{name(f)} from {lv:.0%}")
                last = f
        out.append(f"{word}: " + ", ".join(bits))
    return ".  ".join(out) + "."


def run_sweep(hz, seed=0, progress=None):
    rec = sweep_record(hz, seed=seed, progress=progress)
    if progress:
        progress("Splitting the water into its patterns (the strongest shared shapes; no physics used)...")
    pats = split(rec)
    if progress:
        progress(f"Found {len(pats)} patterns.", pats=pats)
    turns = align_pairs(rec, pats, progress)
    for p in pats:
        p["turn"] = next((abs(tn[2]) for tn in turns if p["letter"] in tn[:2]), None)
    if progress:
        progress(f"Found {len(pats)} patterns. Now searching for each one's law...", pats=pats)
    laws, halls, infos = [], [], []
    for i in range(len(pats)):
        hall_, info = search_pattern(rec, pats, i, progress=progress)
        h = choose(hall_)
        laws.append(h)
        halls.append(hall_)
        infos.append(info)
        if progress:
            progress(f"Pattern {pats[i]['letter']}: law picked.", pattern=i, hall=hall_, law=(i, h))
    laws = fill_by_symmetry(pats, laws, turns)
    if progress:
        for i, h in enumerate(laws):
            progress("Filling in pushes the water never showed, from each pattern's turned twin...",
                     pattern=i, law=(i, h))
    checks = [judge_pattern(h, p, rec, pats) for h, p in zip(laws, pats)]
    if progress:
        progress("Running the laws it found on their own...", checks=checks)
    tt, xs, blew = replay(rec, pats, laws, progress=progress)
    seq_water, fams = in_charge(rec["t"], [p["a"] for p in pats], pats, rec["step_s"], rec["levels"])
    seq_laws, _ = in_charge(tt, [xs[:, i] for i in range(len(pats))], pats, rec["step_s"], rec["levels"])
    return dict(rec=rec, pats=pats, laws=laws, halls=halls, infos=infos, checks=checks, turns=turns,
                replay=(tt, xs, blew), seq_water=seq_water, seq_laws=seq_laws, fams=fams)


def sweep_verdict(res):
    pats, checks = res["pats"], res["checks"]
    bad = [p["letter"] for p, rows in zip(pats, checks) if not all(ok for ok, _ in rows)]
    agree = sum(a == b for a, b in zip(res["seq_water"], res["seq_laws"]))
    n = len(res["seq_water"])
    lines = []
    lines.append((not bad, f"LAWS: every number in all {len(pats)} laws matches the physics." if not bad
                  else f"LAWS: pattern(s) {', '.join(bad)} have something wrong (red below)."))
    hist_ok = agree == n and not res["replay"][2]
    lines.append((hist_ok, (f"HISTORY: the laws on their own redo the water's history at all {n} steps." if hist_ok
                            else "HISTORY: the laws on their own blew up." if res["replay"][2]
                            else f"HISTORY: the laws on their own agree with the water at {agree} of {n} steps.")))
    works = all(ok for ok, _ in lines)
    head = ("IT WORKS: one law per pattern, the right numbers, and together they redo the switch and the hold."
            if works else "NOT WORKING YET: see the red.")
    return works, head, lines


def sweep_window(hz=30.0, seed=0, show=True):
    """The 0 → 100% → 0 sweep, on screen while it happens. With show=False
    returns (fig, frame, state, start) for testing."""
    import threading
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.widgets import Button

    fig = plt.figure("Several patterns, one law each: shaking 0 → 100% → 0", figsize=(15, 9.6))
    ax_h = fig.add_axes([0.04, 0.715, 0.6, 0.235])
    ax_k = fig.add_axes([0.04, 0.575, 0.6, 0.075])
    ax_w = fig.add_axes([0.70, 0.66, 0.27, 0.30])
    ax_p = [fig.add_axes([0.675 + 0.062 * i, 0.545, 0.055, 0.085]) for i in range(5)]
    status = fig.text(0.04, 0.525, "", fontsize=10, va="top")
    head_txt = fig.text(0.04, 0.497, "", fontsize=11.5, weight="bold", va="top")
    sum_txt = [fig.text(0.04 + 0.33 * i, 0.47, "", fontsize=9, va="top") for i in range(2)]
    story_txt = fig.text(0.04, 0.448, "", fontsize=8.5, va="top", color="0.25")
    blocks = []
    for b in range(5):
        y = 0.405 - 0.072 * b
        blocks.append(dict(
            head=fig.text(0.04, y, "", fontsize=9, va="top", weight="bold"),
            eq=fig.text(0.04, y - 0.019, "", fontsize=10, family="monospace", va="top"),
            lab=fig.text(0.04, y - 0.038, "", fontsize=10, family="monospace", va="top", color="#7a7a7a"),
            chk=[fig.text(0.675 + 0.15 * (c % 2), y - 0.0136 * (c // 2), "", fontsize=7.5, va="top")
                 for c in range(10)]))
    foot = fig.text(0.04, 0.006, "", fontsize=8, va="bottom", color="0.35")
    st = {"run": 0, "status": "", "live": None, "pats": None, "halls": {}, "laws": {}, "checks": None,
          "replay": None, "result": None, "ver": 0, "drawn": -1}

    def clear_axes():
        for ax in [ax_h, ax_k, ax_w] + ax_p:
            ax.clear()
            ax.set_xticks([]); ax.set_yticks([])
            ax.axis("on")
        for ax in ax_p:
            ax.axis("off")
        ax_w.set_aspect("equal")

    def blank():
        clear_axes()
        ax_h.set_title("1. How hard the dish is shaken (orange) and how big each pattern is", fontsize=10)
        ax_k.set_title("2. Which pattern is in charge at each step", fontsize=10)
        ax_w.set_title("The water", fontsize=10)
        for t in [head_txt, story_txt, foot] + sum_txt:
            t.set_text("")
        for bl in blocks:
            for t in [bl["head"], bl["eq"], bl["lab"]] + bl["chk"]:
                t.set_text("")

    def worker(run_id, hz):
        def progress(msg, **data):
            if run_id != st["run"]:
                return
            st["status"] = msg
            for key in ("live", "pats", "checks", "replay"):
                if key in data:
                    st[key] = data[key]
            if "hall" in data:
                st["halls"][data["pattern"]] = data["hall"]
            if "law" in data:
                st["laws"][data["law"][0]] = data["law"][1]
            st["ver"] += 1
        try:
            res = run_sweep(hz, seed, progress)
        except Exception as e:
            import traceback
            traceback.print_exc()
            st["status"] = f"failed: {e!r}"
            st["ver"] += 1
            return
        if run_id == st["run"]:
            st["result"] = res
            tried = sum(i["tried"] for i in res["infos"])
            st["status"] = (f"{hz:g} Hz: done. {tried:,} combinations tried across {len(res['pats'])} patterns "
                            "(it was told nothing about which pieces matter).")
            st["ver"] += 1

    def start(hz):
        st["run"] += 1
        for key in ("live", "pats", "checks", "replay", "result"):
            st[key] = None
        st["halls"], st["laws"] = {}, {}
        st["status"] = f"Starting {hz:g} Hz..."
        st["ver"] += 1
        blank()
        threading.Thread(target=worker, args=(st["run"], hz), daemon=True).start()

    buttons = []
    for i, h in enumerate((30.0, 45.0, 60.0, 75.0)):
        b = Button(fig.add_axes([0.70 + 0.07 * i, 0.497, 0.062, 0.034]), f"{h:g} Hz")
        b.on_clicked(lambda _e, hh=h: start(hh))
        buttons.append(b)
    fig._buttons = buttons

    def pct_axis(ax, t, level, top, end, step_s):
        tw = ax.twinx()
        tw.plot(t, level / top * 100, color="#dd6b20", lw=1.6)
        tw.set_ylim(0, 115)
        tw.set_yticks([0, 50, 100])
        tw.set_yticklabels(["0%", "50%", "100%"], fontsize=7, color="#dd6b20")
        ax.set_xlim(0, end)

    def draw_history(t, total, level, top, end, step_s, pats=None, rp=None):
        ax_h.clear()
        ax_h.set_title("1. How hard the dish is shaken (orange, right scale) and how big each pattern is "
                       "(solid = the water" + (", dashed = the laws on their own)" if rp else ")"), fontsize=9.5)
        sl = slice(None, None, 16)
        if pats is None:
            ax_h.plot(t[sl], total[sl], color="0.35", lw=0.8)
            ymax = float(total.max()) if len(total) else 1.0
        else:
            ymax = 0.0
            for p in pats:
                ax_h.plot(t[sl], p["env"][sl], color=p["colour"], lw=1.1)
                ymax = max(ymax, float(p["env"].max()))
            if rp is not None:
                tt, xs = rp[0], rp[1]
                for i, p in enumerate(pats):
                    if len(tt) > 40:
                        e = np.abs(signal.hilbert(np.nan_to_num(xs[:, i])))
                        ax_h.plot(tt[::8], e[::8], color=p["colour"], lw=1.0, ls="--")
        ax_h.set_ylim(0, max(ymax, 1e-9) * 1.15)
        ax_h.set_ylabel("mm", fontsize=8)
        ax_h.tick_params(labelsize=7)
        ax_h.set_xlabel("seconds", fontsize=8)
        pct_axis(ax_h, t, level, top, end, step_s)

    def draw_strip(res):
        ax_k.clear()
        pats, levels = res["pats"], res["rec"]["levels"]
        for row, seq in ((1, res["seq_water"]), (0, res["seq_laws"])):
            for s, f in enumerate(seq):
                colour = "#e2e2e2" if f is None else pats[f]["colour"]
                ax_k.add_patch(plt.Rectangle((s, row), 0.95, 0.9, color=colour))
                word = "" if f is None else str(2 * pats[f]["m"])
                ax_k.text(s + 0.475, row + 0.45, word, ha="center", va="center", fontsize=7.5,
                          color="white" if f is not None else "0.4")
                if row == 0 and res["seq_water"][s] != f:
                    ax_k.text(s + 0.475, -0.35, "✗", ha="center", va="center", fontsize=9, color="#b3261e")
        ax_k.set_xlim(-2.6, len(levels))
        ax_k.set_ylim(-0.6, 2.0)
        ax_k.text(-0.2, 1.45, "the water", ha="right", va="center", fontsize=8)
        ax_k.text(-0.2, 0.45, "the laws alone", ha="right", va="center", fontsize=8)
        ax_k.set_xticks([s + 0.475 for s in range(len(levels))])
        ax_k.set_xticklabels([f"{lv:.0%}" for lv in levels], fontsize=6.5)
        ax_k.set_yticks([])
        for sp in ax_k.spines.values():
            sp.set_visible(False)
        ax_k.set_title("2. Which pattern is in charge at each step (number = lobes, grey = flat). "
                       "Top: the water. Bottom: the laws it found, run on their own.", fontsize=9.5)

    def draw_disc(ax, x, y, z, title, colour="black", size=18):
        ax.clear()
        vmax = max(float(np.abs(z).max()), 1e-12)
        ax.scatter(x, y, c=z, cmap="RdBu_r", vmin=-vmax, vmax=vmax, s=size)
        R = float(np.hypot(x, y).max()) + 0.5
        ax.add_patch(plt.Circle((0, 0), R, fill=False, color="0.4"))
        ax.set_xlim(-R * 1.05, R * 1.05); ax.set_ylim(-R * 1.05, R * 1.05)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
        ax.set_title(title, fontsize=8.5, color=colour)

    def pattern_head(p):
        what = (f"{2 * p['m']} lobes" if p["m"] > 1 else "2 lobes" if p["m"] == 1 else "rings")
        shape = f"J{p['m']}({p['k']:.4f}·r)" + (f"·cos({p['m']}θ)" if p["m"] else "")
        move = (f"rocks at {p['seen_hz']:.1f} Hz (half the shaking): pumped up"
                if p["kind"] == "faraday" else
                f"moves at {p['seen_hz']:.1f} Hz (with the shaking): the wall's rings"
                if p["kind"] == "rings" else f"moves at {p['seen_hz']:.1f} Hz")
        turn = (f",  turned {p['turn']:.2f}° to where its law fits best"
                if p.get("turn") is not None and p["turn"] > 0.01 else "")
        return f"{p['letter']}:  {what},  η = {p['letter']}(t)·{shape},  {move}{turn}"

    def frame(_):
        status.set_text(st["status"])
        if st["drawn"] == st["ver"]:
            return [status]
        st["drawn"] = st["ver"]
        res = st["result"]
        lv = st["live"]
        pats = res["pats"] if res else st["pats"]
        if lv is not None and res is None:
            top = 3.0
            draw_history(lv["t"], lv["size"], lv["level"], top, lv["end"], 8.0, pats=pats,
                         rp=st["replay"])
            draw_disc(ax_w, lv["x"], lv["y"], lv["water"], "The water right now (red = up, blue = down)")
        if res is not None:
            rec = res["rec"]
            draw_history(rec["t"], rec["size"], rec["level"], rec["top"], rec["t"][-1], rec["step_s"],
                         pats=pats, rp=res["replay"])
            draw_strip(res)
        if pats is not None:
            x, y = lv["x"], lv["y"]
            for i, ax in enumerate(ax_p):
                if i < len(pats):
                    p = pats[i]
                    what = f"{2 * p['m']} lobes" if p["m"] else "rings"
                    draw_disc(ax, x, y, p["u"], f"{p['letter']}: {what}", p["colour"], size=2)
                else:
                    ax.clear(); ax.axis("off")
            for i, bl in enumerate(blocks):
                if i >= len(pats):
                    continue
                p = pats[i]
                bl["head"].set_text(pattern_head(p))
                bl["head"].set_color(p["colour"])
                law = st["laws"].get(i) if res is None else res["laws"][i]
                hall_ = st["halls"].get(i)
                h = law
                if h is None and hall_:
                    hh = [dict(q) for q in hall_]
                    h = choose(hh)
                if h is not None:
                    e, l = sweep_equation(h, p["letter"], p["kind"])
                    bl["eq"].set_text(e)
                    bl["lab"].set_text(l)
                    bl["eq"].set_color("black" if law is not None else "0.55")
                elif hall_ is None:
                    bl["eq"].set_text(f"{p['letter']}'' = ...  (waiting its turn)")
                    bl["eq"].set_color("0.6")
                checks = res["checks"][i] if res else (st["checks"][i] if st["checks"] else None)
                for c, tt in enumerate(bl["chk"]):
                    if checks and c < len(checks):
                        ok, words = checks[c]
                        tt.set_text(("✓ " if ok else "✗ ") + words)
                        tt.set_color("#127a2a" if ok else "#b3261e")
                    else:
                        tt.set_text("")
        if res is not None:
            works, head, lines = sweep_verdict(res)
            head_txt.set_text(head)
            head_txt.set_color("#127a2a" if works else "#b3261e")
            for tt, (ok, words) in zip(sum_txt, lines):
                tt.set_text(("✓  " if ok else "✗  ") + words)
                tt.set_color("#127a2a" if ok else "#b3261e")
            story_txt.set_text("The water: " + history_words(res["seq_water"], pats, res["rec"]["levels"])
                               + "\nThe laws alone: " + history_words(res["seq_laws"], pats, res["rec"]["levels"]))
            foot.set_text("a, b, c...: how strongly each pattern is pushed up or down right now (mm).  a'': how "
                          "hard it is being pushed.  D: the shaking.\n'pushed by b': pattern b being there "
                          "stiffens this pattern's spring (or crowds it out).  100% = 3× the shaking where "
                          "the first pattern can start.\n*: two patterns the water never showed together, so "
                          "there was nothing to measure; the number is copied from the turned twin "
                          "(a turned copy pushes the same: the dish is round).")
        elif pats is not None:
            head_txt.set_text("Searching... laws in grey are the best so far; black = picked.")
            head_txt.set_color("0.4")
        return [status]

    blank()
    start(hz)
    if not show:
        return fig, frame, st, start
    fig._anim = FuncAnimation(fig, frame, interval=300, blit=False, cache_frame_data=False)
    print("Window open: shaking 0 → 100% → 0, then one law per pattern. Close it to stop.", flush=True)
    plt.show()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Find the law of motion in a simulated cymatic.")
    ap.add_argument("--hz", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--text", action="store_true", help="no window: print to the terminal")
    ap.add_argument("--sweep", action="store_true",
                    help="shaking 0 -> 100%% -> 0: several patterns, one law each")
    a = ap.parse_args(argv)
    if a.sweep and not a.text:
        sweep_window(a.hz, a.seed)
        return 0
    if a.sweep:
        t0 = time.time()
        res = run_sweep(a.hz, a.seed, progress=lambda m, **_: None)
        for p, h, rows in zip(res["pats"], res["laws"], res["checks"]):
            print(f"\n{p['letter']}: m={p['m']} k={p['k']:.4f} {p['kind']} ({p['seen_hz']:.2f} Hz)")
            print("  ", sweep_equation(h, p["letter"], p["kind"])[0])
            print("  ", "  ".join(("ok " if ok else "BAD ") + w for ok, w in rows))
        works, head, lines = sweep_verdict(res)
        print("\nwater: ", history_words(res["seq_water"], res["pats"], res["rec"]["levels"]))
        print("laws:  ", history_words(res["seq_laws"], res["pats"], res["rec"]["levels"]))
        print(head, *[w for _, w in lines], f"({time.time() - t0:.0f} s)", sep="\n")
        return 0
    if not a.text:
        window(a.hz, a.seed)
        return 0
    t0 = time.time()
    rec, meas, hall_, h, checks, extra = run(a.hz, a.seed, progress=lambda m, **_: print(" ", m, flush=True))
    print(f"\nthe pattern: J{meas['m']}({meas['k']:.4f}·r)·cos({meas['m']}θ), shape fit {meas['shape_fit']:.3f}")
    print("laws found, best of each size:")
    for hh in hall_:
        print(f"  {hh['size']} pieces | unexplained {1 - hh['explained']:.5%} | score {hh['score']:.2f} | {law_text(hh)}"
              + ("  <- chosen" if hh is h else ""))
    for name, ok, text in checks:
        print(f"  {'right' if ok else 'WRONG'}  {name}: {text}")
    print(f"({time.time() - t0:.0f} s, {extra['tried']} combinations tried)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

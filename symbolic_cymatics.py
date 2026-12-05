"""Symbolic regression on a simulated cymatic: can the equation be found from
the water alone?

The data is clean on purpose: the height of the simulated water (from
cymatic_sim.py, made by the Faraday physics) at points across the dish over a
few swings. No camera, no lamp. Just the water, to see whether a search can
get the proper equation back out of it.

THE SEARCH (in the spirit of PySR, in plain Python)
An equation is a sum of terms, each term a product of building blocks:

    J_m(k r)              a Bessel ring-wave, order m, wavenumber k
    cos(m theta - a)      m arms around the dish, turned by a
    cos(w t + p)          a swing in time, angular frequency w
    cos(k (x cos al + y sin al) + p)    a straight wave, any direction

The search is told none of the numbers: not m, not k, not w, not which blocks
go together. A population of equations evolves: blocks are added, removed,
swapped, their orders changed, terms copied between equations; every
equation's constants are fitted to the data (least squares). The best
equation at each size is kept (the hall of fame), from the simplest to the
richest, so you can see what each extra piece buys.

Then the found constants are compared with the physics laws, which the
search never saw:
    w   should be pi f            (the pattern swings at half the drive)
    k   should be one of the dish's allowed wavenumbers, j'_mn / R
        (the surface meets the wall flat), near the water-wave law's k
    the wall's rings, if found, swing at 2 pi f (the drive itself)

Run:   python3 symbolic_cymatics.py --hz 30
       python3 symbolic_cymatics.py --lattice --hz 120
       python3 symbolic_cymatics.py --check      (all cases, PASS/FAIL)
"""
import argparse
import math
import time

import numpy as np
from scipy import optimize, special

import cymatic_sim as sim

NPAR = {"J": 1, "ang": 1, "time": 2, "plane": 3}
# Where each constant may go: wavenumbers within what a camera could ever
# resolve, swings within what a speaker can drive; angles and phases free.
LO = {"J": [0.01], "ang": [-50.0], "time": [1.0, -50.0], "plane": [0.01, -50.0, -50.0]}
HI = {"J": [5.0], "ang": [50.0], "time": [5000.0, 50.0], "plane": [5.0, 50.0, 50.0]}
MAX_TERMS = 3


# ── the data ──
class Data:
    """Water height eta[point, time] at points (r, theta) and times t."""

    def __init__(self, r, th, t, eta):
        self.r, self.th, self.t, self.eta = r, th, t, eta
        self.x, self.y = r * np.cos(th), r * np.sin(th)
        self.var = float(np.var(eta))
        # The frequencies the water swings at, read off the data itself (the
        # search seeds its time blocks from these, as PySR seeds constants).
        dt = t[1] - t[0]
        spec = np.mean(np.abs(np.fft.rfft(eta * np.hanning(len(t)), axis=1)) ** 2, axis=0)
        freqs = np.fft.rfftfreq(len(t), dt) * 2 * math.pi
        order = np.argsort(spec[1:])[::-1] + 1
        self.peaks = [float(freqs[i]) for i in order[:4]]


def from_simulation(hz, seed=0, drive=1.5, points=120, swings=3, per_swing=12, settle=40.0):
    """Run the physics at `hz` until a pattern stands, then record the water's
    height at random points over a few swings of the pattern."""
    dish = sim.Dish(hz, seed=seed)
    dish.drive_g = drive * dish.onset_g()
    dish.advance(settle)
    rng = np.random.default_rng(seed + 100)
    r = dish.radius * np.sqrt(rng.uniform(0, 0.98, points))
    th = rng.uniform(0, 2 * math.pi, points)
    period = 2.0 / hz                               # one swing of the pattern
    n = swings * per_swing
    dt = swings * period / n
    eta = np.zeros((points, n))
    pictures = []
    for i in range(n):
        dish.advance(dt)
        eta[:, i] = dish.heights_at(r * np.cos(th), r * np.sin(th))
        pictures.append(dish.height()[::2, ::2].copy())         # for the window only
    t = np.arange(1, n + 1) * dt
    m, nn, a = dish.strongest(1)[0]
    k = [md[2] for md in dish.modes if md[:2] == (m, nn)][0]
    truth = dict(kind="shape", m=m, n=nn, k=k, w=math.pi * hz, hz=hz, swing=a,
                 edge_w=2 * math.pi * hz,
                 view=dict(x=dish.x[::2, ::2], y=dish.y[::2, ::2], water=dish.water[::2, ::2],
                           pictures=pictures, t=t))
    return Data(r, th, t, eta), truth


def lattice(hz, points=120, swings=3, per_swing=12, seed=0, depth=5.0, radius=20.0):
    """A square lattice made from the equations directly (the simulation
    can't make lattices yet): two straight waves at right angles, wavelength
    from the water-wave law at half the drive, swinging at half the drive."""
    rng = np.random.default_rng(seed + 200)
    k = sim.k_of_omega(math.pi * hz, depth)
    r = radius * np.sqrt(rng.uniform(0, 0.98, points))
    th = rng.uniform(0, 2 * math.pi, points)
    x, y = r * np.cos(th), r * np.sin(th)
    al = math.radians(20.0)
    n = swings * per_swing
    t = np.arange(1, n + 1) * swings * (2.0 / hz) / n
    space = (np.cos(k * (x * math.cos(al) + y * math.sin(al)) + 0.4)
             + np.cos(k * (-x * math.sin(al) + y * math.cos(al)) + 1.1))
    eta = 0.08 * space[:, None] * np.cos(math.pi * hz * t + 0.7)[None, :]
    ax = np.linspace(-1.12 * radius, 1.12 * radius, 128)
    X, Y = np.meshgrid(ax, ax)
    water = np.hypot(X, Y) < radius
    sp = (np.cos(k * (X * math.cos(al) + Y * math.sin(al)) + 0.4)
          + np.cos(k * (-X * math.sin(al) + Y * math.cos(al)) + 1.1))
    pictures = [np.where(water, 0.08 * sp * math.cos(math.pi * hz * ti + 0.7), 0.0) for ti in t]
    truth = dict(kind="lattice", k=k, w=math.pi * hz, hz=hz, angle_gap=90.0,
                 view=dict(x=X, y=Y, water=water, pictures=pictures, t=t))
    return Data(r, th, t, eta), truth


# ── equations ──
class Factor:
    __slots__ = ("kind", "m", "p")

    def __init__(self, kind, m=0, p=()):
        self.kind, self.m, self.p = kind, int(m), [float(v) for v in p]

    def copy(self):
        return Factor(self.kind, self.m, self.p)

    def value(self, D, p):
        if self.kind == "J":
            return special.jv(self.m, p[0] * D.r)[:, None]
        if self.kind == "ang":
            return np.cos(self.m * D.th - p[0])[:, None]
        if self.kind == "time":
            return np.cos(p[0] * D.t + p[1])[None, :]
        return np.cos(p[0] * (D.x * math.cos(p[1]) + D.y * math.sin(p[1])) + p[2])[:, None]

    def text(self):
        p = self.p
        if self.kind == "J":
            return f"J{self.m}({p[0]:.4f}·r)"
        if self.kind == "ang":
            return f"cos({self.m}θ − {p[0] % (2 * math.pi):.2f})"
        if self.kind == "time":
            return f"cos({p[0]:.2f}·t + {p[1] % (2 * math.pi):.2f})"
        return f"cos({p[0]:.4f}·(x·cos{math.degrees(p[1]) % 360:.0f}° + y·sin{math.degrees(p[1]) % 360:.0f}°))"


class Equation:
    def __init__(self, terms):
        self.terms = terms                 # list of lists of Factor
        self.coef = [0.0] * len(terms)
        self.loss = math.inf

    def copy(self):
        e = Equation([[f.copy() for f in term] for term in self.terms])
        e.coef, e.loss = list(self.coef), self.loss
        return e

    def size(self):
        return sum(len(term) for term in self.terms) + len(self.terms) - 1

    def text(self):
        parts = []
        for c, term in zip(self.coef, self.terms):
            parts.append(f"{c * 1000:+.1f}µm · " + " · ".join(f.text() for f in term))
        return "η = " + "  ".join(parts)

    def height_map(self, X, Y, t):
        """The water this equation describes, on a grid, at time t."""
        class _G:
            pass
        g = _G()
        g.x, g.y = X.ravel(), Y.ravel()
        g.r, g.th = np.hypot(g.x, g.y), np.arctan2(g.y, g.x)
        g.t = np.array([t])
        flat = [v for term in self.terms for f in term for v in f.p]
        A = self._columns(g, flat)
        return (A @ np.array(self.coef)).reshape(X.shape)

    def key(self):
        return tuple(sorted(tuple(sorted((f.kind, f.m) for f in term)) for term in self.terms))

    # Fitting the constants: nonlinear ones by least squares, the term
    # weights solved exactly inside (variable projection).
    def _columns(self, D, flat):
        cols, i = [], 0
        for term in self.terms:
            col = np.ones((len(D.r), len(D.t)))
            for f in term:
                n = NPAR[f.kind]
                col = col * f.value(D, flat[i:i + n])
                i += n
            cols.append(col.ravel())
        return np.stack(cols, axis=1)

    def fit(self, D, max_nfev=25):
        flat = [v for term in self.terms for f in term for v in f.p]
        lo = [v for term in self.terms for f in term for v in LO[f.kind]]
        hi = [v for term in self.terms for f in term for v in HI[f.kind]]
        flat = list(np.clip(flat, np.array(lo) + 1e-9, np.array(hi) - 1e-9)) if flat else flat
        y = D.eta.ravel()

        def resid(x):
            A = self._columns(D, x)
            c, *_ = np.linalg.lstsq(A, y, rcond=None)
            return A @ c - y
        try:
            if flat:
                res = optimize.least_squares(resid, flat, bounds=(lo, hi), x_scale="jac",
                                             max_nfev=max_nfev * len(flat))
                flat = list(res.x)
            A = self._columns(D, flat)
            c, *_ = np.linalg.lstsq(A, y, rcond=None)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            self.loss = math.inf
            return self
        i = 0
        for term in self.terms:
            for f in term:
                n = NPAR[f.kind]
                f.p = list(flat[i:i + n])
                i += n
        self.coef = list(c)
        r = A @ c - y
        self.loss = float(np.mean(r ** 2) / D.var) if D.var > 0 else math.inf
        if not np.isfinite(self.loss):
            self.loss = math.inf
        return self


# ── evolution ──
def random_factor(kind, rng, D):
    if kind == "J":
        return Factor("J", rng.integers(0, 18), [math.exp(rng.uniform(math.log(0.05), math.log(2.5)))])
    if kind == "ang":
        return Factor("ang", rng.integers(1, 18), [rng.uniform(0, 2 * math.pi)])
    if kind == "time":
        w = (D.peaks[rng.integers(len(D.peaks))] * rng.uniform(0.97, 1.03) if rng.random() < 0.7
             else math.exp(rng.uniform(math.log(5), math.log(2000))))
        return Factor("time", 0, [w, rng.uniform(0, 2 * math.pi)])
    return Factor("plane", 0, [math.exp(rng.uniform(math.log(0.05), math.log(2.5))),
                               rng.uniform(0, math.pi), rng.uniform(0, 2 * math.pi)])


def random_term(rng, D):
    kinds = list(rng.choice(list(NPAR), size=rng.integers(1, 4), replace=False))
    return [random_factor(k, rng, D) for k in kinds]


def mutate(eq, rng, D, other=None):
    e = eq.copy()
    op = rng.integers(0, 8)
    ti = rng.integers(len(e.terms))
    term = e.terms[ti]
    if op == 0:                                     # change an order m
        fs = [f for f in term if f.kind in ("J", "ang")]
        if fs:
            f = fs[rng.integers(len(fs))]
            f.m = max(1 if f.kind == "ang" else 0, f.m + int(rng.choice([-2, -1, 1, 2])))
    elif op == 1:                                   # add a block to a term
        missing = [k for k in NPAR if k not in {f.kind for f in term}]
        if missing:
            term.append(random_factor(missing[rng.integers(len(missing))], rng, D))
    elif op == 2 and len(term) > 1:                 # remove a block
        term.pop(rng.integers(len(term)))
    elif op == 3:                                   # replace a block
        i = rng.integers(len(term))
        others = [k for k in NPAR if k not in {f.kind for j, f in enumerate(term) if j != i}]
        term[i] = random_factor(others[rng.integers(len(others))], rng, D)
    elif op == 4 and len(e.terms) < MAX_TERMS:      # add a new term
        e.terms.append(random_term(rng, D))
    elif op == 5 and len(e.terms) > 1:              # remove a term
        e.terms.pop(ti)
    elif op == 6 and other is not None and len(e.terms) < MAX_TERMS:   # borrow a term
        e.terms.append([f.copy() for f in other.terms[rng.integers(len(other.terms))]])
    else:                                           # nudge the constants and refit
        for f in term:
            f.p = [v * rng.uniform(0.9, 1.1) for v in f.p]
    e.loss = math.inf
    return e


def search(D, generations=40, population=60, seed=0, parsimony=0.003, verbose=True,
           on_generation=None, stop=None):
    """Evolve equations for the data; return the hall of fame {size: Equation}.
    on_generation(g, fame) is called after every generation; stop (a
    threading.Event) ends the search early."""
    rng = np.random.default_rng(seed)
    pop = [Equation([random_term(rng, D)]).fit(D) for _ in range(population)]
    fame = {}

    def remember(e):
        s = e.size()
        if np.isfinite(e.loss) and (s not in fame or e.loss < fame[s].loss):
            fame[s] = e.copy()

    def fitness(e):
        return e.loss + parsimony * e.size()

    for e in pop:
        remember(e)
    t0 = time.time()
    history = []
    for g in range(generations):
        children = []
        for _ in range(population):
            a = min(rng.choice(len(pop), 4, replace=False), key=lambda i: fitness(pop[i]))
            b = pop[rng.integers(len(pop))]
            child = mutate(pop[a], rng, D, other=b).fit(D)
            children.append(child)
            remember(child)
        # Keep the fittest, one per structure, so the population stays varied.
        seen, nxt = set(), []
        for e in sorted(pop + children, key=fitness):
            if e.key() in seen:
                continue
            seen.add(e.key())
            nxt.append(e)
            if len(nxt) == population:
                break
        pop = nxt
        if on_generation is not None:
            on_generation(g + 1, fame)
        if stop is not None and stop.is_set():
            break
        # Stop once a simple equation explains the water and nothing better
        # has turned up for a while.
        simple = min([e.loss for s_, e in fame.items() if s_ <= 5] or [math.inf])
        history.append(simple)
        if simple < 0.01 and len(history) > 6 and simple > 0.95 * history[-7]:
            if verbose:
                print(f"  settled at generation {g + 1} ({time.time() - t0:.0f} s)", flush=True)
            break
        if verbose and (g % 10 == 9 or g == generations - 1):
            best = min(pop, key=lambda e: e.loss)
            print(f"  generation {g + 1}: best unexplained {best.loss:.2e} at size {best.size()} "
                  f"({time.time() - t0:.0f} s)", flush=True)
    return fame


def hall(fame):
    """The hall of fame, simplest first, each only if it beats every simpler one."""
    out, best = [], math.inf
    for s in sorted(fame):
        e = fame[s]
        if e.loss < best:
            out.append(e)
            best = e.loss
    return out


def pick(fame, good=0.02):
    """The simplest equation that leaves less than `good` of the water unexplained."""
    for e in hall(fame):
        if e.loss < good:
            return e
    return min(fame.values(), key=lambda e: e.loss)


# ── comparing with the physics ──
def judge(eq, truth, depth=5.0, radius=20.0):
    """[(check, ok, text)]: the found equation against the laws."""
    out = []
    out.append(("explains the water", eq.loss < 0.02, f"{eq.loss:.2%} of the water left unexplained"))
    times = [f for term in eq.terms for f in term if f.kind == "time"]
    main_w = min(times, key=lambda f: abs(abs(f.p[0]) - truth["w"])).p[0] if times else 0.0
    out.append(("swings at half the drive", abs(abs(main_w) / truth["w"] - 1) < 0.01,
                f"found w = {abs(main_w):.2f}/s; half of {truth['hz']:g} Hz is {truth['w']:.2f}/s"))
    if truth["kind"] == "shape":
        Js = [f for term in eq.terms for f in term if f.kind == "J" and f.m == truth["m"]]
        angs = [f for term in eq.terms for f in term if f.kind == "ang" and f.m == truth["m"]]
        k_found = Js[0].p[0] if Js else float("nan")
        allowed = special.jnp_zeros(truth["m"], 30) / radius if truth["m"] else \
            special.jnp_zeros(0, 30) / radius
        k_near = float(allowed[np.argmin(np.abs(allowed - abs(k_found)))]) if Js else float("nan")
        out.append(("shape m", bool(Js) and bool(angs) or (truth["m"] == 0 and bool(Js)),
                    f"the water has m = {truth['m']}; found "
                    + (", ".join(f.text() for f in Js + angs) or "no block of that order yet")))
        out.append(("k is the dish's own", bool(Js) and abs(abs(k_found) / k_near - 1) < 0.01,
                    (f"found k = {abs(k_found):.4f}; the dish allows {k_near:.4f} (j'_mn / R)" if Js
                     else f"no J{truth['m']} ring-wave found yet; the dish allows "
                          f"{truth['k']:.4f} for this shape")))
    else:
        planes = [f for term in eq.terms for f in term if f.kind == "plane"]
        ks = [abs(f.p[0]) for f in planes]
        ok_k = len(planes) >= 2 and all(abs(k / truth["k"] - 1) < 0.01 for k in ks[:2])
        gap = (abs(math.degrees(planes[0].p[1] - planes[1].p[1])) % 180) if len(planes) >= 2 else 0.0
        out.append(("straight waves at the law's k", ok_k,
                    f"found k = {', '.join(f'{k:.4f}' for k in ks)}; the law gives {truth['k']:.4f}"))
        out.append(("crossing at right angles", len(planes) >= 2 and abs(gap - 90) < 2,
                    f"angle between them {gap:.1f}°"))
    return out


def run(case, hz, seed=0, generations=40, verbose=True):
    D, truth = (lattice(hz, seed=seed) if case == "lattice" else from_simulation(hz, seed=seed))
    t0 = time.time()
    fame = search(D, generations=generations, seed=seed, verbose=verbose)
    best = pick(fame)
    if verbose:
        print("\n  hall of fame (simplest first, each beats all simpler ones):")
        for e in hall(fame):
            mark = "  <- chosen" if e is best else ""
            print(f"   size {e.size():2d}  unexplained {e.loss:9.2e}  {e.text()}{mark}")
    edge = [f for e in hall(fame) for term in e.terms for f in term
            if f.kind == "time" and abs(abs(f.p[0]) / (2 * math.pi * hz) - 1) < 0.01]
    return best, judge(best, truth), truth, bool(edge), time.time() - t0


def short(text, n=150):
    return text if len(text) <= n else text[:n - 1] + "…"


def window(case="shape", hz=30.0, seed=0, generations=40, show=True):
    """Everything on screen while it happens: the simulated water, the water
    the best equation so far describes, what it still misses, the equations
    it has found (simplest first), and the found numbers beside the laws.
    With show=False returns (fig, frame, state, start) for testing."""
    import threading
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.widgets import Button

    fig = plt.figure("Symbolic regression on a cymatic", figsize=(14, 8.6))
    axes = [fig.add_axes([0.01 + 0.33 * i, 0.47, 0.31, 0.47]) for i in range(3)]
    titles = ["1. the water, made by the physics",
              "2. the water, from the equation it found",
              "3. what the equation still misses"]
    blank = np.zeros((128, 128))
    ims = []
    for ax, title in zip(axes, titles):
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=10)
        ims.append(ax.imshow(blank, cmap="RdBu_r", vmin=-1, vmax=1))
    status = fig.text(0.01, 0.435, "", fontsize=10, family="monospace", va="top")
    fame_txt = fig.text(0.01, 0.395, "", fontsize=8, family="monospace", va="top")
    check_txt = [fig.text(0.01, 0.175 - 0.03 * i, "", fontsize=9.5, family="monospace", va="top")
                 for i in range(5)]
    st = {"run": 0, "stop": threading.Event(), "status": "", "fame": "", "checks": [],
          "best": None, "view": None, "frame": 0, "scale": 1.0, "hz": hz}

    def worker(run_id, case, hz, stop):
        st["status"] = f"making the water with the physics at {hz:g} Hz..."
        st["fame"], st["checks"], st["best"] = "", [], None
        D, truth = lattice(hz, seed=seed) if case == "lattice" else from_simulation(hz, seed=seed)
        if run_id != st["run"]:
            return
        st["view"] = truth["view"]
        st["scale"] = max(1e-9, max(float(np.abs(p).max()) for p in truth["view"]["pictures"]))
        what = ("a square lattice built from the equations" if case == "lattice"
                else f"the physics at {hz:g} Hz")
        t0 = time.time()

        def on_gen(g, fame):
            if run_id != st["run"]:
                stop.set()
                return
            best = pick(fame)
            st["best"] = best.copy()
            lines = []
            for e in hall(fame)[:7]:
                mark = "  <- chosen" if e is best else ""
                lines.append(f"size {e.size():2d} | explains {max(0.0, 1 - e.loss):7.2%} | "
                             + short(e.text(), 125) + mark)
            st["fame"] = "equations found, simplest first (each explains more than every simpler one):\n" \
                + "\n".join(lines)
            st["status"] = (f"{what}: generation {g}, {time.time() - t0:.0f} s — "
                            f"searching (the search was told no numbers, only the building blocks)")
            st["checks"] = judge(best, truth)

        search(D, generations=generations, seed=seed, verbose=False, on_generation=on_gen, stop=stop)
        if run_id == st["run"]:
            st["status"] = st["status"].replace("searching", "done").split(" (the search")[0]

    def start(case, hz):
        st["stop"].set()
        st["run"] += 1
        st["stop"] = threading.Event()
        st["hz"] = hz
        threading.Thread(target=worker, args=(st["run"], case, hz, st["stop"]), daemon=True).start()

    buttons = []
    for i, (label, case_, hz_) in enumerate([("30 Hz", "shape", 30.0), ("45 Hz", "shape", 45.0),
                                             ("60 Hz", "shape", 60.0), ("75 Hz", "shape", 75.0),
                                             ("lattice 120 Hz", "lattice", 120.0)]):
        b = Button(fig.add_axes([0.62 + 0.058 * i, 0.02, 0.055 if i < 4 else 0.12, 0.045]), label)
        b.label.set_fontsize(8)
        b.on_clicked(lambda _e, c=case_, h=hz_: start(c, h))
        buttons.append(b)
    b_stop = Button(fig.add_axes([0.62, 0.075, 0.1, 0.04]), "Stop search")
    b_stop.on_clicked(lambda _e: st["stop"].set())
    fig._buttons = buttons + [b_stop]

    def frame(_):
        status.set_text(st["status"])
        fame_txt.set_text(st["fame"])
        for i, t in enumerate(check_txt):
            if i < len(st["checks"]):
                name, ok, text = st["checks"][i]
                t.set_text(f"{'right' if ok else 'WRONG'}  {name}: {text}")
                t.set_color("#127a2a" if ok else "#b3261e")
            else:
                t.set_text("")
        v = st["view"]
        if v is not None:
            i = st["frame"] % len(v["pictures"])
            st["frame"] += 1
            truth_map = v["pictures"][i] / st["scale"]
            eq_map = np.zeros_like(truth_map)
            if st["best"] is not None:
                eq_map = np.where(v["water"], st["best"].height_map(v["x"], v["y"], v["t"][i]), 0.0) \
                    / st["scale"]
            miss = np.where(v["water"], truth_map - eq_map, 0.0)
            for im, img in zip(ims, (truth_map, eq_map, miss)):
                im.set_data(np.ma.masked_where(~v["water"], img))
        return ims + [status, fame_txt] + check_txt

    start(case, hz)
    if not show:
        return fig, frame, st, start
    fig._anim = FuncAnimation(fig, frame, interval=120, blit=False, cache_frame_data=False)
    print("Window open: the search runs while you watch. Close it to stop.", flush=True)
    plt.show()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Symbolic regression on a simulated cymatic.")
    ap.add_argument("--hz", type=float, default=30.0)
    ap.add_argument("--lattice", action="store_true", help="a square lattice made from the equations")
    ap.add_argument("--text", action="store_true", help="no window: print to the terminal")
    ap.add_argument("--check", action="store_true", help="every case, printed with right/wrong")
    ap.add_argument("--generations", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if not (a.text or a.check):
        window("lattice" if a.lattice else "shape", a.hz, a.seed, a.generations)
        return 0
    cases = ([("shape", f) for f in (30.0, 45.0, 60.0, 75.0)] + [("lattice", 120.0)]
             if a.check else [("lattice" if a.lattice else "shape", a.hz)])
    rows = []
    for case, hz in cases:
        print(f"\n=== {case} at {hz:g} Hz ===", flush=True)
        best, checks, truth, edge, secs = run(case, hz, a.seed, a.generations)
        print(f"\n  chosen: {best.text()}")
        if truth["kind"] == "shape":
            print(f"  truth:  shape ({truth['m']},{truth['n']}) k = {truth['k']:.4f}, "
                  f"swinging at {truth['w']:.2f}/s; the wall's rings at {truth['edge_w']:.2f}/s "
                  f"({'found in the hall of fame' if edge else 'not found'})")
        for name, ok, text in checks:
            rows.append((case, hz, name, ok, text))
            print(f"  {'PASS' if ok else 'FAIL'}  {name}: {text}")
        print(f"  ({secs:.0f} s)")
    if a.check:
        print()
        for case, hz, name, ok, text in rows:
            print(f"{'PASS' if ok else 'FAIL'}  {case:7s} {hz:4.0f} Hz  {name}")
        failed = sum(not r[3] for r in rows)
        print(f"\n{len(rows) - failed} of {len(rows)} checks pass")
        return 1 if failed else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

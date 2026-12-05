"""A cymatic made from the physics, lit by the rig's own lamp.

THE WATER
A round dish of radius R holds water h deep. Its surface can only take the
dish's own shapes, the Bessel modes that meet the wall flat (J_m'(k R) = 0):

    eta = sum  a_mn(t) J_m(k_mn r) cos(m theta + phi)

Each shape wobbles on its own at the frequency the water-wave law gives it,

    omega(k)^2 = (g k + (sigma/rho) k^3) tanh(k h)

Shaking the dish up and down with acceleration G cos(W t) makes gravity
stronger and weaker in turn, which pumps every shape like a swing (Benjamin
and Ursell, 1954):

    a'' + 2 gamma a' + [omega^2 - k tanh(k h) G cos(W t)] a + (saturation) = 0

A shape whose own frequency is near half the drive takes off once the pumping
beats its fading, and then rocks at half the drive frequency: that is the
Faraday pattern. Nothing picks the pattern; the shapes grow from the dish's
small disturbances and the ones nearest half the drive win.

The wall's meniscus also pushes rings in at the drive frequency itself (the
edge waves). They have no threshold and grow in proportion to the drive.

What physics does not pin down for a small dish is a setting here, to be
measured from the real water later, never tuned to one frequency:
  damping     how many times faster waves fade than water's viscosity alone
              predicts (the wall and the meniscus add a lot)
  saturation  how hard a big wave's own steepness stops it growing
  coupling    how strongly the shapes compete (above 1: one shape tends to win)
  meniscus    how strongly the wall pushes the edge rings

THE PICTURE
The camera looks straight down past a ring of LEDs. Flat water is a mirror and
shows only the LEDs; a patch of water tilted by slope s shows what flat water
shows at x + H s, where H is the lamp's height. The floor is seen through the
water, shifted a little by refraction (h (1 - 1/n) s). So the picture is the
silent dish's own photo, bent by the water's slope. The lamp and the floor
are measured from a photo of the silent dish, not drawn.

Run it:
    python3 cymatic_sim.py                   a window with sliders
    python3 cymatic_sim.py --hz 30 --seconds 40 --save out.png
"""
import argparse
import math
import os

import cv2
import numpy as np
from scipy import special

G = 9810.0            # mm/s^2
SIGMA_RHO = 7.3e4     # mm^3/s^2: water's surface tension over its density
NU = 1.0              # mm^2/s: water's viscosity
N_WATER = 1.333       # refractive index

HERE = os.path.dirname(os.path.abspath(__file__))
SILENT_PHOTO = os.path.join(HERE, "harness", "data", "silent_hires_2026-11-24.webp")


# ── the water-wave law ──
def omega_of_k(k, depth):
    """Angular frequency (rad/s) of a surface wave of wavenumber k (1/mm)."""
    k = np.asarray(k, dtype=float)
    return np.sqrt((G * k + SIGMA_RHO * k ** 3) * np.tanh(k * depth))


def k_of_omega(w, depth):
    """Wavenumber (1/mm) of a surface wave of angular frequency w."""
    lo, hi = 1e-4, 50.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if omega_of_k(mid, depth) < w:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def dish_shapes(w_target, radius, depth, band):
    """The dish's Bessel shapes whose own frequency is within `band` (a
    fraction) of w_target: [(m, n, k), ...]."""
    k_hi = k_of_omega(w_target * (1 + band), depth)
    out = []
    m = 0
    while True:
        n_zeros = int(k_hi * radius / math.pi) + 3
        zeros = special.jnp_zeros(m, n_zeros)
        if zeros[0] > k_hi * radius:
            break
        for n, j in enumerate(zeros, start=1):
            k = j / radius
            if abs(omega_of_k(k, depth) / w_target - 1.0) <= band:
                out.append((m, n, float(k)))
        m += 1
    return out


# ── the dish ──
class Dish:
    """The water in a round dish, shaken at `hz` with acceleration `drive_g`
    (in units of gravity). advance() steps the physics in time."""

    def __init__(self, hz=30.0, radius=20.0, depth=5.0, damping=3.0, saturation=20.0,
                 coupling=1.2, meniscus=0.03, band=0.15, grid=256, noise=2e-6, seed=0):
        self.radius, self.depth = float(radius), float(depth)
        self.damping, self.saturation = float(damping), float(saturation)
        self.coupling, self.meniscus = float(coupling), float(meniscus)
        self.band, self.noise = float(band), float(noise)
        self.rng = np.random.default_rng(seed)
        self.grid = int(grid)
        self.extent = 1.12 * self.radius           # the grid covers a bit past the wall
        ax = np.linspace(-self.extent, self.extent, self.grid)
        self.x, self.y = np.meshgrid(ax, ax)
        self.r = np.hypot(self.x, self.y)
        self.theta = np.arctan2(self.y, self.x)
        self.water = self.r < self.radius
        self.drive_g = 0.0
        self.set_frequency(hz)

    # The shapes for a frequency, and their sampled pictures.
    def _shape(self, m, k, orient, r, theta, table=False):
        """A shape's height and slope (x, y) at points. With table=True the
        Bessel functions come from a fine 1-D table in r (fast on the grid)."""
        ang = np.cos(m * theta) if orient == 0 else np.sin(m * theta)
        dang = -m * np.sin(m * theta) if orient == 0 else m * np.cos(m * theta)
        if table:
            rt = np.linspace(0.0, self.radius * 1.01, 6000)
            rt[0] = 1e-6
            jm = np.interp(r, rt, special.jv(m, k * rt))
            djm = np.interp(r, rt, k * special.jvp(m, k * rt))
            jm_r = np.interp(r, rt, special.jv(m, k * rt) / rt)
        else:
            jm = special.jv(m, k * r)
            djm = k * special.jvp(m, k * r)          # d/dr
            jm_r = jm / np.maximum(r, 1e-9)
        phi = jm * ang
        d_r = djm * ang
        d_t = jm_r * dang                            # (1/r) d/dtheta
        c, s = np.cos(theta), np.sin(theta)
        return phi, d_r * c - d_t * s, d_r * s + d_t * c

    def set_frequency(self, hz):
        """New drive frequency: the dish's shapes for it, and flat water."""
        self.hz = float(hz)
        self.W = 2.0 * math.pi * self.hz
        self.t = 0.0
        modes = []
        for (m, n, k) in dish_shapes(self.W / 2.0, self.radius, self.depth, self.band):
            for orient in ((0,) if m == 0 else (0, 1)):
                modes.append((m, n, k, orient, "faraday"))
        for (m, n, k) in dish_shapes(self.W, self.radius, self.depth, self.band):
            if m == 0:
                modes.append((m, n, k, 0, "edge"))
        self.modes = modes
        self.k = np.array([md[2] for md in modes])
        self.w = omega_of_k(self.k, self.depth)
        self.kappa = self.k * np.tanh(self.k * self.depth)
        self.gamma = 2.0 * NU * self.k ** 2 * self.damping
        self.is_far = np.array([md[4] == "faraday" for md in modes])
        n = len(modes)
        npx = self.grid * self.grid
        self.phi = np.zeros((n, npx), np.float32)
        self.dx = np.zeros((n, npx), np.float32)
        self.dy = np.zeros((n, npx), np.float32)
        inside = self.water.ravel()
        self.wall = np.zeros(n)
        self.norm = np.ones(n)
        for i, (m, nn, k, orient, kind) in enumerate(modes):
            phi, gx, gy = self._shape(m, k, orient, self.r.ravel(), self.theta.ravel(), table=True)
            norm = math.sqrt(np.mean(phi[inside] ** 2)) or 1.0   # each shape: 1 mm RMS per unit
            self.norm[i] = norm
            self.phi[i] = np.where(inside, phi / norm, 0.0)
            self.dx[i] = np.where(inside, gx / norm, 0.0)
            self.dy[i] = np.where(inside, gy / norm, 0.0)
            self.wall[i] = special.jv(m, k * self.radius) / norm
        self.q = np.where(self.is_far, self.noise * self.rng.standard_normal(n), 0.0)
        self.v = np.zeros(n)

    def thresholds_g(self):
        """For each Faraday shape, the drive (in g) where it starts to grow:
        the pumping must beat both the fading and the shape's distance from
        half the drive frequency."""
        delta = self.W / 2.0 - self.w
        gc = 4.0 * self.w * np.sqrt(self.gamma ** 2 + delta ** 2) / self.kappa / G
        return np.where(self.is_far, gc, np.inf)

    def onset_g(self):
        return float(np.min(self.thresholds_g()))

    # The physics in time.
    def _accel(self, t, q, v):
        Gt = self.drive_g * G * math.cos(self.W * t)
        steep = (self.k * q) ** 2
        sat = self.saturation * self.w ** 2 * ((1.0 - self.coupling) * steep
                                               + self.coupling * steep[self.is_far].sum())
        far = (-2.0 * self.gamma * v - (self.w ** 2 - self.kappa * Gt) * q - sat * q)
        edge = (-2.0 * self.gamma * v - self.w ** 2 * q + self.meniscus * self.wall * Gt)
        return np.where(self.is_far, far, edge)

    def advance(self, seconds):
        """Step the water forward in time (fourth-order Runge-Kutta, 32 steps
        per drive period)."""
        if seconds <= 0:
            return
        steps = max(1, int(math.ceil(seconds * self.hz * 32)))
        dt = seconds / steps
        q, v, t = self.q, self.v, self.t
        for _ in range(steps):
            a1 = self._accel(t, q, v)
            q2, v2 = q + 0.5 * dt * v, v + 0.5 * dt * a1
            a2 = self._accel(t + 0.5 * dt, q2, v2)
            q3, v3 = q + 0.5 * dt * v2, v + 0.5 * dt * a2
            a3 = self._accel(t + 0.5 * dt, q3, v3)
            q4, v4 = q + dt * v3, v + dt * a3
            a4 = self._accel(t + dt, q4, v4)
            q = q + dt / 6.0 * (v + 2 * v2 + 2 * v3 + v4)
            v = v + dt / 6.0 * (a1 + 2 * a2 + 2 * a3 + a4)
            t += dt
        # The dish is never perfectly still: tiny disturbances keep arriving,
        # as a random walk whose size depends on the time passed, not on how
        # often anyone looks (`noise` is the size per 0.05 s).
        kick = self.noise * math.sqrt(seconds / 0.05)
        q = q + np.where(self.is_far, kick * self.rng.standard_normal(len(q)), 0.0)
        self.q, self.v, self.t = q, v, t

    # What the water looks like now.
    def height(self):
        """Surface height (mm) on the grid."""
        return (self.q @ self.phi).reshape(self.grid, self.grid)

    def slope(self):
        return ((self.q @ self.dx).reshape(self.grid, self.grid),
                (self.q @ self.dy).reshape(self.grid, self.grid))

    def heights_at(self, px, py):
        """Surface height (mm) at arbitrary points (mm from the centre)."""
        px, py = np.asarray(px, float), np.asarray(py, float)
        r, th = np.hypot(px, py), np.arctan2(py, px)
        out = np.zeros(px.shape)
        for i, (m, n, k, o, kind) in enumerate(self.modes):
            out += self.q[i] * self._shape(m, k, o, r, th)[0] / self.norm[i]
        return np.where(r < self.radius, out, 0.0)

    def strongest(self, count=4):
        """The Faraday shapes carrying the most, [(m, n, mm), ...]: each
        shape's swing (both orientations together)."""
        env = np.sqrt(self.q ** 2 + (self.v / self.w) ** 2)
        by = {}
        for i, (m, n, k, o, kind) in enumerate(self.modes):
            if kind == "faraday":
                by[(m, n)] = by.get((m, n), 0.0) + env[i] ** 2
        ranked = sorted(((math.sqrt(a), m, n) for (m, n), a in by.items()), reverse=True)
        return [(m, n, a) for a, m, n in ranked[:count]]


# ── the lamp and the camera ──
def _circle_fit(p):
    A = np.c_[2 * p, np.ones(len(p))]
    sol = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)[0]
    return sol[:2], math.sqrt(sol[2] + (sol[:2] ** 2).sum())


class Lamp:
    """The rig's light and floor, measured from a photo of the silent dish:
    the LED reflections (the only bright things flat water shows), the floor
    seen through the water, and the dish wall that sets the scale."""

    def __init__(self, photo_path=SILENT_PHOTO, radius_mm=20.0):
        img = cv2.imread(photo_path)
        if img is None:
            raise FileNotFoundError(photo_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # The LEDs: bright blobs lying on one circle.
        _, b = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        n, lab, st, cen = cv2.connectedComponentsWithStats(b)
        blobs = [(c, i + 1) for i, (c, s) in enumerate(zip(cen[1:], st[1:])) if s[4] > 40]
        pts = np.array([c for c, _ in blobs])
        keep = np.ones(len(pts), bool)
        for _ in range(6):
            c, r = _circle_fit(pts[keep])
            keep = np.abs(np.hypot(*(pts - c).T) - r) < 0.05 * r
        self.lamp_centre, self.lamp_radius_px = c, r
        cores = np.isin(lab, [i for (_, i), k in zip(blobs, keep) if k])
        # Each LED's whole glow, not only its saturated core: everything
        # brighter than the floor around it that touches a core.
        _, glow = cv2.threshold(cv2.GaussianBlur(gray, (0, 0), 1.5), 90, 255, cv2.THRESH_BINARY)
        ng, glab = cv2.connectedComponents(glow)
        dots = np.isin(glab, np.unique(glab[cores & (glab > 0)])).astype(np.uint8)
        dots = cv2.dilate(dots, np.ones((15, 15), np.uint8))
        # The wall: along rays out from the lamp's centre, the steepest rise
        # in brightness after the dark band of the meniscus.
        blur = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 2)
        H, W = gray.shape
        edge = []
        for a in np.radians(np.arange(0, 360, 5)):
            rs = np.arange(1.05 * r, 1.45 * r)
            x, y = c[0] + rs * np.cos(a), c[1] + rs * np.sin(a)
            ok = (x > 1) & (x < W - 2) & (y > 1) & (y < H - 2)
            if ok.sum() < 0.8 * len(rs):
                continue
            prof = cv2.remap(blur, x[ok].astype(np.float32)[None], y[ok].astype(np.float32)[None],
                             cv2.INTER_LINEAR)[0]
            i0 = int(np.argmin(prof))
            d = np.diff(prof[i0:])
            if len(d) >= 3:
                j = i0 + int(np.argmax(d))
                edge.append((x[ok][j], y[ok][j]))
        self.centre, self.wall_px = _circle_fit(np.array(edge))
        self.px_per_mm = self.wall_px / float(radius_mm)
        floor = cv2.inpaint(img, dots * 255, 5, cv2.INPAINT_TELEA)
        self.floor = floor.astype(np.float32)
        self.light = np.clip(img.astype(np.float32) - self.floor, 0, None) * dots[..., None]
        # Where the photo is clipped white: the LEDs' true brightness is unknown there.
        self.clipped = cv2.GaussianBlur((gray >= 250).astype(np.float32), (0, 0), 1.0)
        self.photo = img

    def ring_fraction(self):
        """Where the LED ring sits, as a fraction of the wall's radius."""
        return self.lamp_radius_px / self.wall_px

    def to_px(self, xmm, ymm):
        return ((self.centre[0] + xmm * self.px_per_mm).astype(np.float32),
                (self.centre[1] + ymm * self.px_per_mm).astype(np.float32))


class Camera:
    """Looks straight down past the lamp; each picture averages the water over
    the exposure, as a real camera does."""

    def __init__(self, lamp, lamp_height_mm=200.0, exposure_ms=10.0, samples=None, brightness=10.0):
        self.lamp, self.H = lamp, float(lamp_height_mm)
        # Instants averaged per picture; None = enough for the frequency
        # (24 per drive period, at least 12), so fast swings aren't skipped.
        self.exposure_ms = float(exposure_ms)
        self.samples = None if samples is None else int(samples)
        # The LEDs' cores are clipped white in the silent photo, so the photo
        # can't say how bright they really are: how many times brighter than
        # white they are. A glint that crosses a patch for a small part of the
        # exposure still reads white when this is large, as on the rig.
        self.brightness = float(brightness)
        self._key = None

    def _prepare(self, dish):
        """Scale the photo to the dish grid's resolution once, so the thin
        LED reflections are averaged, not skipped."""
        key = (dish.grid, dish.extent, self.brightness)
        if key == self._key:
            return
        self._key = key
        mm_per_cell = 2.0 * dish.extent / dish.grid
        s = 2.0 / (mm_per_cell * self.lamp.px_per_mm)       # two samples per cell
        size = (max(1, int(self.lamp.photo.shape[1] * s)), max(1, int(self.lamp.photo.shape[0] * s)))
        self._floor = cv2.resize(self.lamp.floor, size, interpolation=cv2.INTER_AREA)
        light = self.lamp.light * (1.0 + (self.brightness - 1.0) * self.lamp.clipped[..., None])
        self._light = cv2.resize(light, size, interpolation=cv2.INTER_AREA)
        self._s = s

    def _look(self, dish):
        sx, sy = dish.slope()
        sx = np.where(dish.water, sx, 0.0)
        sy = np.where(dish.water, sy, 0.0)
        shift = dish.depth * (1.0 - 1.0 / N_WATER)
        fx, fy = self.lamp.to_px(dish.x + shift * sx, dish.y + shift * sy)
        lx, ly = self.lamp.to_px(dish.x + self.H * sx, dish.y + self.H * sy)
        s = self._s
        floor = cv2.remap(self._floor, fx * s, fy * s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        light = cv2.remap(self._light, lx * s, ly * s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return floor + light

    def expose(self, dish):
        """Advance the dish through one exposure and return the picture (BGR)."""
        self._prepare(dish)
        acc = None
        n = self.samples or max(12, math.ceil(self.exposure_ms / 1000.0 * dish.hz * 24))
        step = self.exposure_ms / 1000.0 / n
        for _ in range(n):
            dish.advance(step)
            pic = self._look(dish)
            acc = pic if acc is None else acc + pic
        return np.clip(acc / n, 0, 255).astype(np.uint8)

    def flat(self, dish):
        """The picture of flat water: should be the silent photo itself."""
        self._prepare(dish)
        z = np.zeros_like(dish.q)
        q = dish.q
        dish.q = z
        try:
            return np.clip(self._look(dish), 0, 255).astype(np.uint8)
        finally:
            dish.q = q


# ── showing it ──
def describe(dish):
    parts = [f"({m},{n}) {a * 1000:.0f} um" for m, n, a in dish.strongest(3) if a > 1e-4]
    on = dish.onset_g()
    rel = dish.drive_g / on if on > 0 else 0.0
    return (f"{dish.hz:.1f} Hz  drive {dish.drive_g:.3f} g = {rel:.2f} x onset ({on:.3f} g)  "
            f"t {dish.t:.1f} s\n" + ("shapes: " + ", ".join(parts) if parts else "flat water"))


def physics(dish):
    """The laws behind what's on screen, for this frequency."""
    lf = 2 * math.pi / k_of_omega(dish.W / 2, dish.depth)
    le = 2 * math.pi / k_of_omega(dish.W, dish.depth)
    need = {}
    for (m, n, k, o, kind), g in zip(dish.modes, dish.thresholds_g()):
        if kind == "faraday":
            need[(m, n)] = min(need.get((m, n), math.inf), g)
    ranked = sorted(need.items(), key=lambda kv: kv[1])[:6]
    return (f"law: the pattern rocks at {dish.hz / 2:g} Hz (half the drive); a wave that fast is "
            f"{lf:.1f} mm long\n     the wall's rings move at {dish.hz:g} Hz, {le:.1f} mm long, "
            f"no threshold\nshapes the dish allows near it, and the drive each needs to start:\n  "
            + "  ".join(f"({m},{n}) {g:.3f} g" for (m, n), g in ranked))


def height_rgb(h, water, scale=None):
    scale = scale or max(1e-6, float(np.abs(h[water]).max()))
    u = np.clip(h / scale, -1, 1)
    rgb = np.zeros(h.shape + (3,), np.float32)
    rgb[..., 0] = np.where(u > 0, 1.0, 1.0 + u)
    rgb[..., 2] = np.where(u < 0, 1.0, 1.0 - u)
    rgb[..., 1] = 1.0 - np.abs(u)
    rgb[~water] = 0.15
    return (rgb * 255).astype(np.uint8)


def save_side_by_side(path, dish, picture):
    left = height_rgb(dish.height(), dish.water)
    right = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
    both = np.hstack([left, right])
    cv2.imwrite(path, cv2.cvtColor(both, cv2.COLOR_RGB2BGR))


def run_window(dish, camera, show=True):
    """The interactive window. With show=False it returns (fig, frame,
    sliders) without opening anything, for testing."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.widgets import Button, Slider

    import copy
    import threading

    fig = plt.figure("Cymatic simulation", figsize=(14, 8.4))
    ax_h = fig.add_axes([0.01, 0.43, 0.32, 0.52])
    ax_p = fig.add_axes([0.34, 0.43, 0.32, 0.52])
    ax_r = fig.add_axes([0.67, 0.43, 0.32, 0.52])
    for a in (ax_h, ax_p, ax_r):
        a.set_xticks([]); a.set_yticks([])
    ax_h.set_title("1. the water, made by the physics (red up, blue down)", fontsize=9)
    ax_p.set_title("2. what the camera would see (your LED ring)", fontsize=9)
    ax_r.set_title("3. redrawn from the equation the finder wrote", fontsize=9)
    im_h = ax_h.imshow(height_rgb(dish.height(), dish.water))
    im_p = ax_p.imshow(cv2.cvtColor(camera.flat(dish), cv2.COLOR_BGR2RGB))
    im_r = ax_r.imshow(np.full((dish.grid, dish.grid, 3), 30, np.uint8))
    info = fig.text(0.01, 0.405, describe(dish) + "\n" + physics(dish), fontsize=8.5,
                    family="monospace", va="top")
    read_txt = fig.text(0.67, 0.405, "press 'Read it': the finder sees only the camera\n"
                        "pictures and writes the water's equation from the\n"
                        "dish's physics pieces; then it is checked against\n"
                        "the true water.", fontsize=8.5, family="monospace", va="top")

    def slider(y, label, lo, hi, val):
        return Slider(fig.add_axes([0.11, y, 0.33, 0.022]), label, lo, hi, valinit=val)

    s_hz = slider(0.225, "frequency Hz", 20, 120, dish.hz)
    s_drive = slider(0.195, "drive (g)", 0.0, 1.5, dish.drive_g)
    s_lamp = slider(0.165, "lamp height mm", 50, 600, camera.H)
    s_bright = slider(0.135, "LED brightness x", 1, 50, camera.brightness)
    s_exp = slider(0.105, "exposure ms", 0.5, 40, camera.exposure_ms)
    s_damp = slider(0.075, "damping x", 1, 12, dish.damping)
    s_sat = slider(0.045, "saturation", 1, 100, dish.saturation)
    s_speed = slider(0.015, "speed x", 0.25, 10, 1.0)
    b_flat = Button(fig.add_axes([0.52, 0.17, 0.11, 0.045]), "Flat water")
    b_onset = Button(fig.add_axes([0.52, 0.11, 0.11, 0.045]), "1.3 x onset")
    b_read = Button(fig.add_axes([0.52, 0.05, 0.11, 0.045]), "Read it")
    state = {"hz": dish.hz}
    reading = {"busy": False, "text": None, "image": None}

    def read_worker(snapshot, H, exposure, bright):
        import equation_finder as ef
        try:
            cam = Camera(camera.lamp, H, exposure, brightness=bright)
            pics, tr = ef.burst_with_truth(snapshot, cam)
            fnd = ef.Finder(camera.lamp, snapshot.hz, snapshot.radius, snapshot.depth,
                            lamp_height=H, exposure_ms=exposure, brightness=bright)
            eq, rep = fnd.find(pics, ef.SPREAD)
            light = (fnd.redraw(eq.faraday, eq.phi, eq.edge, samples=fnd.fine, frames=[0])[0]
                     if eq.faraday else np.zeros_like(fnd.floor))
            img = np.clip(fnd.floor + light, 0, 255).astype(np.uint8)
            reading["image"] = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            lines = ["it wrote: " + eq.text().replace("] · cos(", "]\n          · cos(")
                     .replace("\n    ", "\n          ")]
            if tr["swing"] < 0.005:
                lines.append("true water: flat (no pattern yet)")
                lines.append(("right: said no shape stands out" if not eq.faraday
                              else "WRONG: invented a shape on flat water"))
            else:
                err, ang = ef.water_error(eq, tr)
                tol = 360.0 / max(tr["m"], 1) / 12.0
                ok_shape = bool(eq.faraday) and eq.faraday[0][:2] == (tr["m"], tr["n"])
                lines.append(f"true water: shape ({tr['m']},{tr['n']}) turned "
                             f"{math.degrees(tr['psi']):.0f}°, swing {tr['swing'] * 1000:.0f} µm")
                lines.append(f"{'right' if ok_shape else 'WRONG'} shape   "
                             f"angle {'right' if ok_shape and ang <= tol else 'WRONG'} ({ang:.1f}° off)   "
                             f"height {'right' if ok_shape and err <= 0.35 else 'WRONG'} ({err:.0%} off)")
            lines.append(f"redraw match {eq.score:.2f} | scrambled {rep['scrambled']:.2f} | "
                         f"flat water {rep['flat']:.2f}")
            reading["text"] = "\n".join(lines)
        except Exception as e:                       # show it, never kill the window
            reading["text"] = f"reading failed: {e!r}"
        finally:
            reading["busy"] = False

    def on_read(_):
        if reading["busy"]:
            return
        reading["busy"] = True
        reading["text"] = "reading 4 frames of the water... (10-60 s)"
        snapshot = copy.deepcopy(dish)
        threading.Thread(target=read_worker, daemon=True,
                         args=(snapshot, s_lamp.val, s_exp.val, s_bright.val)).start()
    b_read.on_clicked(on_read)

    def on_flat(_):
        dish.set_frequency(dish.hz)
    b_flat.on_clicked(on_flat)

    def on_onset(_):
        dish.damping = s_damp.val                   # the onset depends on the damping now set
        dish.gamma = 2.0 * NU * dish.k ** 2 * dish.damping
        s_drive.set_val(round(1.3 * dish.onset_g(), 4))
    b_onset.on_clicked(on_onset)

    def frame(_):
        if abs(s_hz.val - state["hz"]) > 1e-6:
            state["hz"] = s_hz.val
            dish.set_frequency(s_hz.val)
        dish.drive_g = s_drive.val
        dish.damping, dish.saturation = s_damp.val, s_sat.val
        dish.gamma = 2.0 * NU * dish.k ** 2 * dish.damping
        camera.H, camera.exposure_ms = s_lamp.val, s_exp.val
        camera.brightness = s_bright.val
        dish.advance(max(0.0, 0.05 * s_speed.val - camera.exposure_ms / 1000.0))
        pic = camera.expose(dish)
        im_h.set_data(height_rgb(dish.height(), dish.water))
        im_p.set_data(cv2.cvtColor(pic, cv2.COLOR_BGR2RGB))
        info.set_text(describe(dish) + "\n" + physics(dish))
        if reading["text"] is not None:
            read_txt.set_text(reading["text"])
            reading["text"] = None
        if reading["image"] is not None:
            im_r.set_data(reading["image"])
            reading["image"] = None
        return im_h, im_p, im_r, info, read_txt

    if not show:
        return fig, frame, dict(hz=s_hz, drive=s_drive, lamp=s_lamp, bright=s_bright,
                                exposure=s_exp, damping=s_damp, saturation=s_sat,
                                speed=s_speed, flat=b_flat, onset=b_onset, read=b_read,
                                reading=reading, read_text=read_txt)
    import matplotlib
    if matplotlib.get_backend().lower() in ("agg", "pdf", "ps", "svg", "cairo", "template"):
        print(f"Can't open a window here (matplotlib backend '{matplotlib.get_backend()}'). "
              "Try: python3 cymatic_sim.py --seconds 40 --save out.png")
        plt.close(fig)
        return None
    fig._anim = FuncAnimation(fig, frame, interval=50, blit=False, cache_frame_data=False)
    print(describe(dish).split("\n")[0])
    print("Simulation window is open (a separate Python window; check the Dock if it's "
          "hidden). Patterns take some seconds to grow. Close the window to stop.", flush=True)
    plt.show()
    print("Window closed.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hz", type=float, default=30.0)
    ap.add_argument("--drive", type=float, default=None,
                    help="dish acceleration in g (default: 1.3 x this frequency's onset)")
    ap.add_argument("--radius", type=float, default=20.0, help="dish radius, mm")
    ap.add_argument("--depth", type=float, default=5.0, help="water depth, mm")
    ap.add_argument("--damping", type=float, default=3.0)
    ap.add_argument("--saturation", type=float, default=20.0)
    ap.add_argument("--lamp-height", type=float, default=200.0, help="mm above the water")
    ap.add_argument("--exposure", type=float, default=10.0, help="ms")
    ap.add_argument("--brightness", type=float, default=10.0,
                    help="how many times brighter than white the LEDs really are")
    ap.add_argument("--photo", default=SILENT_PHOTO, help="photo of the silent dish")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=0.0, help="headless: run this long, then save")
    ap.add_argument("--save", default=None, help="headless: water | picture side by side, PNG")
    a = ap.parse_args(argv)
    dish = Dish(a.hz, radius=a.radius, depth=a.depth, damping=a.damping,
                saturation=a.saturation, seed=a.seed)
    dish.drive_g = a.drive if a.drive is not None else 1.3 * dish.onset_g()
    camera = Camera(Lamp(a.photo, a.radius), a.lamp_height, a.exposure, brightness=a.brightness)
    if a.save:
        dish.advance(a.seconds)
        pic = camera.expose(dish)
        save_side_by_side(a.save, dish, pic)
        print(describe(dish))
        return
    run_window(dish, camera)


if __name__ == "__main__":
    main()

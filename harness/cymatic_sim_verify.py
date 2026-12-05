"""Verify cymatic_sim.py against the physics it claims.

The simulation is measured from the outside, the way real water would be:
heights at points over time, and the surface's shape. Each law is worked out
here on its own, not read from the simulation, and checked at several
frequencies with the same settings, so nothing can pass by being tuned to one
frequency.

  threshold    below the onset the drive predicts, the water stays flat;
               above it, a pattern grows
  half         the pattern rocks at half the drive frequency
  wavelength   the pattern's crest spacing is what the water-wave law gives
               for a wave at half the drive frequency
  wall         the surface meets the wall flat (no flow through the wall)
  edge rings   the wall's rings answer at the drive frequency itself, with no
               threshold, in proportion to the drive
  flat water   the camera's picture of flat water is the silent photo

Run:  python3 harness/cymatic_sim_verify.py [frequencies...]
"""
import math
import os
import sys

import cv2
import numpy as np
from scipy import special

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cymatic_sim as sim  # noqa: E402

G = 9810.0
SIGMA_RHO = 7.3e4
NU = 1.0


# ── the laws, worked out here ──
def wave_omega(k, h):
    return math.sqrt((G * k + SIGMA_RHO * k ** 3) * math.tanh(k * h))


def wave_k(w, h):
    lo, hi = 1e-4, 50.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if wave_omega(mid, h) < w else (lo, mid)
    return 0.5 * (lo + hi)


def onset_g(hz, radius, depth, damping, band=0.15):
    """The lowest drive (g) at which any of the dish's shapes near half the
    drive frequency is pumped faster than it fades (Mathieu with damping):
    4 w sqrt(gamma^2 + delta^2) / (k tanh(k h))."""
    W = 2 * math.pi * hz
    best = math.inf
    for m in range(0, 80):
        zeros = special.jnp_zeros(m, 40)
        if zeros[0] / radius > wave_k(W / 2 * (1 + band), depth):
            break
        for j in zeros:
            k = j / radius
            w = wave_omega(k, depth)
            if abs(w / (W / 2) - 1) > band:
                continue
            gamma = 2 * NU * k ** 2 * damping
            gc = 4 * w * math.sqrt(gamma ** 2 + (W / 2 - w) ** 2) / (k * math.tanh(k * depth)) / G
            best = min(best, gc)
    return best


# ── measuring the water from outside ──
def spectrum(dish, seconds=2.0, points=24, seed=1):
    """Heights at fixed points over time -> amplitude (mm) at each
    frequency, RMS over the points."""
    rng = np.random.default_rng(seed)
    r = dish.radius * np.sqrt(rng.uniform(0.05, 0.8, points))
    a = rng.uniform(0, 2 * math.pi, points)
    px, py = r * np.cos(a), r * np.sin(a)
    dt = 1.0 / (8.0 * dish.hz)
    n = int(round(seconds / dt))
    series = np.zeros((n, points))
    for i in range(n):
        dish.advance(dt)
        series[i] = dish.heights_at(px, py)
    w = np.hanning(n)
    amp = 2 * np.abs(np.fft.rfft(series * w[:, None], axis=0)) / w.sum()
    freqs = np.fft.rfftfreq(n, dt)
    return freqs, np.sqrt(np.mean(amp ** 2, axis=1))


def amp_at(freqs, amp, f):
    i = int(np.argmin(np.abs(freqs - f)))
    return float(amp[max(0, i - 1):i + 2].max())


def faraday_part(dish):
    """The part of the surface that flips sign every drive period (the f/2
    pattern), with the f-rings cancelled: (eta(t) - eta(t + 1/f)) / 2."""
    a = dish.height()
    dish.advance(1.0 / dish.hz)
    return 0.5 * (a - dish.height())


def wavenumber(field, dish):
    """sqrt(<|grad eta|^2> / <eta^2>) over the water: a shape's k, measured."""
    cell = 2.0 * dish.extent / dish.grid
    gy, gx = np.gradient(field, cell)
    inner = dish.r < 0.97 * dish.radius
    return math.sqrt(np.mean((gx ** 2 + gy ** 2)[inner]) / np.mean(field[inner] ** 2))


def wall_ratio(dish, field):
    """Radial slope just inside the wall, against the surface's typical slope."""
    ang = np.linspace(0, 2 * math.pi, 96, endpoint=False)
    R, d = dish.radius * (1 - 1e-9), 0.2
    outer = dish.heights_at(R * np.cos(ang), R * np.sin(ang))
    inner = dish.heights_at((R - d) * np.cos(ang), (R - d) * np.sin(ang))
    radial = np.sqrt(np.mean(((outer - inner) / d) ** 2))
    cell = 2.0 * dish.extent / dish.grid
    gy, gx = np.gradient(dish.height(), cell)
    inside = dish.r < 0.9 * dish.radius
    typical = math.sqrt(np.mean((gx ** 2 + gy ** 2)[inside]))
    return radial / max(typical, 1e-12)


# ── the checks ──
def check_frequency(hz, results, settle=40.0):
    d0 = sim.Dish(hz)
    on = onset_g(hz, d0.radius, d0.depth, d0.damping)
    row = lambda name, ok, text: results.append((hz, name, ok, text))

    sim_on = d0.onset_g()
    row("onset agrees", abs(sim_on / on - 1) < 0.02,
        f"law {on:.3f} g, simulation {sim_on:.3f} g")

    below = sim.Dish(hz, seed=2)
    below.drive_g = 0.85 * on
    below.advance(settle)
    f, a = spectrum(below)
    half_below = amp_at(f, a, hz / 2)
    row("flat below onset", half_below < 1e-4,
        f"0.85 x onset: half-frequency motion {half_below * 1000:.3f} um")

    above = sim.Dish(hz, seed=3)
    above.drive_g = 1.5 * on
    above.advance(settle)
    f, a = spectrum(above)
    half_above = amp_at(f, a, hz / 2)
    at_drive = amp_at(f, a, hz)
    peak = float(f[1:][np.argmax(a[1:])])
    row("grows above onset", half_above > 1e-2,
        f"1.5 x onset: half-frequency motion {half_above * 1000:.0f} um")
    row("rocks at half", abs(peak - hz / 2) <= (f[1] - f[0]) and half_above > at_drive,
        f"strongest motion at {peak:.1f} Hz (half of {hz:.0f} is {hz / 2:.1f})")

    fp = faraday_part(above)
    k_meas = wavenumber(fp, above)
    k_law = wave_k(math.pi * hz, above.depth)          # a wave at f/2
    row("wavelength", abs(k_meas / k_law - 1) < 0.15,
        f"crests {2 * math.pi / k_meas:.1f} mm apart, law {2 * math.pi / k_law:.1f} mm")

    wr = wall_ratio(above, fp)
    row("meets wall flat", wr < 0.15, f"radial slope at the wall {wr:.2f} of the typical slope")

    rings = []
    for mult in (0.4, 0.8):
        e = sim.Dish(hz, seed=4)
        e.drive_g = mult * on
        e.advance(10.0)
        f, a = spectrum(e, seconds=1.0)
        rings.append(amp_at(f, a, hz))
    ratio = rings[1] / max(rings[0], 1e-15)
    row("edge rings", rings[0] > 0 and abs(ratio - 2) < 0.2,
        f"at the drive frequency: {rings[0] * 1000:.2f} um at 0.4 x, {rings[1] * 1000:.2f} um at 0.8 x "
        f"(x{ratio:.2f} for twice the drive)")
    return above


def check_flat_picture(results):
    lamp = sim.Lamp()
    dish = sim.Dish(30)
    cam = sim.Camera(lamp)
    pic = cam.flat(dish).astype(np.float32)
    # The same view cut straight from the photo, without the camera code.
    cell = 2.0 * dish.extent / dish.grid
    scale = 1.0 / (cell * lamp.px_per_mm)
    x0 = lamp.centre[0] - dish.extent * lamp.px_per_mm
    y0 = lamp.centre[1] - dish.extent * lamp.px_per_mm
    M = np.float32([[scale, 0, -x0 * scale], [0, scale, -y0 * scale]])
    ref = cv2.warpAffine(cv2.GaussianBlur(lamp.photo, (0, 0), 0.5 / scale), M, (dish.grid, dish.grid),
                         flags=cv2.INTER_LINEAR).astype(np.float32)
    diff = float(np.abs(pic - ref)[dish.water].mean())
    results.append(("-", "flat water = photo", diff < 6.0,
                    f"mean difference {diff:.1f} grey levels inside the water"))
    ring = lamp.ring_fraction()
    results.append(("-", "lamp measured", 0.5 < ring < 0.95 and len(lamp.photo) > 0,
                    f"LED ring at {ring:.2f} of the wall radius, {lamp.px_per_mm:.1f} px/mm"))


def main(argv):
    freqs = [float(x) for x in argv] or [30.0, 45.0, 60.0, 75.0]
    results = []
    for hz in freqs:
        check_frequency(hz, results)
    check_flat_picture(results)
    width = max(len(r[1]) for r in results)
    for hz, name, ok, text in results:
        tag = f"{hz:>4.0f} Hz" if hz != "-" else "  optics"
        print(f"{'PASS' if ok else 'FAIL'}  {tag}  {name:<{width}}  {text}")
    failed = sum(not r[2] for r in results)
    print(f"\n{len(results) - failed} of {len(results)} checks pass")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

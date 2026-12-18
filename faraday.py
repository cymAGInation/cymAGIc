"""The physics of the dish, and a reading of the water taken through it.

A dish of water shaken vertically at f carries two families of surface wave:

  edge waves     The meniscus at the wall is pumped up and down and sends
                 waves inward AT THE DRIVE FREQUENCY f. No threshold: they
                 are there at any amplitude, in proportion to it, and in a
                 round dish they are rings.
  Faraday waves  Above a threshold amplitude the flat surface itself becomes
                 unstable and stands in a pattern AT HALF THE DRIVE FREQUENCY
                 (f/2). This is the cymatic. It grows from nothing at the
                 threshold, roughly as the square root of the distance above
                 it, and at higher drive it breaks into churn.

The two are told apart by their wavelength, which the water fixes: the
gravity-capillary dispersion relation

    omega^2 = (g k + (sigma / rho) k^3) tanh(k h)

gives k, and so the wavelength, for a wave of any frequency. A wave at f/2 is
longer than a wave at f (by about 1.6-1.8x in this dish), so a picture of the
surface shows which family it is, at any drive frequency, with nothing chosen
by hand.

The camera sees reflected light, which is brightest twice per wave, so a wave
of length L shows as bright bands L/2 apart, along with a weaker L.

DEFINITION here is the share of the dish's wave energy that the Faraday
pattern carries:

    definition = F / (F + E + N)

F: energy at the Faraday spacings (L_F and L_F/2), E: energy at the edge
waves' band spacing (L_E/2), both as the excess over the SILENT dish's own
spectrum, and N the silent dish's energy in those same bands, so flat water
reads zero and not a ratio of noise. Nothing is taught and no mark is set: the
silent dish is the reference, the dispersion relation says where to look.

On the rig (2026-11-13, measured on screenshots, before any camera frames):
silent 0.00, 30 Hz rings 0.29, a half-formed 60 Hz pattern 0.57, a full 75 Hz
pattern 0.75. The rings' bands were 4.4 mm apart (edge waves at 30 Hz: 4.3 mm)
and the 75 Hz pattern's 3.7 mm (Faraday at 75 Hz: 3.65 mm).

It never reaches 1: the edge waves are always there. The fullest pattern a
frequency has is the one just below where it starts to churn, and it is the
controller's business to find that edge.
"""
import collections
import math

import cv2
import numpy as np

G = 9.81                 # m/s^2
SIGMA_RHO = 7.3e-5       # water: surface tension / density, m^3/s^2


def wavelength_mm(wave_hz, depth_mm=5.0):
    """Wavelength (mm) of a surface wave of this frequency on water this deep."""
    w2 = (2.0 * math.pi * float(wave_hz)) ** 2
    h = max(float(depth_mm), 0.1) / 1000.0
    lo, hi = 1.0, 2.0e4                       # k in rad/m; the relation is monotonic in k
    for _ in range(60):
        k = 0.5 * (lo + hi)
        if (G * k + SIGMA_RHO * k ** 3) * math.tanh(k * h) < w2:
            lo = k
        else:
            hi = k
    return 2000.0 * math.pi / (0.5 * (lo + hi))


def faraday_mm(drive_hz, depth_mm=5.0):
    """The Faraday pattern's wavelength: the wave at half the drive frequency."""
    return wavelength_mm(drive_hz / 2.0, depth_mm)


def edge_mm(drive_hz, depth_mm=5.0):
    """The edge (meniscus) waves' wavelength: the wave at the drive frequency."""
    return wavelength_mm(drive_hz, depth_mm)


class FaradayReader:
    """Reads a square crop of the dish (the mask circle filling it).

    update() returns a dict, or None until the silent dish has been seen:
      definition   the Faraday waves' size against their full size at this
                   frequency, 0..1 (see DEFINITION below); smoothed over about a second
      share        F / (F + E + N): the Faraday share of the wave energy (the old definition)
      full         the energy (x silent) that counts as full here, learned this run
      faraday      F in units of the silent dish's energy in the same bands:
                   the pattern's strength, with no ceiling (grows with drive)
      edge         E likewise
      peak_mm      the wave spacing carrying the most excess energy right now
      faraday_mm, edge_mm   what the physics predicts for this frequency
      scale        mm per pixel in use (learned, see below)

    The dish teaches two things, each run: its silent spectrum (while the
    drive is off), and its own scale. The mask circle is set by eye, so the
    water's width in pixels is known to a tenth or so; the predicted spacings
    are a comb of known ratios, and the scale that puts the most excess energy
    on the comb is the dish's. It is searched within +-15% and eased in.
    """
    RES = 192
    BAND = 1.12              # a band is its spacing /BAND .. xBAND
    INNER = 0.74             # of the mask radius: inside the lamp's ring of reflections
    SMOOTH = 0.12            # per reading: about a second at 8-10 readings a second
    SCALES = (0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.15)

    # DEFINITION, since 2026-12-08: how big the Faraday waves are, as a share
    # of their full size at this frequency. The share that was here before
    # (F against the edge waves, now reported as "share") reads what KIND of
    # wave is on the water, not how much: at 45 Hz on 12-08 a first faint ring
    # read 0.62 and a nearly perfect pattern 0.51 (its strong edge waves pull
    # the share down), so the learner left the best pattern and, going down to
    # let the water go flat, never saw flat water. The Faraday band's energy
    # over the silent dish rose 5x -> 9x -> 26x -> 69x -> 149x with the
    # pattern that night. Energy goes as the square of the waves' height, so
    # the size is its square root, against the size where the waves stop
    # growing. That top is the dish's own and differs ~10x between
    # frequencies (about 150x at 30-45 Hz, 13x at 75 Hz in the old runs), so
    # it is learned per frequency this run from the readings themselves:
    # while the highest drive visited still reads the most, the top is not
    # reached and full is put ahead of it (FULL_AHEAD), so the climb goes
    # on; once a higher drive reads no more, the most is the top.
    BIN = 0.0025             # drive bins, as the dish map's
    ABOVE_N = 2              # readings a higher bin needs to say the top is reached
    FULL_AHEAD = 1.5         # energy still to come while the top is not reached
    PLATEAU = 0.8            # once reached: within the top's own scatter counts as full
                             # (the top drives read 133-173x at 45 Hz on 12-08), so the
                             # lowest drive that reaches it, where the still pattern is, is full
    FULL_MIN = 8.0           # full is never less than this over the silent dish: flat
                             # water's flicker in the band is about 1x
    _curve = None            # class default (live reload): freq -> {bin: recent energies}

    def __init__(self, dish_mm=40.0, depth_mm=5.0, water_fraction=0.9):
        self.dish_mm = float(dish_mm)
        self.depth_mm = float(depth_mm)
        # Water's width as a share of the mask's: the mask sits on the wall.
        self.water_fraction = float(water_fraction)
        self.nominal = self.dish_mm / (self.RES * self.water_fraction)    # mm per px
        self.scale_k = 1.0                                                 # learned correction
        n = self.RES
        yy, xx = np.mgrid[:n, :n].astype(np.float32)
        r = np.hypot(xx - (n - 1) / 2.0, yy - (n - 1) / 2.0) / (n / 2.0)
        self.window = np.clip((self.INNER - r) / 0.08, 0.0, 1.0).astype(np.float32)
        fy = np.fft.fftfreq(n)[:, None]
        fx = np.fft.fftfreq(n)[None, :]
        fr = np.hypot(fx, fy)                                  # cycles per pixel
        self.bin = np.minimum((fr * n).astype(int), n // 2).ravel()
        self.count = np.maximum(np.bincount(self.bin, minlength=n // 2 + 1), 1)
        self.cyc = np.arange(n // 2 + 1) / float(n)            # cycles/px of each radial bin
        self.view = None
        self.silent = collections.deque(maxlen=40)
        self.silent_profile = None
        self.smooth = None
        self.latest = None
        self.last_profile = None

    def set_dish_mm(self, dish_mm, tolerance=0.05):
        """A new size for the water (mm across), measured from the pattern
        by the finder's size readout. The learned correction only stretches
        25% either way, so a dish swap (40 -> 73 mm on 11-30) has to come in
        here: with the old size the Faraday pattern's bands land where edge
        rings belong and full water reads as rings. Returns True when the
        scale changed (the silent reference is kept: it does not depend on it)."""
        if not dish_mm or dish_mm <= 0 or abs(float(dish_mm) / self.dish_mm - 1.0) < tolerance:
            return False
        self.dish_mm = float(dish_mm)
        self.nominal = self.dish_mm / (self.RES * self.water_fraction)
        self.scale_k = 1.0
        self.smooth = None
        self._curve = None          # readings at the old scale were of other bands
        return True

    def after_reload(self):
        """Live reload into a running finder: the energies filed before 12-14
        counted the rings' light in the Faraday band; start the curve again."""
        self._curve = None
        self.smooth = None

    def _full_size(self, drive_hz, amplitude, energy, mixed):
        """File this reading, and return the energy that counts as full at
        this frequency (see DEFINITION above), or None with nothing to go on."""
        if self._curve is None:
            self._curve = {}
        bins = self._curve.setdefault(round(float(drive_hz), 1), {})
        if amplitude > 0 and not mixed:
            b = int(round(float(amplitude) / self.BIN))
            bins.setdefault(b, collections.deque(maxlen=12)).append(float(energy))
        med = {b: float(np.median(v)) for b, v in bins.items()}
        if not med:
            return None
        b_top = max(med, key=med.get)
        top = med[b_top]
        # The top is reached when a higher drive, read more than once, gave
        # no more, or when the drive has come back down from it (the learner
        # found its ceiling there: 30 Hz on 12-08 locked a full pattern at
        # 0.182 just under its highest drive and read only 0.68).
        here = int(round(float(amplitude) / self.BIN)) if amplitude > 0 and not mixed else None
        reached = (any(b > b_top and len(bins[b]) >= self.ABOVE_N for b in bins)
                   or (here is not None and here < b_top))
        return max(self.FULL_MIN, self.PLATEAU * top if reached else self.FULL_AHEAD * top)

    # ── the spectrum ──
    def profile(self, crop):
        """Wave energy by spatial frequency: the 2-D power spectrum of the
        dish's interior summed over direction (rings and cells alike)."""
        g = np.asarray(crop, dtype=np.float32)
        if g.shape != (self.RES, self.RES):
            g = cv2.resize(g, (self.RES, self.RES), interpolation=cv2.INTER_AREA)
        hp = g - cv2.GaussianBlur(g, (0, 0), self.RES / 8.0)   # drop the lighting's slow shading
        power = np.abs(np.fft.fft2(hp * self.window)) ** 2
        return np.bincount(self.bin, weights=power.ravel(), minlength=self.RES // 2 + 1)

    def _band(self, prof, spacing_mm, mm_per_px):
        f0 = mm_per_px / spacing_mm                            # cycles per px
        m = (self.cyc > f0 / self.BAND) & (self.cyc < f0 * self.BAND)
        return float(prof[m].sum())

    def _parts(self, prof, drive_hz, mm_per_px):
        lf = faraday_mm(drive_hz, self.depth_mm)
        le = edge_mm(drive_hz, self.depth_mm)
        far = self._band(prof, lf, mm_per_px) + self._band(prof, lf / 2.0, mm_per_px)
        edg = self._band(prof, le / 2.0, mm_per_px)
        return far, edg

    # ── per frame ──
    def update(self, crop, drive_hz, amplitude, view=None, mixed=False):
        if view != self.view:                  # a moved mask is a different picture
            self.view = view
            self.silent.clear()
            self.silent_profile = None
            self.smooth = None
            self.scale_k = 1.0
        prof = self.profile(crop)
        self.last_profile = prof               # for the wave PNN (wave_pnn.py)
        if amplitude <= 0 and not mixed:
            self.silent.append(prof)
            if len(self.silent) >= 8:
                # The low end, so water still ringing down after a stop does
                # not count as the silent dish.
                self.silent_profile = np.percentile(np.stack(self.silent), 30, axis=0)
        if self.silent_profile is None or not drive_hz or drive_hz <= 0:
            self.latest = None
            return None
        excess = np.clip(prof - self.silent_profile, 0.0, None)
        # The dish's own scale: where the comb of predicted spacings catches
        # the most excess energy. Only when there are waves to read it from.
        tries = [(sum(self._parts(excess, drive_hz, self.nominal * self.scale_k * s)), s)
                 for s in self.SCALES]
        base = self.nominal * self.scale_k
        caught = sum(self._parts(excess, drive_hz, base))
        noise = sum(self._parts(self.silent_profile, drive_hz, base))
        # The ruler is read off the Faraday pattern only: while the edge waves
        # carry more (rings below the threshold, 42 Hz on 12-14), the comb
        # slid until its Faraday band sat on them (0.253 -> 0.29-0.32 mm/px).
        f0, e0 = self._parts(excess, drive_hz, base)
        if amplitude > 0 and not mixed and caught > 4.0 * noise and f0 >= e0:
            best = max(tries)[1]
            self.scale_k = float(np.clip(self.scale_k * best ** 0.03, 0.75, 1.25))
        mm_per_px = self.nominal * self.scale_k
        far, edg = self._parts(excess, drive_hz, mm_per_px)
        n_far, n_edg = self._parts(self.silent_profile, drive_hz, mm_per_px)
        now = np.array([far, edg, n_far, n_edg], dtype=float)
        self.smooth = now if self.smooth is None else self.smooth + self.SMOOTH * (now - self.smooth)
        far, edg, n_far, n_edg = self.smooth
        share = far / (far + edg + n_far + n_edg + 1e-12)
        # KIND, since 2026-12-14: are these Faraday waves at all? Their band
        # against the edge waves' band. Rings below the threshold put a lot of
        # light in the Faraday band too (42 Hz, 12-14: as much as the formed
        # pattern), but far more in their own; a formed pattern has at least
        # as much in the Faraday band as in the edge band. So the Faraday
        # waves count only as far as they match the edge waves.
        kind = min(1.0, far / (edg + 1e-12))
        energy = far / (n_far + 1e-12) * kind   # the Faraday band over the silent dish, as far as it is Faraday
        full = self._full_size(drive_hz, amplitude, energy, mixed)
        # The kind is applied again AFTER the size: the size is against the
        # biggest this run has seen, so with only rings seen so far (12-14,
        # 12:46) the rings were the biggest and read full; kind keeps them at
        # what they are.
        definition = 0.0 if not full else float(kind * np.sqrt(min(1.0, max(0.0, energy) / full)))
        spacing = mm_per_px / np.maximum(self.cyc, 1e-9)
        ok = (spacing > 1.5) & (spacing < 30.0)
        peak = float(spacing[ok][int(np.argmax(excess[ok]))]) if excess[ok].any() else None
        self.latest = dict(
            definition=float(definition), share=float(share), kind=float(kind), full=full,
            faraday=float(far / (n_far + 1e-12)), edge=float(edg / (n_edg + 1e-12)),
            peak_mm=peak, faraday_mm=faraday_mm(drive_hz, self.depth_mm),
            edge_mm=edge_mm(drive_hz, self.depth_mm), scale=float(mm_per_px))
        return self.latest

    def status(self):
        s = self.latest
        if s is None:
            return "Physics: waiting for the silent dish (tone off) to learn its reference"
        kind = ("flat" if s["faraday"] < 1.0 and s["edge"] < 1.0
                else "edge waves (rings)" if s["definition"] < 0.5 and s["edge"] > s["faraday"]
                else "Faraday pattern")
        return (f"Physics: {kind}  |  definition {100 * s['definition']:.0f}% (the Faraday waves' size against their full"
                f" size here, {'-' if not s.get('full') else format(s['full'], '.0f')}x silent)"
                f"  |  Faraday {s['faraday']:.1f}x silent, edge waves {s['edge']:.1f}x"
                f"  |  bands {'-' if s['peak_mm'] is None else format(s['peak_mm'], '.1f')} mm apart"
                f" (Faraday {s['faraday_mm'] / 2:.1f}, edge {s['edge_mm'] / 2:.1f})")

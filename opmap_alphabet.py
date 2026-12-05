"""
opmap_alphabet — turn measured dish resonances into an opmap computing alphabet
==============================================================================

The opmap (opmap2d-audio.html) is already a discrete machine and does not know
it. Every pixel is a word A op B; its popcount becomes a signed potential

    spin = popcount - (bits - popcount)        # +1 per set bit, -1 per clear

and `voltageToFreq` spreads |spin| linearly across a slider range. But |spin|
only ever takes bits/2 + 1 distinct values (even bits) — the ramp is a
continuum standing in for an alphabet of five or nine symbols. Most of that
continuum is between the dish's modes, where the water makes mush, so the
readout is unreadable no matter how correct the logic upstream was.

This program closes that gap. It reads what the resonance finder actually
measured on this rig (locks.csv / the RigProfile JSON) and assigns each |spin|
level a real resonant mode, with the amplitude the finder calibrated for it.
The result is a lookup table: a small set of frequencies each of which is known
to form a stable standing wave, chosen to look as different from each other as
the topology data allows, so a camera can tell the symbols apart.

Three constraints are traded against each other, and they are not independent:

  LOCK QUALITY   the finder's stability score. A level driven at a frequency
                 the dish does not like produces a drifting figure, and a
                 drifting figure is not a symbol.

  SEPARATION     adjacent levels must look different. locks.csv records H1 (the
                 hole count) at each lock, which is exactly a per-frequency
                 topological signature. Two levels with the same H1 are two
                 symbols the readout cannot distinguish — the minimum H1 gap
                 across the alphabet is this computer's noise margin.

  PHASE          sign(spin) is carried as a 180-degree inversion against the
                 carrier. Inversion only changes the summed waveform's PEAK
                 EXCURSION — the thing that pushes a plate nonlinear — when the
                 ratio f/f0 is ODD:ODD in lowest terms. Measured here, not
                 assumed (see phase_delta). 3:1 and 5:3 work; 3:2 and 2:1 are
                 mathematically present and physically mute. So the sign bit is
                 free only if the alphabet lives on an odd-limit just lattice
                 above the carrier — which is also, and not by coincidence, a
                 tuning system you can play.

|spin| = 0 gets no mode. It is the balanced word, the true zero of the field:
carrier alone, no spin tone. It is a symbol by being silent.

Usage
-----
  python opmap_alphabet.py --bits 8
  python opmap_alphabet.py --bits 8 --carrier best-phase --emit-js alphabet.js
  python opmap_alphabet.py --bits 16 --profile rig.json --band 20 120
"""

import argparse
import csv
import json
import math
import os
import sys
from fractions import Fraction

import numpy as np


NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def freq_to_note(freq):
    """Same mapping the opmap's inspector uses, so the two agree on names."""
    if freq <= 0:
        return "—"
    semis = 12 * math.log2(freq / 440.0)
    midi = round(semis) + 69
    cents = round((semis - round(semis)) * 100)
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}{cents:+d}c"


# ──────────────────────────────────────────────────────────────────────────────
#  Measurements in
# ──────────────────────────────────────────────────────────────────────────────
#
# Two sources, same shape. locks.csv is the append-as-it-happens log the
# hypergraph memory writes (and it carries H1, which the profile JSON does not,
# so it is the richer source). The RigProfile JSON is the model the explorer
# builds. Merged by 1 Hz bin, best score wins — that is the same rule
# RigProfile.add uses, kept identical so the two never disagree.

class Mode:
    __slots__ = ("freq", "amp", "score", "h1")

    def __init__(self, freq, amp, score, h1):
        self.freq, self.amp, self.score, self.h1 = freq, amp, score, h1

    def __repr__(self):
        return f"Mode({self.freq:.1f}Hz amp={self.amp:.3f} s={self.score:.3f} h1={self.h1})"


def load_measurements(locks_path, profile_path):
    bins = {}

    def offer(freq, amp, score, h1):
        b = int(round(freq))
        prev = bins.get(b)
        if prev is None or score >= prev.score:
            # Keep H1 if the better-scoring row lacks it; a lock recorded
            # without a hole count is still a good amplitude calibration.
            bins[b] = Mode(freq, amp, score, h1 if h1 else (prev.h1 if prev else 0))

    if locks_path and os.path.exists(locks_path):
        with open(locks_path) as fh:
            for row in csv.DictReader(fh):
                try:
                    offer(float(row["freq"]), float(row["amp"]),
                          float(row["score"]), int(float(row.get("h1") or 0)))
                except (ValueError, KeyError, TypeError):
                    continue

    if profile_path and os.path.exists(profile_path):
        try:
            with open(profile_path) as fh:
                for v in json.load(fh).get("samples", {}).values():
                    offer(float(v[0]), float(v[1]), float(v[2]), 0)
        except Exception as e:
            print(f"[!] could not read profile {profile_path}: {e}", file=sys.stderr)

    return [bins[k] for k in sorted(bins)]


def usable(modes, band, amp_floor, score_floor):
    """DishScale's floors, for DishScale's reason: a 'lock' at ~zero amplitude
    is the still-dish artifact, not a standing wave."""
    lo, hi = band
    return [m for m in modes
            if lo <= m.freq <= hi and m.amp >= amp_floor and m.score >= score_floor]


def mode_width_hz(all_modes, freq):
    """Half-width of the resonance peak around `freq`, from the score curve.

    A 1 Hz linear scan gives a sampled response curve for free. Walking down
    both flanks to half the peak score says how far a mode can be detuned
    before it stops being that mode — which is what decides whether snapping to
    an odd:odd ratio is allowed or is just driving off-resonance.
    """
    by_bin = {int(round(m.freq)): m.score for m in all_modes}
    b = int(round(freq))
    peak = by_bin.get(b, 0.0)
    if peak <= 0:
        return 0.0
    # Half-PROMINENCE, not half-score. A 1 Hz scan of a live dish has a
    # non-zero baseline everywhere — 0.35-ish on this rig — so half of the
    # absolute score sits below the floor and the walk never terminates,
    # reporting every mode as arbitrarily broad. Measuring down from the peak
    # toward the surrounding baseline is what "how wide is this peak" means.
    near = [by_bin[k] for k in by_bin if abs(k - b) <= 6]
    baseline = float(np.median(near)) if near else 0.0
    if peak <= baseline + 1e-6:
        return 0.5                      # not a peak, just baseline
    half = baseline + (peak - baseline) * 0.5
    lo = hi = b
    while (lo - 1) in by_bin and by_bin[lo - 1] >= half:
        lo -= 1
    while (hi + 1) in by_bin and by_bin[hi + 1] >= half:
        hi += 1
    return (hi - lo) / 2.0 if (hi > lo) else 0.5


# ──────────────────────────────────────────────────────────────────────────────
#  Phase physics — measured, not asserted
# ──────────────────────────────────────────────────────────────────────────────
#
# The opmap encodes sign(spin) as a gain of -1 on the spin tone before it is
# summed with the carrier. Whether that reaches the water is an empirical
# question about the summed waveform, so it is answered by building the two
# waveforms and comparing them. RMS is identical by construction — equal energy
# — so the quantity that matters is crest factor: peak excursion per unit
# energy, the thing that decides whether the plate goes into nonlinear
# mode-hopping and draws a visibly different figure.

def crest(x):
    return float(np.max(np.abs(x)) / np.sqrt(np.mean(x ** 2)))


def phase_delta(f, f0, spin_amp=0.8125, carrier_amp=0.5, sr=96000, dur=1.0):
    """|crest(in-phase) - crest(inverted)|. Zero means sign is physically mute."""
    if f <= 0 or f0 <= 0:
        return 0.0
    t = np.arange(0.0, dur, 1.0 / sr)
    spin = spin_amp * np.sin(2 * np.pi * f * t)
    carr = carrier_amp * np.sin(2 * np.pi * f0 * t)
    return abs(crest(spin + carr) - crest(carr - spin))


def odd_odd_ratios(odd_limit=9, lo=1.0, hi=9.0):
    """The lattice on which sign survives: p/q in lowest terms, both odd.

    This is odd-limit just intonation — 3:1 a twelfth, 5:3 a major sixth,
    7:5 a septimal tritone, 9:7 a septimal major third. The constraint that
    makes the sign bit physical is the same one that makes the alphabet a
    playable scale, so nothing is being sacrificed to get music out of it.

    The odd limit is the whole point of the cap. 31:29 is odd:odd and so does
    break the inversion symmetry — but only by 0.016 in crest factor, which no
    plate will notice, and it is not an interval anyone can hear as one. Phase
    delta falls off hard with the size of the odd terms, so the ratios that are
    physically useful and the ratios that are musically meaningful are the same
    short list. Raise the limit only if you want more lattice points and are
    willing to buy them with a weaker sign bit.
    """
    odds = [n for n in range(1, odd_limit + 1, 2)]
    seen, out = set(), []
    for p in odds:
        for q in odds:
            fr = Fraction(p, q)
            if fr in seen:
                continue
            for octave in (1, 2, 4):        # odd:odd survives octave doubling
                v = float(fr) * octave      # of the numerator: 9:1, 5:1, 3:1…
                if lo <= v <= hi and (fr * octave) not in seen:
                    seen.add(fr * octave)
                    out.append((fr * octave, v))
            seen.add(fr)
    # Re-filter: doubling can make a numerator even, which kills the symmetry.
    out = [(f, v) for (f, v) in out
           if f.numerator % 2 == 1 and f.denominator % 2 == 1]
    return sorted(set(out), key=lambda o: o[1])


_LATTICE = odd_odd_ratios()


def snap_to_lattice(freq, carrier):
    """Nearest odd:odd multiple of the carrier, and the detune it costs."""
    if carrier <= 0 or freq <= 0:
        return freq, Fraction(1), 0.0
    fr, val = min(_LATTICE, key=lambda o: abs(1200 * math.log2(freq / (carrier * o[1]))))
    target = carrier * val
    return target, fr, 1200 * math.log2(target / freq)


# ──────────────────────────────────────────────────────────────────────────────
#  Alphabet selection
# ──────────────────────────────────────────────────────────────────────────────
#
# Exact, not greedy. The levels must be increasing in frequency (so |spin|
# ordering stays monotone in pitch — saturation reads as "higher", which is the
# intuition the opmap's ramp had and the only part of it worth keeping), and
# the objective decomposes into per-level and adjacent-pair terms, so a DP over
# (candidate, level) finds the true optimum in milliseconds.

def spin_levels(bits):
    """The |spin| values an n-bit word can actually produce.

    spin = 2*popcount - bits, so it shares parity with bits: even bits give
    {0,2,…,bits}, odd bits give {1,3,…,bits}. Level 0 exists only for even
    bits and is the null symbol.
    """
    return sorted({abs(2 * p - bits) for p in range(bits + 1)})


def select_alphabet(cands, n_levels, carrier, sep_weight, phase_weight,
                    spread_min, h1_span):
    """Pick n_levels modes maximising Σ lock quality + separation + phase."""
    if len(cands) < n_levels:
        return None

    def solo(m):
        _snapped, _fr, cents = snap_to_lattice(m.freq, carrier)
        # Phase value is scored at the snapped frequency but discounted by how
        # far the snap dragged the mode: a lattice point 200 cents off the
        # resonance is a lattice point the dish will not stand on.
        reach = mode_width_hz(cands, m.freq)
        drag = abs(carrier * snap_to_lattice(m.freq, carrier)[1] - m.freq)
        feasible = 1.0 if reach <= 0 else max(0.0, 1.0 - drag / max(reach, 0.5))
        pd = phase_delta(snap_to_lattice(m.freq, carrier)[0], carrier)
        return m.score + phase_weight * pd * feasible

    def pair(a, b):
        if max(a.freq, b.freq) / min(a.freq, b.freq) < spread_min:
            return None            # a semitone apart: they beat and smear
        return sep_weight * min(1.0, abs(a.h1 - b.h1) / h1_span)

    n = len(cands)
    NEG = -1e18
    dp = [[NEG] * (n_levels + 1) for _ in range(n)]
    back = [[None] * (n_levels + 1) for _ in range(n)]
    for i in range(n):
        dp[i][1] = solo(cands[i])
    for k in range(2, n_levels + 1):
        for i in range(n):
            best, bj = NEG, None
            for j in range(i):
                if dp[j][k - 1] <= NEG / 2:
                    continue
                p = pair(cands[j], cands[i])
                if p is None:
                    continue
                v = dp[j][k - 1] + p
                if v > best:
                    best, bj = v, j
            if bj is not None:
                dp[i][k] = best + solo(cands[i])
                back[i][k] = bj

    end = max(range(n), key=lambda i: dp[i][n_levels])
    if dp[end][n_levels] <= NEG / 2:
        return None
    out, i, k = [], end, n_levels
    while i is not None and k > 0:
        out.append(cands[i])
        i, k = back[i][k], k - 1
    return list(reversed(out))


# ──────────────────────────────────────────────────────────────────────────────
#  Report + emit
# ──────────────────────────────────────────────────────────────────────────────

def build(args):
    all_modes = load_measurements(args.locks, args.profile)
    if not all_modes:
        print("No measurements found. Run the resonance finder first:\n"
              "  python build/cymatic_resonance_finder_hypergraph.py --auto\n"
              f"(looked in {args.locks!r} and {args.profile!r})")
        return None
    cands = usable(all_modes, args.band, args.amp_floor, args.score_floor)
    print(f"[data] {len(all_modes)} measured bins, {len(cands)} usable in "
          f"{args.band[0]:.0f}–{args.band[1]:.0f} Hz "
          f"(score ≥ {args.score_floor}, amp ≥ {args.amp_floor})")
    if len(cands) < 2:
        print("Not enough usable modes to build an alphabet.")
        return None

    levels = spin_levels(args.bits)
    needed = [lv for lv in levels if lv != 0]      # |spin|=0 is the null symbol
    h1s = [m.h1 for m in cands if m.h1]
    h1_span = max(1.0, (max(h1s) - min(h1s)) if h1s else 1.0)

    # Carrier: the field's zero point. Every ratio is measured against it, so
    # this single choice decides whether the sign bit is physical at all.
    carrier_pool = ([m for m in cands if abs(m.freq - args.carrier_hz) < 1.0]
                    if args.carrier_hz else cands)
    if args.carrier == "strongest":
        carrier_pool = [max(cands, key=lambda m: m.score)]
    elif args.carrier_hz:
        pass                                        # explicit
    # "best-phase": try every candidate as carrier, keep the alphabet that
    # makes the most levels phase-live. Expensive only in the sense that it is
    # a few dozen DPs.

    best = None
    for cm in carrier_pool:
        pool = [m for m in cands if m.freq > cm.freq * 1.02]
        sel = select_alphabet(pool, len(needed), cm.freq, args.sep_weight,
                              args.phase_weight, args.spread_min, h1_span)
        if not sel:
            continue
        rows = []
        claimed = []          # drive frequencies already taken by lower levels
        for lv, m in zip(needed, sel):
            snapped, fr, cents = snap_to_lattice(m.freq, cm.freq)
            width = mode_width_hz(all_modes, m.freq)
            drag = abs(snapped - m.freq)
            # Three ways a snap is refused, and each is a different failure:
            #   too far in cents  — it is a different pitch, not a detune
            #   outside the peak  — the dish will not stand on it
            #   already claimed   — two symbols on one frequency is one symbol
            too_far = abs(cents) > args.max_snap_cents
            off_peak = drag > max(width, 0.5)
            drive = snapped if (args.snap and not too_far and not off_peak) else m.freq
            if any(max(drive, c) / min(drive, c) < args.spread_min for c in claimed):
                drive = m.freq
            if any(max(drive, c) / min(drive, c) < args.spread_min for c in claimed):
                continue        # this level cannot be placed distinctly at all
            claimed.append(drive)
            snapped_used = abs(drive - snapped) < 1e-6
            rows.append({
                "spin_abs": lv,
                "measured_hz": round(m.freq, 2),
                "drive_hz": round(drive, 3),
                "amp": round(m.amp, 4),
                "score": round(m.score, 4),
                "h1": m.h1,
                "ratio": f"{fr.numerator}:{fr.denominator}",
                "detune_cents": round(cents, 1),
                "mode_halfwidth_hz": round(width, 2),
                "snapped": bool(snapped_used),
                "snap_refused": ("" if snapped_used else
                                 ("too far" if too_far else
                                  "off peak" if off_peak else "collision")),
                "phase_delta": round(phase_delta(drive, cm.freq), 4),
                "note": freq_to_note(drive),
            })
        # Rank by how strongly sign reaches the water, summed over levels —
        # four levels at 0.016 is not better than three at 0.35, and counting
        # levels over a threshold said it was.
        phase_total = sum(r["phase_delta"] for r in rows)
        margin = min((abs(rows[i]["h1"] - rows[i - 1]["h1"])
                      for i in range(1, len(rows))), default=0)
        quality = (round(phase_total, 3),
                   margin / max(1.0, h1_span),
                   sum(r["score"] for r in rows))
        live = sum(1 for r in rows if r["phase_delta"] > args.phase_live)
        if len(rows) < len(needed):
            continue            # a level went unplaced — not a usable alphabet
        if best is None or quality > best[0]:
            best = (quality, cm, rows, live, margin)

    if best is None:
        print(f"Could not place {len(needed)} levels with spread ≥ "
              f"{args.spread_min}. Widen --band or lower --score-floor.")
        return None

    _quality, carrier, rows, live, margin = best
    return {
        "bits": args.bits,
        "carrier_hz": round(carrier.freq, 3),
        "carrier_amp": round(carrier.amp, 4),
        "carrier_note": freq_to_note(carrier.freq),
        "null_level": 0 if 0 in levels else None,
        "levels": rows,
        "phase_live_levels": live,
        "h1_noise_margin": int(margin),
    }


def report(a):
    print()
    print(f"  CARRIER  {a['carrier_hz']:.2f} Hz  amp {a['carrier_amp']:.3f}  "
          f"({a['carrier_note']})   — the field's zero point")
    if a["null_level"] is not None:
        print("  |spin|=0 -> carrier only (null symbol, no spin tone)")
    print()
    hdr = (f"{'|spin|':>6} {'drive':>8} {'amp':>7} {'score':>6} {'H1':>5} "
           f"{'ratio':>7} {'cents':>7} {'phase':>7}  note")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in a["levels"]:
        flag = "" if r["snapped"] else f"  <- unsnapped ({r['snap_refused']})"
        ph = f"{r['phase_delta']:.3f}" + ("" if r["phase_delta"] > 0.01 else " MUTE")
        print(f"{r['spin_abs']:>6} {r['drive_hz']:>8.2f} {r['amp']:>7.3f} "
              f"{r['score']:>6.3f} {r['h1']:>5} {r['ratio']:>7} "
              f"{r['detune_cents']:>+7.1f} {ph:>7}  {r['note']}{flag}")
    print()
    print(f"  readout noise margin : {a['h1_noise_margin']} holes between "
          f"adjacent symbols")
    print(f"  sign bit physical on : {a['phase_live_levels']}/{len(a['levels'])} levels")


def emit_js(a, path):
    """A drop-in for the opmap. Replaces the linear ramp with the measured
    table and hands the calibrated per-mode amplitude to the driver, which the
    opmap never had — its `0.5 + amplitude*0.5` is a normalised loudness, not a
    drive level, and the rig's calibrated amps vary tenfold across the band."""
    tbl = {r["spin_abs"]: [r["drive_hz"], r["amp"]] for r in a["levels"]}
    js = f"""// Generated by opmap_alphabet.py — measured on this rig, do not hand-edit.
// Each |spin| level is a frequency the resonance finder locked, driven at the
// amplitude it calibrated. |spin| = 0 is the null symbol: carrier only.
const DISH_ALPHABET = {{
  bits: {a['bits']},
  carrierHz: {a['carrier_hz']},
  carrierAmp: {a['carrier_amp']},
  levels: {json.dumps(tbl)}
}};

// Drop-in replacement for voltageToFreq(). Falls back to the old linear ramp
// when the word's |spin| has no measured mode, so an un-calibrated bit depth
// still makes sound instead of silence.
function voltageToFreqDish(spin, bits) {{
  const lvl = DISH_ALPHABET.levels[Math.abs(spin)];
  if (lvl) return lvl[0];
  const baseFreq = parseFloat(document.getElementById('baseFreqSlider').value);
  const freqRange = parseFloat(document.getElementById('freqRangeSlider').value);
  return baseFreq + (Math.abs(spin) / bits) * freqRange;
}}

// The drive level for this symbol. Absolute, calibrated, NOT a loudness curve.
function driveAmpDish(spin) {{
  const lvl = DISH_ALPHABET.levels[Math.abs(spin)];
  return lvl ? lvl[1] : null;
}}
"""
    with open(path, "w") as fh:
        fh.write(js)
    print(f"  wrote {path}")


def suggest_next(a, args):
    """What to go measure. The alphabet is only as good as the table under it,
    and the gaps are specific, so name them."""
    tips = []
    for r in a["levels"]:
        if not r["snapped"]:
            tips.append(f"--freq {r['measured_hz']:.0f}  (snap to {r['ratio']} "
                        f"lands {r['detune_cents']:+.0f}c out; scan "
                        f"{r['measured_hz']-2:.0f}–{r['measured_hz']+2:.0f} Hz "
                        f"at finer step to find the true peak)")
        elif r["phase_delta"] <= args.phase_live:
            tips.append(f"--freq {r['drive_hz']:.0f}  (phase mute here; look "
                        f"for a mode near an odd:odd multiple of "
                        f"{a['carrier_hz']:.0f} Hz instead)")
        elif not r["h1"]:
            tips.append(f"--freq {r['drive_hz']:.0f}  (no H1 signature "
                        f"recorded — cannot judge separation)")
    if tips:
        print("\n  next measurements worth taking:")
        for t in tips:
            print(f"    python build/cymatic_resonance_finder_hypergraph.py {t}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bits", type=int, default=8,
                   help="opmap word width (default 8)")
    p.add_argument("--locks", default="locks.csv")
    p.add_argument("--profile", default="rig.json")
    p.add_argument("--band", type=float, nargs=2, default=[18.0, 130.0],
                   metavar=("LO", "HI"))
    p.add_argument("--carrier", choices=["best-phase", "strongest"],
                   default="best-phase",
                   help="best-phase: pick the carrier that makes the most "
                        "levels' sign bit physical (default)")
    p.add_argument("--carrier-hz", type=float, default=None,
                   help="force a specific carrier frequency")
    p.add_argument("--amp-floor", type=float, default=0.03)
    p.add_argument("--score-floor", type=float, default=0.30)
    p.add_argument("--spread-min", type=float, default=1.06,
                   help="min frequency ratio between adjacent levels, so they "
                        "do not beat in the water (default 1.06 ~ a semitone)")
    p.add_argument("--sep-weight", type=float, default=0.8,
                   help="how hard to push adjacent symbols apart in H1")
    p.add_argument("--phase-weight", type=float, default=1.5,
                   help="how hard to prefer odd:odd ratios to the carrier")
    p.add_argument("--max-snap-cents", type=float, default=40.0,
                   help="refuse to retune a mode further than this to reach a "
                        "lattice point (default 40c, about a comma)")
    p.add_argument("--odd-limit", type=int, default=9,
                   help="largest odd term allowed in a lattice ratio. 9 gives "
                        "3:1 5:3 7:5 9:7 9:5 7:3 …; higher adds lattice points "
                        "with progressively weaker sign bits (default 9)")
    p.add_argument("--phase-live", type=float, default=0.01,
                   help="crest-factor delta above which sign counts as physical")
    p.add_argument("--snap", action=argparse.BooleanOptionalAction, default=True,
                   help="drive at the nearest odd:odd lattice point when it "
                        "falls inside the mode's measured width")
    p.add_argument("--emit-js", default=None, metavar="PATH")
    p.add_argument("--json", default=None, metavar="PATH")
    args = p.parse_args()

    global _LATTICE
    _LATTICE = odd_odd_ratios(odd_limit=args.odd_limit)

    a = build(args)
    if a is None:
        sys.exit(1)
    report(a)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(a, fh, indent=2)
        print(f"  wrote {args.json}")
    if args.emit_js:
        emit_js(a, args.emit_js)
    suggest_next(a, args)


if __name__ == "__main__":
    main()

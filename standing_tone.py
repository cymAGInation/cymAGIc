"""
Standing tone: the strongest frequency of a whole sound, not of one instant.

A bark or a word only holds still for a split second, so the dish never gets
long enough to form its pattern. This averages the entire clip into one
spectrum -- every non-silent frame, pitched frames counting more than noisy
ones -- and returns the peak of that average. Folded by octaves into the
dish's range, it is a frequency the resonance finder can hold for as long as
the water needs.

Same analysis as standing-tone.html, so the page and the finder agree.
Pure numpy; decoding uses macOS `afconvert` for anything that is not WAV.

    python standing_tone.py bark.wav [lo_hz hi_hz] [--wav cycle.wav]
"""

import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

N_FFT = 8192
GATE_DB = -45.0          # frames this far under the loudest frame are silence
TONAL_FRAC = 0.01        # a frame's tonality = energy share of its top 1% bins
PEAK_LO, PEAK_HI = 25.0, 8000.0

NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _read_wav(path):
    """PCM WAV of any channel count and 8/16/24/32-bit ints or 32/64-bit
    floats, mixed to mono. Parsed by hand: `wave` refuses the EXTENSIBLE
    header that every multichannel or 24-bit file carries."""
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a WAV file")
    pos, fmt, raw = 12, None, None
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], int.from_bytes(data[pos + 4:pos + 8], "little")
        body = data[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            tag = int.from_bytes(body[0:2], "little")
            if tag == 0xFFFE:                       # EXTENSIBLE: real tag in the GUID
                tag = int.from_bytes(body[24:26], "little")
            fmt = (tag, int.from_bytes(body[2:4], "little"),
                   int.from_bytes(body[4:8], "little"),
                   int.from_bytes(body[14:16], "little"))
        elif cid == b"data":
            raw = body
        pos += 8 + size + (size & 1)
    if fmt is None or raw is None:
        raise ValueError("WAV has no fmt/data chunk")
    tag, ch, sr, bits = fmt
    width = bits // 8
    raw = raw[:len(raw) - len(raw) % (width * ch)]
    if tag == 3:
        x = np.frombuffer(raw, "<f4" if width == 4 else "<f8").astype(np.float32)
    elif width == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
    elif width == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = np.where(v >= 1 << 23, v - (1 << 24), v).astype(np.float32) / (1 << 23)
    elif width == 4:
        x = (np.frombuffer(raw, "<i4") / 2**31).astype(np.float32)
    else:
        raise ValueError(f"unsupported WAV: format {tag}, {bits}-bit")
    return x.reshape(-1, ch).mean(axis=1), sr


def load_audio(path):
    """Mono float32 samples and the sample rate, from WAV/MP3/M4A/AIFF/..."""
    conv = shutil.which("afconvert")
    if conv:
        fd, tmp = tempfile.mkstemp(suffix=".wav"); os.close(fd)
        try:
            subprocess.run([conv, "-f", "WAVE", "-d", "LEI16", path, tmp],
                           check=True, capture_output=True)
            return _read_wav(tmp)
        except subprocess.CalledProcessError:
            pass  # Some CoreAudio installations cannot convert AAC.
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    if str(path).lower().endswith(".wav"):
        return _read_wav(path)
    decoder = shutil.which("ffmpeg")
    if not decoder:
        raise ValueError("Use a PCM WAV or install FFmpeg for compressed audio.")
    decoded = subprocess.run([decoder, "-v", "error", "-nostdin", "-i",
                              os.path.abspath(path), "-ac", "1", "-ar", "48000",
                              "-f", "f32le", "-"], capture_output=True)
    if decoded.returncode or not decoded.stdout:
        raise ValueError("Cannot decode audio. Try a PCM WAV.")
    return np.frombuffer(decoded.stdout, "<f4"), 48000


def average_spectrum(x, sr):
    """Tonality-weighted mean power spectrum of every non-silent frame.

    Returns (avg, n_used). Silence is gated out so a clip that is mostly
    quiet averages to its sound, not to its room noise.
    """
    hop = N_FFT // 4
    if len(x) < N_FFT:
        x = np.pad(x, (0, N_FFT - len(x)))
    n_frames = 1 + (len(x) - N_FFT) // hop
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::hop][:n_frames]
    rms = np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1))
    if rms.max() <= 0:
        return None, 0
    keep = np.flatnonzero(rms >= rms.max() * 10 ** (GATE_DB / 20))
    win = np.hanning(N_FFT)
    bins = N_FFT // 2 + 1
    k_top = max(4, round(bins * TONAL_FRAC))
    acc = np.zeros(bins); wsum = 0.0
    for s in range(0, len(keep), 256):
        P = np.abs(np.fft.rfft(frames[keep[s:s + 256]] * win, axis=1)) ** 2
        tot = P.sum(axis=1)
        top = np.partition(P, bins - k_top, axis=1)[:, bins - k_top:].sum(axis=1)
        w = np.where(tot > 0, (top / np.maximum(tot, 1e-300)) ** 2, 0.0)
        acc += (w[:, None] * P).sum(axis=0); wsum += w.sum()
    return (acc / wsum if wsum > 0 else acc), len(keep)


def strongest(avg, sr):
    """Peak of the average between 25 Hz and 8 kHz, parabolic-interpolated."""
    k0 = max(2, int(np.ceil(PEAK_LO * N_FFT / sr)))
    k1 = min(len(avg) - 2, int(min(PEAK_HI, sr * 0.47) * N_FFT / sr))
    k = k0 + int(np.argmax(avg[k0:k1 + 1]))
    a, b, c = 10 * np.log10(avg[k - 1:k + 2] + 1e-24)
    d = a - 2 * b + c
    return (k + (0.5 * (a - c) / d if d else 0.0)) * sr / N_FFT


def fold(f, lo, hi):
    """Move f by whole octaves into [lo, hi]: same note, a pitch the dish can
    hold. A range narrower than an octave keeps whichever octave lands nearer."""
    while f > hi: f /= 2
    while f < lo: f *= 2
    if f > hi and (f - hi) > (lo - f / 2):
        f /= 2
    return f


CHORD_VOICES = 4         # the carrier + up to three partials
CHORD_FLOOR = 0.1        # a voice needs this much of the strongest's power (-10 dB)
CHORD_SEP_CENTS = 60     # closer than this is the same note, not two
# The dish's ears. The amplitude a frequency needs to form its pattern grows
# about as f^1.95 (the Faraday threshold, measured 45-93 Hz), so a partial
# played at the sound's own level would land weaker in the water the higher it
# sits. Each voice is lifted by (f/carrier)^1.95: the sound's colour as the
# dish hears it, not as the speaker plays it.
DISH_EXP = 1.95


def chord(avg, sr, lo):
    """The whole averaged spectrum folded into the octave [lo, 2*lo).

    Every spectral peak is moved by octaves into that octave and its power
    added to the pitch class it lands on, so harmonics pile onto the notes
    they belong to. The strongest folded note is the carrier.

    Returns [(freq_hz, level), ...], carrier first with level 1.0; the
    others are drive levels relative to the carrier, dish-compensated.
    """
    db = 10 * np.log10(avg + 1e-24)
    k0 = max(2, int(np.ceil(PEAK_LO * N_FFT / sr)))
    k1 = min(len(avg) - 2, int(min(PEAK_HI, sr * 0.47) * N_FFT / sr))
    k = np.arange(k0, k1 + 1)
    is_peak = (avg[k] > avg[k - 1]) & (avg[k] >= avg[k + 1]) \
        & (db[k] > db[k0:k1 + 1].max() - 50)
    k = k[is_peak]
    a, b, c = db[k - 1], db[k], db[k + 1]
    d = a - 2 * b + c
    off = np.where(d != 0, 0.5 * (a - c) / np.where(d != 0, d, 1), 0.0)
    cents = (1200 * np.log2((k + off) * sr / N_FFT / lo)) % 1200
    # Power into a circular 1-cent profile, smoothed so a slightly sharp and
    # a slightly flat partial of the same note count together.
    prof = np.bincount(cents.astype(int) % 1200, weights=avg[k], minlength=1200)
    g = np.exp(-0.5 * (np.arange(-60, 61) / 15.0) ** 2)
    prof = np.convolve(np.concatenate([prof[-60:], prof, prof[:60]]), g, "valid")
    voices = []
    for i in np.argsort(prof)[::-1]:
        if prof[i] < CHORD_FLOOR * prof.max() or len(voices) == CHORD_VOICES:
            break
        if prof[i] < prof[i - 1] or prof[i] < prof[(i + 1) % 1200]:
            continue
        if any(min(abs(i - j), 1200 - abs(i - j)) < CHORD_SEP_CENTS
               for j, _ in voices):
            continue
        voices.append((i, prof[i]))
    f0, p0 = lo * 2 ** (voices[0][0] / 1200), voices[0][1]
    out = [(f0, 1.0)]
    for i, p in voices[1:]:
        f = lo * 2 ** (i / 1200)
        out.append((f, float(np.sqrt(p / p0) * (f / f0) ** DISH_EXP)))
    return out


# ── The average cycle ──────────────────────────────────────────────────────
# The sound cut into atoms a few periods long, every atom repitched to ONE
# period and slid into step with the others, then summed. What is periodic
# adds coherently; breath, scrape and noise land at random phases and
# average toward nothing. The limit is one cycle of waveform -- the sound's
# own shape, harmonic balance AND phases kept -- that loops as a perfectly
# flat tone. (PSOLA's repitching + gearbox time-synchronous averaging.)

CYCLE_P = 512            # samples per cycle while averaging
CYCLE_HARMONICS = 64     # the table keeps this many: 90 Hz x 64 = 5.8 kHz
CYCLE_ATOM_PERIODS = 4   # each atom spans this many of its own periods
CYCLE_MAX_ATOMS = 2000   # evenly spread across the voiced frames
YIN_THRESH = 0.15
F0_LO, F0_HI = 50.0, 1500.0


def pitch_track(x, sr):
    """YIN f0 per frame. Returns (centres, f0, confidence, rms)."""
    tmin, tmax = int(sr / F0_HI), int(np.ceil(sr / F0_LO))
    W = 1 << int(np.ceil(np.log2(2.2 * tmax)))
    Wi = W - tmax - 1
    hop = W // 4
    if len(x) < W:
        x = np.pad(x, (0, W - len(x)))
    nF = 1 + (len(x) - W) // hop
    frames = np.lib.stride_tricks.sliding_window_view(x, W)[::hop][:nF].astype(np.float64)
    nfft = 2 * W
    out_f0, out_conf = np.zeros(nF), np.zeros(nF)
    tau = np.arange(tmax + 2)
    for s in range(0, nF, 256):
        fr = frames[s:s + 256]
        head = np.zeros_like(fr); head[:, :Wi] = fr[:, :Wi]
        r = np.fft.irfft(np.conj(np.fft.rfft(head, nfft)) * np.fft.rfft(fr, nfft),
                         nfft)[:, :tmax + 2]
        c = np.concatenate([np.zeros((len(fr), 1)), np.cumsum(fr ** 2, axis=1)], axis=1)
        e0 = c[:, Wi][:, None]
        et = c[:, tau + Wi] - c[:, tau]
        d = np.maximum(e0 + et - 2 * r, 0.0)
        cm = np.ones_like(d)
        cs = np.cumsum(d[:, 1:], axis=1)
        # A frame whose analysis window is silent (a sound starting late in
        # it) has d == 0 everywhere; 0/0 must read "no pitch", not "perfect
        # pitch" -- it scored conf 1 at 1520 Hz and outvoted real frames.
        cm[:, 1:] = np.where(cs > 0, d[:, 1:] * tau[1:] / np.maximum(cs, 1e-300), 1.0)
        for i in range(len(fr)):
            row = cm[i]
            below = np.flatnonzero(row[tmin:tmax] < YIN_THRESH)
            if below.size:
                t = tmin + below[0]
                while t + 1 < tmax and row[t + 1] < row[t]:
                    t += 1
            else:
                t = tmin + int(np.argmin(row[tmin:tmax]))
            a, b, cc = row[t - 1], row[t], row[t + 1]
            dd = a - 2 * b + cc
            tf = t + (0.5 * (a - cc) / dd if dd > 0 else 0.0)
            out_f0[s + i] = sr / tf
            out_conf[s + i] = max(0.0, 1.0 - b)
    rms = np.sqrt((frames ** 2).mean(axis=1))
    centres = np.arange(nF) * hop + W // 2
    return centres, out_f0, out_conf, rms


def _rotate(C, frac):
    """Circular shift of a cycle's spectrum by `frac` of a period."""
    return C * np.exp(-2j * np.pi * np.arange(len(C)) * frac)


def average_cycle(x, sr):
    """The sound's average cycle. Returns dict(f0, table, coherence, atoms)
    or None when nothing in the sound is pitched.

    `table` is one cycle, CYCLE_P samples, peak 1, no DC, band-limited to
    CYCLE_HARMONICS. `coherence` (0-1) is how much of the atoms' energy
    survived the averaging: 1 = every atom the same shape, near 0 = noise.
    """
    centres, f0, conf, rms = pitch_track(x, sr)
    if rms.max() <= 0:
        return None
    voiced = np.flatnonzero((conf > 1 - 2 * YIN_THRESH)
                            & (rms >= rms.max() * 10 ** (GATE_DB / 20)))
    if voiced.size == 0:
        return None
    # One pitch for the whole sound: the energy-weighted median. Octave slips
    # of the tracker (and real octave leaps) fold onto it, so every atom is
    # cut at the period of the same note.
    w = rms[voiced] ** 2 * conf[voiced]
    o = np.argsort(f0[voiced]); cw = np.cumsum(w[o])
    fm = f0[voiced][o][np.searchsorted(cw, cw[-1] / 2)]
    if voiced.size > CYCLE_MAX_ATOMS:
        voiced = voiced[np.linspace(0, voiced.size - 1, CYCLE_MAX_ATOMS).astype(int)]
    P, K = CYCLE_P, CYCLE_ATOM_PERIODS
    atoms, energy = [], []
    for i in voiced:
        f = f0[i] * 2.0 ** np.round(np.log2(fm / f0[i]))
        T = sr / f
        pos = centres[i] - K * T / 2 + np.arange(K * P) * (T / P)
        if pos[0] < 0 or pos[-1] >= len(x) - 1:
            continue
        left = pos.astype(int)
        seg = x[left] + (pos - left) * (x[left + 1] - x[left])
        cyc = seg.reshape(K, P).mean(axis=0)          # its own periods, averaged
        C = np.fft.rfft(cyc)[:CYCLE_HARMONICS + 1]
        C[0] = 0.0
        atoms.append(C); energy.append(np.sum(np.abs(C) ** 2))
    if not atoms:
        return None
    A = np.array(atoms)
    # Slide each atom into step with the whole. First pass: line up the
    # fundamentals. Second: line up each atom against that first average by
    # full cross-correlation -- a bark's fundamental is weak, so its phase
    # alone is a poor anchor.
    A = np.array([_rotate(C, np.angle(C[1]) / (2 * np.pi)) for C in A])
    tmpl = A.sum(axis=0)
    fine = np.arange(4 * P) / (4 * P)
    E = np.exp(2j * np.pi * np.outer(fine, np.arange(A.shape[1])))
    best = np.argmax(np.real(E @ (A * np.conj(tmpl)).T), axis=0)
    A = np.array([_rotate(C, fine[b]) for C, b in zip(A, best)])
    acc = A.sum(axis=0)
    # Per harmonic, how much of the atoms' summed magnitude survived the
    # summing: in-phase atoms keep all of it, random-phase noise keeps ~1/N.
    coherence = float(np.sum(np.abs(acc) ** 2)
                      / max(np.sum(np.abs(A).sum(axis=0) ** 2), 1e-300))
    full = np.zeros(P // 2 + 1, complex); full[:len(acc)] = acc
    table = np.fft.irfft(full, P)
    table /= max(np.abs(table).max(), 1e-12)
    return dict(f0=float(fm), table=table, coherence=coherence, atoms=len(A))


def harmonic_grains(x, sr):
    """Pool overlapping grains at four octave-spaced durations into one cycle.

    Each grain supplies power at the nearest harmonic of a fixed 150 Hz
    reference. Retain the phase of each band's strongest contribution.
    Match the browser's grain positions, weighting and phase convention.
    """
    energy = np.zeros(CYCLE_HARMONICS + 1)
    strongest_bin = np.zeros_like(energy)
    phase = np.zeros_like(energy)
    for size in (1024, 2048, 4096, 8192):
        window = np.hanning(size)
        count = min(512, max(1, int(np.ceil(len(x) * 2 / size))))
        padded = np.pad(x, size // 2)
        bands = np.floor(np.arange(size // 2 + 1) * sr / (size * 150) + .5).astype(int)
        bins = np.flatnonzero((bands >= 1) & (bands <= CYCLE_HARMONICS))
        valid_bands = bands[bins]
        for frame in range(count):
            start = int((frame + .5) * len(x) / count)
            grain = padded[start:start + size] * window
            spectrum = np.fft.rfft(grain) / size
            power = np.abs(spectrum) ** 2
            energy += np.bincount(valid_bands, weights=power[bins],
                                  minlength=len(energy)) / count
            peaks = bins[power[bins] > strongest_bin[valid_bands]]
            for k in peaks:
                band = bands[k]
                if power[k] > strongest_bin[band]:
                    strongest_bin[band] = power[k]
                    phase[band] = np.angle(spectrum[k])
    if not energy.any():
        raise ValueError("No usable audio in the grains")
    energy[1] = max(energy[1], .36 * energy.max())
    return np.sqrt(energy) * np.exp(1j * phase)


def mirror_cycle(x):
    """The whole recording as one cycle: its loudness from start to end, then
    the same shape upside down (a push, then the matching pull). Returns the
    cycle's harmonics, as `harmonic_grains` does, for `grain_table`."""
    n = max(1, len(x) // 512)
    blocks = np.asarray(x, dtype=float)[:len(x) // n * n].reshape(-1, n)
    shape = np.sqrt((blocks ** 2).mean(axis=1))
    half = 1024                # finer than the 64 harmonics kept, so none alias
    shape = np.interp(np.linspace(0, 1, half, endpoint=False),
                      np.linspace(0, 1, len(shape), endpoint=False), shape)
    bins = np.fft.rfft(np.r_[shape, -shape])[:CYCLE_HARMONICS + 1]
    bins[0] = 0.0
    if not np.abs(bins).max() > 0:
        raise ValueError("No usable audio in the recording")
    return bins / np.abs(bins).max()


def grain_table(coefficients, hz, rate):
    """Keep the waveform periodic and drop harmonics above the device band."""
    limit = min(CYCLE_HARMONICS, int(.47 * rate / hz))
    if limit < 1:
        raise ValueError("Pitch exceeds the audio device's range")
    wave = np.fft.irfft(coefficients[:limit + 1], n=CYCLE_P)
    return wave / np.max(np.abs(wave))


def render_cycle(table, f, sr, seconds):
    """Loop the cycle at `f` Hz: a flat tone with the sound's shape."""
    ph = (np.arange(int(seconds * sr)) * f / sr) % 1.0 * len(table)
    i = ph.astype(int)
    return table[i] + (ph - i) * (table[(i + 1) % len(table)] - table[i])


def note_name(f):
    m = 69 + 12 * np.log2(f / 440.0); r = int(round(m))
    cents = int(round((m - r) * 100))
    return f"{NOTES[r % 12]}{r // 12 - 1}" + (f" {cents:+d}c" if cents else "")


def analyze(path, lo=None, hi=None):
    """The standing tone of a sound file.

    Returns dict(name, seconds, frames, source_hz, note, drive_hz, chord,
    cycle) -- `cycle` is average_cycle()'s dict plus its own drive_hz/note,
    or None for a sound with no pitch in it."""
    x, sr = load_audio(path)
    avg, used = average_spectrum(x, sr)
    if avg is None or used == 0:
        raise ValueError(f"{os.path.basename(path)} is silent")
    f = strongest(avg, sr)
    drive = fold(f, lo, hi) if lo and hi else f
    cyc = average_cycle(x, sr)
    if cyc is not None:
        cyc["drive_hz"] = fold(cyc["f0"], lo, hi) if lo and hi else cyc["f0"]
        cyc["note"] = note_name(cyc["f0"])
    # avg/sr ride along so the chord can be re-folded into another octave
    # later without decoding the file again (see `refold`).
    return dict(name=os.path.basename(path), seconds=len(x) / sr, frames=used,
                source_hz=f, note=note_name(f), drive_hz=drive,
                chord=chord(avg, sr, lo) if lo else None, cycle=cyc,
                avg=avg, sr=sr, grains=harmonic_grains(x, sr),
                mirror=mirror_cycle(x))


def refold(r, lo):
    """`analyze`'s result moved into the octave [lo, 2*lo): the tone, the
    chord and the cycle's drive all re-folded, nothing re-decoded."""
    out = dict(r, drive_hz=fold(r["source_hz"], lo, 2 * lo),
               chord=chord(r["avg"], r["sr"], lo))
    if r.get("cycle"):
        out["cycle"] = dict(r["cycle"], drive_hz=fold(r["cycle"]["f0"], lo, 2 * lo))
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    wav_out = None
    if "--wav" in args:
        i = args.index("--wav"); wav_out = args[i + 1]; del args[i:i + 2]
    if not args:
        print(__doc__); sys.exit(1)
    lo, hi = (float(args[1]), float(args[2])) if len(args) > 2 else (None, None)
    r = analyze(args[0], lo, hi)
    print(f"{r['name']}: {r['seconds']:.2f} s, {r['frames']} frames averaged")
    print(f"  standing tone {r['source_hz']:.2f} Hz ({r['note']})"
          + (f" -> drive {r['drive_hz']:.2f} Hz" if lo else ""))
    if r["chord"]:
        print("  chord " + ", ".join(f"{f:.2f} Hz {note_name(f)} x{a:.2f}"
                                     for f, a in r["chord"]))
    c = r["cycle"]
    if c is None:
        print("  cycle: nothing pitched to average")
    else:
        print(f"  cycle {c['f0']:.2f} Hz ({c['note']}) -> drive {c['drive_hz']:.2f} Hz, "
              f"{c['atoms']} atoms, coherence {c['coherence']:.2f}")
        if wav_out:
            # Hear it: 5 s of the flat tone at the sound's OWN pitch.
            import wave
            y = render_cycle(c["table"], c["f0"], 44100, 5.0) * 0.8 * 32767
            with wave.open(wav_out, "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(44100)
                w.writeframes(y.astype("<i2").tobytes())
            print(f"  wrote {wav_out}")

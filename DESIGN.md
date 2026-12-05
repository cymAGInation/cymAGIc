# Cymagic — Design

A camera-to-MIDI instrument for macOS. A camera watches cymatic patterns in a dish of
water; the app extracts the pattern's geometry and emits MIDI. Nothing else. Sound is
someone else's job.

The loop closes outside the app: your DAW turns the MIDI into a tone, the tone drives a
transducer under the dish, the water forms a new pattern, and the camera sees it.

```
   ┌─────────────────── C Y M A G I C ────────────────────┐
   │                                                       │
   │  ┌────────┐    ┌──────────────┐    ┌──────────────┐  │
   │  │ camera │───▶│ vision:polar │───▶│   mapping    │  │
   │  │        │    │ + angular FFT│    │  + dynamics  │  │
   │  └────────┘    └──────────────┘    └──────┬───────┘  │
   │       ▲                                   │          │
   └───────┼───────────────────────────────────┼──────────┘
           │                                   │ virtual MIDI port
           │                                   ▼
           │                        ┌─────────────────────┐
           │                        │    your DAW         │
           │                        │  ch1: sine  ch2: ♪  │
           │                        └─────┬──────────┬────┘
           │                              │          │
           │                       AudioBox out   headphones
           │                              │       (the music)
           │                              ▼
           │                         ┌────────┐
           │                         │  amp   │
           │                         └───┬────┘
           │                             ▼
           │                     ┌───────────────┐
           └──── light ──────────│  transducer   │
                                 │  + water dish │
                                 └───────────────┘
```

The app is a MIDI source. It has no audio engine, no synth, and no oscillator.

---

## 1. The two-channel principle

The most important structural decision.

Water produces large, legible standing-wave patterns roughly in the **20–150 Hz** band —
**MIDI notes 15–50** (D#0 to D3), about three octaves. That is far below anything you
want to listen to, and below what most speakers even reproduce. But a transducer bolted
to a dish will happily deliver it.

So a single note stream can't serve both purposes. The app emits the same musical
decision on two MIDI channels:

| Channel | Note range | What you patch it to |
|---|---|---|
| **Drive** (default ch 1) | 15–50, clamped | pure sine → AudioBox out → amp → transducer |
| **Music** (default ch 2) | drive + transpose (default +24) | whatever you want to hear |

Both the channel assignments and the transpose interval are user parameters. The
transpose matters more than it looks: it sets which dish modes the loop can reach.

**Patch the drive channel to a pure sine.** Harmonics excite competing modes at once and
smear the pattern into mush. The most boring possible patch gives the sharpest water.

A single-channel mode exists for when you just want notes out and don't care about the
loop.

---

## 2. Physical rig

- **Dish** — shallow, rigid, flat-bottomed. Glass or stainless, 100–150 mm diameter.
  Dark bottom, or clear over a matte black card.
- **Water depth** — 2–4 mm. Deeper damps the pattern; shallower lets surface tension
  dominate and the modes collapse.
- **Transducer** — a surface exciter (Dayton DAEX25-class) coupled to the dish bottom,
  or a small woofer with a rigid plate bonded to the cone. Rigid coupling is essential;
  compliance in the mount eats the pattern.
- **Amp** — the AudioBox USB 96 puts out line level, which will not drive an exciter.
  A small class-D amp (Dayton DTA-class, ~15–20 W) sits between them.
- **Light** — the hard part. Ripples read as specular caustics, so use a **low raking
  light**, or a ring light close to the lens axis over a dark bottom. Diffuse room light
  produces no contrast and the app sees nothing. Budget real time here.
- **Camera** — overhead, perpendicular, rigidly fixed. Continuity Camera (iPhone) is
  excellent: high frame rate, good low-light.
- **Isolation** — mount the camera on a *separate* stand from the dish. If the transducer
  shakes the camera, every extracted feature is contaminated by camera motion and the
  loop locks onto its own vibration instead of the water.

⚠️ Water sits on an electrically driven transducer. Keep the amp off the table surface,
leave a drip margin, seal the exciter face.

---

## 3. Vision pipeline

Per frame, on the GPU (Metal) except where noted:

1. **Capture** — AVFoundation, 1080p, highest available fps.
2. **ROI mask** — user drags a circle onto the dish; everything outside is discarded.
3. **Luminance + background subtraction** — running mean over ~2 s, subtracted, to
   isolate moving ripple structure from the static dish, reflections, and dust.
4. **Polar transform** — cartesian → (r, θ), 256 radial × 512 angular bins, centred on
   the ROI. This step is what makes everything after it cheap.
5. **Angular FFT** (vDSP, per radial band) → magnitude spectrum over angular harmonics.
   The dominant peak is **n**, the rotational symmetry order — the signature of a cymatic
   mode, and the primary feature. A 6-fold pattern lights up bin 6.
6. **Radial profile FFT** → **m**, the number of concentric nodal rings.
7. **Frame difference energy** → **agitation**.
8. **Second moments / centroid offset** → **asymmetry** (dish tilt, off-centre drive).

```swift
struct Features {
    var n: Float          // angular symmetry order, ~0–16
    var m: Float          // radial rings, ~0–8
    var agitation: Float  // 0–1, frame-to-frame change
    var asymmetry: Float  // 0–1
    var settled: Bool     // agitation below threshold for k frames
    var confidence: Float // angular peak sharpness — how mode-like is this really
}
```

`confidence` carries real weight. Much of the time the water is mid-transition and
genuinely *has no* symmetry order. A note emitted from a low-confidence frame is noise
that will feel like a bug but is the app faithfully reporting mush. **The mapper must be
allowed to emit nothing.**

Every feature gets an EMA before use. Raw per-frame values are far too jittery to play.

---

## 4. Mapping

| Feature | MIDI role |
|---|---|
| `n` (symmetry order) | scale degree — the melody |
| `m` (rings) | octave |
| `agitation` | velocity, and CC1 |
| `asymmetry` | CC10 (pan), or pitch bend |
| `settled` | **the trigger** |
| `confidence` | gate — below threshold, emit nothing |

Notes quantize to a user-selected scale, so the output stays musical regardless of what
the water does.

### Water-clocked timing (default)

Notes fire **when the pattern settles**, not on a metronome. The water's settling time
becomes the rhythm — and it varies with frequency and amplitude, so the piece breathes on
its own and the tempo is a physical property of the dish. This is the mode that makes it
an instrument instead of a webcam toy.

A grid-quantized mode exists for playing against a DAW clock. The app can also send MIDI
clock, but does not sync to it in water-clocked mode — the water is the clock.

---

## 5. Loop dynamics — the actual instrument

The physics gives a monotonic chain:

```
drive note ↑  →  surface wavelength ↓  →  symmetry order n ↑
```

(from the capillary-gravity dispersion relation ω² = (gk + σk³/ρ)·tanh(kh), with
n ≈ 2πR/λ for azimuthal modes in a dish of radius R)

So mapping `n` back to the next drive note closes a loop whose behaviour is set by the
**slope of that mapping**:

| Mapping slope | Regime | Sounds like |
|---|---|---|
| zero | fixed drone | one note forever |
| negative, gentle | stable fixed point | settles and stays |
| negative, steep | period-2, period-4 | alternating, then subdividing |
| steeper still | chaos | never repeats, stays bounded |
| **positive** | **runaway** | slams to the top of the range in ~4 steps |

This is logistic-map territory, and it is *the* compositional control — so it's exposed
directly rather than buried:

- **κ (gain)** — magnitude of the mapping slope. The main knob. Turning it up walks you
  through the bifurcation cascade.
- **α (damping)** — `next = (1−α)·last + α·mapped`. Smooths the trajectory.
- **dwell** — minimum ms between note changes. **Must be ≥ water settling time
  (200–800 ms).** Below that the loop chases patterns that haven't formed yet and howls.
  The single most common failure mode.
- **hysteresis** — `n` must change by ≥1 and hold for k frames before retriggering.
- **novelty** — if the loop parks on a fixed point beyond X seconds, perturb it. Stable
  settings are otherwise silent settings.

### Return-map view

Plot note(t) against note(t+1), live. A fixed point is one dot. Period-2 is two dots.
Chaos is a scattered attractor with visible structure. This makes the regime *visible*
while you turn κ, so tuning stops being guesswork. Small panel, high value.

---

## 6. Calibration sweep

On demand: step the drive channel through MIDI notes 15→50 (with pitch bend for
sub-semitone resolution), holding each for the settling time, recording observed `n`,
`m`, and `confidence`.

This measures the transfer function of *your* dish, water depth, mount, and patch — over
MIDI, through whatever synth you have loaded. No audio engine needed.

Worth building early, because it:

- shows which notes actually produce clean modes on your rig (most won't)
- lets the mapping be **inverted**: "I want 6-fold" → look up the note that gives it
- replaces guessed constants with measured ones
- makes the dish's mode structure legible, which is interesting by itself

Saved per-rig as a JSON profile. Re-run when water depth, dish, or the drive patch
changes — all three will move it.

---

## 7. Module layout

```
Cymagic/
  App/          CymagicApp.swift, AppState.swift
  Capture/      CameraController.swift  (AVCaptureSession, Continuity Camera)
                FrameBroker.swift       (CVPixelBuffer → MTLTexture)
  Vision/       Analyzer.swift          (per-frame orchestration)
                Shaders/Polar.metal     (cartesian → polar)
                Shaders/Diff.metal      (background subtract, frame diff)
                AngularFFT.swift        (vDSP)
                RadialProfile.swift     (vDSP)
                Features.swift
  Mapping/      Mapper.swift            (Features → MIDIEvent)
                Scale.swift             (quantization)
                LoopDynamics.swift      (κ, α, dwell, hysteresis, novelty)
                Calibration.swift       (MIDI sweep + rig profile)
  MIDI/         MIDIOut.swift           (CoreMIDI virtual source, ch/transpose config)
  UI/           ContentView.swift
                CameraView.swift        (live preview + ROI circle)
                PolarScope.swift        (the polar transform, live)
                HarmonicScope.swift     (angular spectrum, n highlighted)
                ReturnMapView.swift     (note(t) vs note(t+1))
                LoopPanel.swift         (κ, α, dwell)
```

No `Audio/`. The app never opens an output device.

---

## 8. Latency budget

| Stage | Time |
|---|---|
| Camera | 8–16 ms |
| Analysis (Metal) | < 5 ms |
| Mapping + MIDI out | ~0 |
| DAW round trip | 5–20 ms |
| **Water settling** | **200–1000 ms** |

The water dominates by roughly 50×. Software latency is irrelevant to this instrument.
Engineering effort goes to **settling detection and loop stability**, not to shaving
milliseconds. Do not optimize the signal path.

---

## 9. Build order

Physics first; music last.

1. **Camera + ROI + polar scope.** Just look at the water. Get the lighting right —
   nothing downstream works without contrast, and this is where the real time goes.
2. **Angular FFT + harmonic scope.** Confirm `n` tracks reality by driving the dish by
   hand from a tone generator and watching the bin move.
3. **MIDI out, open loop.** App emits notes; you patch a sine in the DAW; water responds.
   The loop is closed by hand at this point — you watch, you don't feed back yet.
4. **Calibration sweep.** Now the mapping has measured ground truth instead of guesses.
5. **Close the loop** with dwell and κ. Expect it to scream the first time; that's the
   dwell-too-short failure, and it's diagnostic rather than a bug.
6. **Return map + loop panel.** Tune the regimes.
7. **Scales, CCs, second channel polish.**

Steps 3 and 5 depend on your rig being live — the app makes no sound and moves no water
on its own.

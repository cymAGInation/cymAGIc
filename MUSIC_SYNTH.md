# The music synth, explained

How the resonance finder turns the dish into music and plays that music back into the water. Everything here is read from `build/cymatic_resonance_finder_hypergraph.py` and `nudge_controller.py` as they stand on 2026-12-07. The numbers are the current defaults in the code. They are settings, not laws.

---

## 1. The whole loop on one page

```
 camera ─► topology (H0 peaks, H1 loops, mesh) ─► COMPOSER picks notes
                                                      │
                     ┌────────────────────────────────┼─────────────────────┐
                     ▼                                ▼                     ▼
              MIDI port (out)              EarSynth (built-in)       "Water leads"
          virtual or hardware,          into the water (default)    harmony picks which
          MPE + just intonation         or a separate monitor        dish modes to drive
                                                      │
                                                      ▼
                                     SineDriver: carrier + notes, one limiter
                                                      │
                                                      ▼
                                      amp ─► transducer ─► dish ─► camera
```

There are two halves:

- **The composer** reads the pattern and decides which notes sound. Six modes are available (section 5).
- **The instrument** makes sound from those notes. It can do three things with them, separately or together:
  - send them out as MIDI to any synth or DAW;
  - play them on the built-in synth;
  - mix them into the dish drive, so the music changes the pattern that is composing it.

The third is what the rig is for. The music goes into the water, and each note's amplitude is tuned so it changes the pattern without wrecking it.

---

## 2. The drive: `SineDriver`

The drive is the single audio stream that feeds the amp and the coil. Everything that reaches the water passes through its one callback.

### The carrier
- It is one continuous sine at the finder's frequency and amplitude.
- **Phase is accumulated sample by sample**, in radians, rather than computed from absolute time. Computing from time made a frequency change jump the phase by hundreds of radians, which was a click and a thud in the coil. With accumulated phase, a retune is silent and leaves the standing wave in place.
- **Amplitude moves at most 2.0 units per second** (`MAX_SLEW`). A big move, like 0.99 → 0.26 on a retune, is spread over about 0.4 s instead of one 93 ms block. The water settles over seconds anyway, so this changes nothing physically and removes the thump. Small learner nudges still land within one block.
- **The carrier can be given a shape** (`set_wave`): one cycle of any waveform in place of the sine. A new shape crossfades in over 0.25 s, going through the sine, so it never steps.

### The hard ceiling: `MAX_SUM = 0.85`
This signal drives a real amplifier and transducer. The sum of everything (carrier, extra partials and music) may never exceed 0.85 on any sample. When there isn't room, things are **scaled down to fit**. They are not added and then clipped, because clipping would put a square wave into the coil.

The carrier always gets first claim. The learner placed it at the knee of its pattern, and a note added on top must not push it off. Everything else shares whatever headroom is left.

### Extra tones
- **`set_partials`** holds a chord of pure sines. The first one is the carrier. The rest are scaled together into the headroom, keeping their balance.
- **`set_note`** adds one extra tone beside the carrier without touching the carrier. The note dial uses it (section 4).
- Each partial keeps its own phase across chord changes, so a tone that stays in the chord is never restarted. A tone leaving the chord fades out rather than being cut, since a cut mid-cycle clicks as loudly as a phase jump.

### Music mixing
When the built-in synth is set to **Water**, the driver calls `music.render_water()` inside its own callback:

1. The room left on each sample is computed: `room = 0.85 − (carrier + partials envelope)`.
2. The synth's block is scaled so that its worst-case peak fits inside that room.
3. Music fades in and out over a block (`music_on`). It is silent whenever the carrier is at zero, so Stop and the silent-dish baseline really are silent.

Carrier and music share **one** limiter. Two separate audio streams on the same output were measured peaking at 1.13, past full scale.

### Self-check
Every block, the driver records:
- **underruns**: the callback missed its deadline, heard as a pop;
- **jumps**: a sample stepped further than any of the sines could move, meaning a click the program made;
- **clips**: a sample went past ±1;
- **deadline margin**: how early each block was ready.

These answer "is the pop in our signal?" with data instead of guessing. `health()` reports them.

---

## 3. The built-in synth: `EarSynth`

### Voices
- Up to **24 voices**. When it is full, the oldest held voice is stolen with a fast 30 ms fade.
- Each voice has a key (who owns it, such as a loop or a chord slot), an exact frequency, a phase and a level.
- **Pitch is fractional MIDI**: `Hz = 440 · 2^((note − 69)/12)`. A note can be 60.14, not just 60, which is how just intonation reaches the synth exactly.
- **Envelope**: 12 ms attack, which reads as a note without clicking, and 350 ms release.
- **Velocity → loudness**: `(velocity/127)^1.5`, so soft notes are quieter than a straight line would make them.
- A key plays one note at a time. A new note on the same key releases the old one.

### Two different sounds for two destinations

| | Into the **water** (`render_water`) | To a **monitor** output (`render`) |
|---|---|---|
| Waveform | **pure sine** | soft organ: fundamental 0.70, 2nd harmonic 0.20, 3rd 0.10 |
| Why | the dial measured each note's level as a sine; harmonics would drive dish modes it never measured | sounds fuller to ears |
| Level per note | its own tuned amplitude, or the hand-set volume | the hand-set volume |
| How a chord shares | each note × **1/√n** | normalised so the total never passes the volume |

**Why 1/√n:** independent motions add in quadrature. Four notes, each tuned to make a certain amount of wobble, make about that same amount together, not four times it. Gain changes ramp across a block, so a note entering or leaving doesn't step the others.

### Where it plays
- **Water** (the default): it hands itself to the SineDriver and is mixed into the coil's drive.
- **A named output**: its own stream on another device, for listening without touching the dish. It refuses to open a stream on the coil's own output, since that would bypass the shared limiter. It warns if the output is a software device (Multi-Output, BlackHole, Loopback, …), because that could route the music to the coil unmixed.

---

## 4. Tuning each note into the water (the dial)

Every frequency moves the water differently. Low notes shake the dish hard and high notes barely touch it. A single volume for all notes would be too much for some and inaudible to others. So, with **Manual amplitude** off, the learner tunes the notes **one at a time**:

1. **Pick the next untuned note.** `next_untuned()` returns the loudest note now sounding that has no level yet on this carrier.
2. **Pause the music.** While a note is on the dial, all other music is out of the water, so the reading belongs to that note alone.
3. **Hold the carrier still.** The learner keeps the carrier where it is and freezes its own adjustments for the whole dial. Nothing the note causes is taught to the amplitude map.
4. **Climb gently.** The note starts low (0.04) and rises in small steps toward the **perturb %**, the target extra motion as a fraction of the pattern's contrast. The note may go up to **3× the carrier's amplitude** (`TUNED_MAX`), because high notes need much more to be felt.
5. **Check a sag in definition with the note taken out.** Definition sometimes drops on its own, so a drop isn't blamed on the note until it is tested:
   - Still sagging with the note out: the water moved by itself. It takes a new baseline and carries on. If the pattern is gone entirely, it hands back to the learner to find it again, and the note waits.
   - Recovers with the note out: the note did it. That level becomes the **ceiling**, and the dial backs off to the last level that held.
6. **Confirm by on/off pairs.** Before a level is accepted, the note is switched on, off, on, off. The motion with the note is compared against the water alone, read right beside it, so slow drift cancels. The level is accepted only if the difference reaches about the target (≥ 85%) **and** is more than twice its own scatter. This was added because on the rig the carrier's own motion wandered 10–26% between readings, and single readings were landing notes at amplitudes too small to do anything.
7. **File it and play on.** The level is stored as `{note Hz: amp}` and the music comes back with every tuned note at its own level. **Untuned notes stay out of the water** until their turn.

**Levels are not remembered.** They last for this carrier and this run. A new carrier frequency clears them all, because the dish drifts and they are measured, not recalled.

With **Manual amplitude** on, the "Music amplitude" slider sets every note at once, and the learner holds and files nothing.

---

## 5. The composers (Music mode)

All of them read the live topology, the H0 peaks (bright nodes) and H1 loops (enclosed cells), each tracked frame to frame with an age and a fade-out life. They differ in how a shape becomes a note.

### `loops` (default): the cells conduct (`LoopConductor`)
- Each living H1 loop holds one sustained note while it lives.
- **Angle around the dish → scale degree**, so cells around a ring arpeggiate through the scale.
- **Radius → octave**, inner cells high and rim cells low, spanning 3 octaves.
- **Persistence → velocity.**
- The 12 strongest loops get voices.
- A loop that flickers out keeps its note for **300 ms** before release, so flicker sounds as sustain instead of retriggers.
- A still, rich foam sounds as a full held chord. When the pattern morphs, you hear the chord re-voice as loops are born and merge.

### `harmony`: a developing piece from a still pattern (`HarmonicVoicer`)
This mode solves a specific problem. A standing wave is, by definition, not moving, so any fixed mapping from position to note plays the same notes forever. Its parts:

- **`ReservoirNet`**: an *untrained* recurrent network with random weights and no learning from data.
  - Its inputs are cymatic features, an **internal clock**, and **the pitch classes it is currently playing** (feedback, so it hears itself).
  - The clock is four oscillators at golden-ratio-spaced rates (0.037–0.157 Hz). Their sum never exactly repeats, so the state keeps moving even when the water is still.
  - `--harmony-drift` sets how restless it is.
  - `--plasticity` lets it slowly rewrite its own weights as it plays: units that fire together connect more strongly. At 0 the weights stay frozen.
- **`HarmonicSelector`**: the network never picks notes. It outputs a preference over the 12 pitch classes, and the selector picks a **consonant chord** (maj, min, maj7, min7, dom7, sus2, sus4, add9, min9, 6). The choice weighs four things:
  - what the network wants;
  - avoiding pitch classes played recently (`--harmony-novelty`);
  - smooth voice-leading from the last chord;
  - staying in key (`--harmony-key-gravity`).

  Every candidate is consonant, so the result is in tune by construction.
- **Voices**: each tracked loop or node still owns a voice. Its *position* picks which chord tone and which octave it plays, so the pattern still shapes the music while the harmony develops.
  - A voice holds its note for at least about a third of a beat. Nodes sitting on a boundary between two chord tones were measured retriggering 37 times per second.
  - Missing features get a grace period. 658 of 670 note-ons at one slow tempo were this flapping, not real chord changes.
- **`EmotionArc`** (`--emotion`): four sections of 45 s each, adding up to about a three-minute story:

  | Section | Mood | Ends with |
  |---|---|---|
  | exposition | calm | an authentic cadence |
  | development | uneasy | a half cadence |
  | climax | tense | no rest |
  | resolution | home | an authentic cadence |

  Valence and arousal set mode, tempo, register and density. `--emotion-blend` mixes the composed arc with the water's own mood: regular means happy, agitated means aroused.
- **`MotifPlayer`** (`--motif`): a melody over the chord bed.
  - The strongest nodes, ordered by angle, **spell** an 8-note phrase. Its alphabet is the current chord, so it is in tune.
  - The reservoir mutates the phrase a little between statements (`--motif-vary`).
  - When the dish returns to a state it has been in before, its theme comes back, varied (`--motif-recall`).
- **`MorphCodex`** (`--codex`): a census, kept across sessions, of the dish's forms, what each has sounded like, and what tends to follow it. It steers the harmony by the given amount. It is stored in `~/Downloads/cymagic_morph_codex.json` unless `--codex-file` is set.
- **Tempo**:
  - **One** master number, `--bpm` (default 72). One beat is one melody note, and a chord lasts `--motif-div` beats (default 2).
  - The water swings the tempo around that BPM (`--harmony-tempo`), symmetrically, so the average stays what you set.

### `oscillators`: a physical loop on one carrier (`OscillatorField`)
- Nodes are coupled oscillators that pull their neighbours toward simple ratios: 1/2, 2/3, 3/4, 4/5, 3/5 and their inverses. Unison is left out on purpose, since with it every oscillator collapses onto one pitch.
- The music is that message passing, transposed up 24 semitones into the audible range.
- The physical drive stays one steady carrier. This mode only nudges the carrier's amplitude: up when the standing wave is weak, down when it turns chaotic.

### `geo`: the shape is the chord (`GeometricComposer`)
- Vertex angles are projected onto the 12-note circle. With `--geo-circle fifths`, the default, neighbours around the dish are a fifth apart, which is more consonant.
- A DFT of that histogram gives the pattern's **fold** (n-gon), which sets how many notes are in the chord.
- **Evenness is tension.** Perfectly even shapes (tritone, augmented, diminished) are maximally tense. The longer a shape stays even, the more it is pulled toward the nearest consonant triad, so the pattern deforming is heard as resolution.
- The angular centroid picks the root and register.
- `--geo-comma` adds a tiny Pythagorean detune along the fifths spiral.

### `chord`: diatonic grammar (`HypergraphComposer`)
- A key (`--harmony` major, minor or dorian; `--midi-tonic`) and its seven chords, each with a functional tension (I = rest … V/vii° = pull).
- **Mesh regularity → tension target**: a crystal rests on the tonic, chaos wants the dominant.
- The mesh's angular centroid chooses among the three closest chords, and the triangle count sets triad, 7th or 9th.
- A sudden drop in regularity (the crystal breaking up) triggers an early chord change.
- Chords are voice-led with the least motion.

### `node`: raw (`HypergraphVoicer.update_nodes`)
- One note per tracked vertex, with no music theory beyond a scale.
- **Height in the dish → pitch** (top is high), quantised to `--midi-scale` across 3 octaves.
- **Persistence → velocity.**
- H0 peaks play on one channel. H1 loops play a drone 17 semitones lower on the next channel.
- A node must survive 2 frames before it sounds, at most 3 new notes start per frame, and each layer has at most 10 voices.

**Which modes reach the built-in synth:** `loops` and `harmony` use keyed voices and play on both MIDI and the internal synth. `chord`, `geo` and `node` send MIDI only. The status line says so if you pick one of them with the synth on.

---

## 6. Water leads (`--dish-lead`, harmony mode)

Normally the composer listens to the dish. With water leads, the harmony also chooses **what the dish is driven with**. The dish's resonant modes sit at about 28–120 Hz, which is the bass register, so driving them both sounds the chord and forms it.

With the learner driving, the harmony **asks** rather than takes over (`HarmonyAsk`). It asks three things:

1. **Root**: which of the dish's measured modes the carrier should move to. That is the chord's root, chosen by the chord's pitch-class preference and avoiding the mode sounding now.
2. **Interval**: which mode to add beside the carrier. It is the pitch class the chord wants most, weighted by how strong a wave that mode makes. It prefers a mode above the carrier, never within a semitone of it (that would beat against the carrier and smear both), and stays within about an octave.
3. **Amount**: how much that note should perturb the wave. It comes from the chord's tension, 60% from the emotional arc and 40% from the chord's shape (maj = 0, dom7 = 0.85). It is eased over about 10 s and runs from 4% (below that the hold's own scatter hides it) up to the perturb %.

**The water sets the pace:**
- A new interval comes only after the dial has landed the last one.
- A new root comes only after the dial has landed **and** the dwell time has passed.
- `--dish-settle`, default 6 s, is a floor on harmonic rhythm. Water needs seconds to give up one standing wave and build the next.

**Water leads needs:**
- Music on and harmony mode;
- at least two known modes on the dish map;
- the manual Dial unchecked;
- Auto Scan off;
- the internal synth **not** playing into the water. The dial couldn't read one note under the music.

---

## 7. MIDI out (`HypergraphVoicer`)

- **Port**:
  - If the name matches a real output, such as a USB-MIDI box feeding a hardware synth, it connects **directly**.
  - Otherwise it publishes a virtual port, "cymAGIc Hypergraph", for GarageBand, Logic, Ableton or a soft synth to subscribe to.
  - Switching ports silences the old one first. Notes held on a dropped port would hang forever on hardware.
- **MPE + just intonation** (`--just`, on by default):
  - Every voice gets its own MIDI channel (2–16) with its own pitch bend. A synth in MPE mode then plays the whole chord, and fractional notes sound **5-limit just ratios**, for example a major third at 386.31 cents instead of 400. The pure intervals don't beat.
  - Channel 1 is left free.
  - `--bend-range` must match the synth (48 for Animoog Z).
- **Send MIDI off** silences only the port. The internal synth keeps playing the same voices.
- **Panic** sends all-notes-off on all 16 channels whatever Send says, because Send being off might be why a note is stuck.
- **Test chord**: C major (C4 E4 G4 C5) for 0.8 s, to prove the synth is listening without needing a good pattern.
- **Note log** (`--midi-log`, opt-in): a CSV of every note event with the mode in effect. It opens on the first note, so a silent run doesn't wipe the last log.

---

## 8. Controls at a glance

| In the window (MUSIC strip) | Command line | What it does |
|---|---|---|
| Music | `--music` | run any of the music at all (off by default in code) |
| Synth on | `--internal` | the built-in synth (off by default) |
| Synth output menu | `--ear-device` | Water (default) or a monitor output |
| Manual amplitude + Music amplitude | `--ear-volume` (0.25) | one level for every note, no tuning |
| perturb % | — | how much each note should move the pattern; the dial's target |
| Out | `--midi`, `--midi-port` | MIDI on, and where to |
| Mode | `--midi-mode` | loops / harmony / oscillators / geo / chord / node |
| BPM | `--bpm` (72) | master tempo |
| Scale, key | `--loop-scale`, `--harmony`, `--midi-tonic`, `--midi-scale` | the musical space |
| | `--harmony-drift`, `--harmony-novelty`, `--harmony-key-gravity`, `--plasticity`, `--codex` | how the harmony network behaves |
| | `--emotion`, `--emotion-blend`, `--emotion-secs` | the arc |
| | `--motif*` | the melody layer |
| | `--dish-lead`, `--dish-voices`, `--dish-settle` | water leads |
| | `--just`, `--bend-range` | MPE just intonation |

---

## 9. What is known and what isn't

- **Built and running:**
  - the drive's single limiter and click-free retuning;
  - the synth mixing into it;
  - per-note tuning through the dial;
  - all six composers;
  - MIDI and MPE out.
- **Measured on the rig and fixed in the code:**
  - the retune thump;
  - two streams overshooting to 1.13;
  - boundary flicker at 37 note-ons per second;
  - 658 of 670 note-ons being churn;
  - single dial readings landing useless levels.
- **Not established:**
  - whether a chord driven into the water superposes as cleanly as the idea says. Two modes' patterns adding in the dish is the physics expectation, not something the code checks;
  - whether a note tuned on one carrier means anything on another. That is why levels are cleared per carrier.
- **The harmony network has learned nothing.** It is there for restlessness, so a still pattern keeps developing. It is not there for intelligence. The intelligence part of the project is the learner and the physics readings, not the music.

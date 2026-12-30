# cymAGIc

Cymatic Analog Grounded Intelligence Computing

Recursive Self Improving Physics Neural Network with analog wave computation 

![A cymatic pattern in the dish](cymagic-dish-2-black.jpg)
physical cymatic created in fluid with machine learning - no pretraining 
---


##  Analog Grounded Intelligence - agi - machine learning, fluid dynamics, wave physics, analog computing

CymAGIc is a novel framework for an Analog Grounded Intelligence computer using cymatics - visible standing waves created in sound and liquid - as an organic physics based ai programming language, with natural wave interference as the computation processor, and a self observant closed feedback loop for recursive self improving physics machine learning, and an emergent imagination - cymAGInation - where thinking is not code in a human defined language, but a playground where thoughts and ideas can be analog and natural.


For modern computers to simulate fluid dynamics it took 72 hours, 96 processors, for 38 million equations solved every 5 millisecond, in one example. CymAGIc proposes to use fluid dynamics for emergent analog computation and intelligence, and to use analog wave interference to simulate a virtual super/quantum computer and neural network. 


(ai summary)

Today's AI learns from mountains of human-made data, on chips that simulate the world one number
at a time. cymAGIc goes the other way. Physics is the computer, physics is the teacher, and the
system improves itself against physical reality instead of against a dataset.

- **Self.** It runs its own experiments. It chooses a frequency and an amplitude, drives the dish,
  and looks at what the water did.
- **Unsupervised.** No labels, no recordings, no human telling it what's right. It never asks
  anyone to mark a picture.
- **Physics.** The known laws of Faraday waves are the teacher, and the water is the judge. The
  laws are Benjamin–Ursell (each mode is a pumped swing at half the drive), Kumar–Tuckerman
  (where patterns start, and at what wavelength), dispersion, and the dish's Bessel modes.
- **RSI (recursive self-improvement).** Every answer from the water makes its model of the water
  better, and that better model chooses the next experiment. What improves is the thing that runs
  the next cycle.

The loop:

```
        ┌──────────── propose a drive (frequency, amplitude, tones) ◀──────────┐
        ▼                                                                      │
   speaker ──▶ water ──▶ standing wave ──▶ camera ──▶ read it as physics       │
                                                      (topology, modes,        │
                                                       symmetry, its equation) │
                                                              │                │
                                                              ▼                │
                                           compare with the laws and with what │
                                           the dish did before; update the map ┘
```

> When the system writes the code that drives its own next state, that's cymAGIc.

## Why this is a different paradigm for AI and computing

**The medium computes.** A liquid driven by sound solves wave interference in real time. Every
point of the surface interacts with every other point at once, continuously, for the price of a
speaker. Waves meet, cancel and reinforce, so the physics does the operation. Silicon has to
simulate that, step by step. Here the computer's job shrinks to choosing the question and reading
the answer.

**The hard part is the learner, not the medium.** Any physical medium can compute (water, light,
sound, materials), but only inside a narrow, drifting operating regime. For a Faraday dish that
regime sits between faint rings and splashing chaos, and it moves with frequency, depth,
temperature and the transducer. A physical computer needs a learner that finds that edge from
what the medium itself shows and holds it there. That is what cymAGIc does first.

**Grounded learning can't fool itself.** A model graded by another model, or by its own past
data, can drift into a world that isn't there. Here imagination may propose, but physics verifies.
Memory is only a prior, and the dish always has the final say. Every reading must also beat chance
(scrambled twins of the same picture, random placements) before it counts.

**Learning that lives in the world.** There is no dataset, no training run and no frozen weights.
It learns while it runs, in bounded memory, on a medium that drifts under it, so it learns to
re-establish rather than to memorise. Yesterday's recording is of a dish that no longer exists.

**Small and readable.** It runs on a laptop with no GPU and no giant pretrained model; the
equations are the prior. Its answers are physics you can read: which Bessel modes, which symmetry,
which wavelength, and a codex of confirmed (frequency, amplitude, topology) triplets, not opaque
weights.

**Toward a grown language.** The longer direction is cymatics as a language that is grown, not
designed. Agents coordinate through the water by self-play. The dish's real noise, costs and
confusions are the pressures that shape the symbols, and the dish declares its own inventory of
forms.

## What it does today

This is an experimental system on one real rig. Some of it works well, some is half-built, and
it's honest about which is which.

- **Finds and holds the computing regime.** For each frequency, the amplitude learner finds where
  the water forms a defined, *still* standing wave. It reads the pattern's topology (persistent
  homology) and measures motion as a share of the pattern's own contrast. It keeps a map of the
  dish per frequency that every answer refines, with physical monotone rules: definition only
  rises with drive, and stillness, once formed, only falls. It judges each place by its worst
  recent outcome. It has found and held patterns from 45 to 90 Hz on the real dish.
- **Reads the water's equation from the camera, live.** `live_fit.py` finds the level points of
  the surface and reads the reflected streaks as flow lines. It then solves the Bessel/Helmholtz
  shapes and the symmetry, and redraws the result through the measured LED lamp. On real 30 and
  45 Hz patterns it places roughly half the level points, against a chance of a fifth or less.
- **Plays music into the water.** The internal synth drives the dish. The tuner sets each note's
  amplitude by frequency, so the music changes the pattern without destroying it.
- **Knows Faraday waves from edge ripples.** `faraday.py` separates the subharmonic Faraday
  pattern from the meniscus rings using dispersion and the silent dish.
- **Simulates the dish.** `cymatic_sim.py` renders Faraday physics through the rig's own measured
  lighting.

**The frontier (not done yet):**
- Reading the richest, fully formed patterns. These are dense caustics, not gentle slopes.
- The analysis growing its own structure (more modes, better optics) under the same "beat chance"
  test. This is the deepest recursive part.
- Feeding the read equation back into steering.
- The self-play language.

## Principles the code holds itself to

- **The cymatics is the teacher.** Never human labels, and never marks picked by eye.
- **No surrogate as judge, no replay buffer, no recordings.** The dish drifts, so learning stays
  live and on the water.
- **Learned, not hard-coded.** Behaviour should come from what the learner learns, not from
  fences and reflexes. A rule is a guess that fits one dish and fights the next.
- **The dish sets the cadence.** No fixed settle times. The water says when it has answered.
- **Laws, not numbers.** The same equations apply at every frequency; nothing is tuned to one.
- **Maximum detail and minimum motion.** Both together; neither may outrank the other.

## The rig

- A transducer (speaker) under a round dish of water about 70 mm across, driven through an
  amplifier from the computer's audio out.
- A camera straight above the dish (a Cam Link 4K capture card), lit by an LED ring lamp.
- macOS. The Python side runs on Python 3.11.

## What's in the repo

**The finder:** [`build/cymatic_resonance_finder_hypergraph.py`](build/cymatic_resonance_finder_hypergraph.py)
is the main program. It drives the dish, watches the pattern, learns the amplitude map, draws
the topology as a hypergraph, plays music into the water, and shows the vision's live read.

**Reading the water** (watch-only analysers the finder runs alongside):

| File | What it does |
|---|---|
| `live_fit.py` | The water's equation from each frame: level points, flow lines, Bessel/Helmholtz shapes, symmetry, redrawn through the measured lamp. How much of the water its daisies fill is the learner's definition |
| `faraday.py` | Faraday pattern versus edge-wave rings, from dispersion and the silent dish |
| `cymatic_sim.py` | Faraday-wave simulation of the dish under its measured LED ring |
| `surface.py` | Surface schlieren: a height map from the floor's printed lines |
| `modes.py`, `synthesis.py` | Bessel-mode and symmetry analysis, checked against scrambled twins |
| `kinds.py` | A census of the kinds of pattern the dish makes |
| `witness.py`, `wave_pnn.py`, `coupled.py` | Amplitude-equation models whose constants are learned live |
| `equation_finder.py`, `law_finder.py`, `symbolic_cymatics.py` | Symbolic-regression experiments |
| `symmetry.py` | How much of a mandala the pattern is: how well it repeats when turned by a petal, and when flipped |
| `phase_view.py` | The dish coloured by the moment of the cycle each spot lights up, and the Knots view |
| `relational_motion.py` | Movement measured against the pattern's own feature spacing |
| `light_equation.py` | The pattern you see as one smooth equation: the strongest few dozen of the dish's Bessel shapes, fitted to the camera's steady picture. It describes the light, not the water's height |

**The pattern as knots:** `knotwork.py` traces the bright threads and weaves them into closed loops, the
way Celtic knotwork is woven. `braid.py` keeps one braid alive while the water moves: the same ropes ride
along with it, and when the pattern changes, new strands weave in from the ones that are there and lost ones
come undone. It is woven only around holes the persistence barcode calls real. `sway.py` reads how the
threads move and light up while the wave rocks once. Where the ropes run comes from the water. Which goes over
and which goes under is the weaving rule, except where `updown.py` can read it from the water's own up and
down (one frozen moment of the swing).
`live_weaver.py` shows either one live in a browser, and works out the light equation beside it. It reads the
dish from a small camera server (`/state`, `/photo.png`, `/frame.jpg`) that isn't in this repo.
`knot_panel.py` puts the same braid in the finder's Knots view, with a smooth window of its own on a Mac
(`knot_window.swift`, `knot_window.html`; it needs Apple's compiler). There the weaving rule decides over and under.

**Neural-operator experiments (watch only, they never steer the dish):** `water_operator.py` is a Fourier
Neural Operator that draws the water a few seconds ahead, and `water_learner.py` is one that keeps learning
from each new recording. So far neither reliably beats "nothing will change". Results so far are in
[RELATIONAL-LEARNING.md](RELATIONAL-LEARNING.md); they need `neuralop-requirements.txt`.

**The learner and the sound:** `nudge_controller.py` (the dish map and the amplitude learner),
`second_tone.py`, `threshold_sweep.py`, `organisation.py`, `slime_mold.py`.

**Bits and words through the dish (early experiments):** `bit_tuner.py`, `dish_word.py`,
`dish_time.py`, `opmap_alphabet.py`.

**Plumbing:**
- `audio_pump.py`: the drive tone's own process. The finder works its audio out half a second ahead
  and hands it over, so its heavy work can never make the speaker pop.
- `live.py`: live reload. Saving an analyser updates the running finder in about a second, with
  its state kept.
- `rig_control.py`, `rig.py`: a localhost-only remote control (state, find, stop, snapshot). Its
  token is in `~/.cymagic/control.json`, readable only by you.
- `harness/`: offline tests and headless runs of the real loop. Some read rig snapshots from
  `runs/`, which isn't included.

**Earlier pieces:** `Sources/`, `Package.swift` and `DESIGN.md` are the first version, a Swift
macOS app that turns the dish's pattern into MIDI. The `*.html` files are browser toys (the
Cymatic Lock Toy, glide-to-tone, standing tone) and the project page.

## Running it

```bash
pip install -r requirements.txt
python3.11 build/cymatic_resonance_finder_hypergraph.py --freq 30
```

`--help` lists every option. The finder keeps its preferences, logs and maps in `~/Downloads`.
macOS asks for camera access on first run.

## License

MIT. See [LICENSE](LICENSE). cymAGIc is a [GalaxyFrog](https://galaxyfrog.org) research project.

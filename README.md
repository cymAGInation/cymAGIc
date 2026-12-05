# cymAGIc

A dish of water, a speaker under it, a camera over it, and a computer that learns the water.

The goal is self-unsupervised physics RSI analysing cymatics mathematically. The dish's own
physics is the teacher. There are no labels, no recordings to train on and no pretrained
vision models. Everything here learns from the live water, while it runs.

**Status: experimental, and not perfect.** It runs on one rig. Some parts work well; some
are half-built; a few were tried and left in for the record. Expect rough edges.

![The dish rebuilt from logged barcodes](barcode_reconstruction.gif)

## The rig

- A transducer (speaker) under a round dish of water (about 70 mm across), driven through an
  amplifier from the computer's audio out.
- A camera straight above the dish (a Cam Link 4K capture card), lit by an LED ring lamp.
- macOS. The Python side runs on Python 3.11.

## What's here

**The finder** — [`build/cymatic_resonance_finder_hypergraph.py`](build/cymatic_resonance_finder_hypergraph.py)

The main program. It drives the dish at a frequency, watches the pattern through the camera,
and tunes the amplitude per frequency to find a still, formed standing wave and hold it.
The pattern is read as topology (persistent homology with GUDHI) and drawn as a hypergraph.
The amplitude learner keeps a map of the dish per frequency and judges each place by its
worst recent outcome. It can also play music into the water through its own synth.

**Reading the water** (watch-only analysers the finder runs alongside)

| File | What it does |
|---|---|
| `faraday.py` | Faraday-wave physics: how much of the wave energy is the Faraday pattern versus edge-wave rings, from dispersion and the silent dish |
| `live_fit.py` | Reads the water's equation from each camera frame: level points ("daisies"), streaks as flow lines, Bessel/Helmholtz shapes, symmetry, redrawn through the measured LED ring |
| `cymatic_sim.py` | A Faraday-wave simulation of the dish lit by the measured LED ring |
| `surface.py` | Surface schlieren: the floor's printed lines against the silent dish give a height map |
| `modes.py`, `synthesis.py` | Bessel-mode and symmetry analysis of a pattern |
| `kinds.py` | A census of the pattern kinds the dish makes |
| `witness.py`, `wave_pnn.py`, `coupled.py` | Amplitude-equation models whose constants are learned live |
| `equation_finder.py`, `law_finder.py`, `symbolic_cymatics.py` | Symbolic regression experiments |

**Plumbing**

- `live.py`: live reload. Saving an analyser updates a running finder in about a second, with its state kept.
- `rig_control.py`, `rig.py`: a localhost-only remote control for a running finder (state, find, stop, snapshot). The token is written to `~/.cymagic/control.json`, readable only by you.
- `nudge_controller.py`, `second_tone.py`, `threshold_sweep.py`, `organisation.py` and others: learner and tone pieces the finder imports.
- `harness/`: offline tests and headless runs of the real loop. Some read rig snapshots from `runs/`, which isn't included.

**Older pieces**

- `Sources/`, `Package.swift`, `DESIGN.md`: the first version, a Swift macOS app that turns the dish's pattern into MIDI.
- `*.html`: small browser toys (the Cymatic Lock Toy, glide-to-tone, a standing-tone page) and a project page.

## Running it

```bash
pip install -r requirements.txt
python3.11 build/cymatic_resonance_finder_hypergraph.py --freq 30
```

`--help` lists every option. The finder writes its preferences, logs and maps to
`~/Downloads`. macOS asks for camera access on first run.

## License

MIT. See [LICENSE](LICENSE).

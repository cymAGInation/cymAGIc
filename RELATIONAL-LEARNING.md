# Movement relative to the water's own visible structure

The finder now has a **Relations** readout and **Record relations** checkbox.
The observer starts on the next normal finder launch. It runs on its own
thread, keeps only the newest pending camera crop, and has no actuator calls.
The existing drive controller and its physics/topology checks are unchanged.

## What the numbers mean

Features are matched between observed camera pictures using sign-insensitive
local texture. Forward/backward tracking rejects uncertain identities. The
length unit is the spacing between tracked visual features in that picture.

- **Neighbour motion**: change in the vector between neighbouring features,
  divided by their separation. Whole-pattern translation can have travel
  without this internal deformation. Rotation changes neighbour vectors.
- **Stretch**: fractional change in neighbour distance. Rigid translation and
  rotation do not produce stretch.
- **Turn**: median signed change in neighbour-vector angle.
- **Travel**: tracked displacement divided by each feature's neighbour spacing.
  It is reported over the actual observed interval, rather than assumed FPS.
- The JSON also contains coherent travel, neighbour retention, accepted-track
  fraction, contrast, and sampled-image recurrence similarity/lag.

These are visual feature relationships, not measured material-particle
trajectories, surface height, energy, or an intrinsic amplitude. The observer
does not call a flat image "zero motion" when it cannot identify features.
Reflections, occlusion, phase changes, exposure, and aliasing can still produce
misleading observations. A repeated image is not proof that the water is still.
The existing phase verdict is included as context, not relabelled as truth.

## Learning from consequences

The lightweight online predictor receives previous relational measurements,
frequency, commanded amplitude/change, and elapsed time. It predicts the next
measurement, records its error against persistence, and only then learns.
"Prediction skill" is this prequential comparison, not independent validation.
No prediction is substituted for the observation it is graded against.

The digital amplitude is recorded as an intervention through the current
hardware. It never defines the target state or a good/bad pattern label.
Mixed-tone intervals are observed but excluded from this single-drive learner.
View changes and timing gaps break temporal pairs.

## Recording and automatic visual training

With **Record relations** checked, the finder saves at most one valid window
per second into `runs/relations/<session>/`. Each window has four prior image
crops, their timestamps and frequency/command histories, the next intervention
context, previous measurements, and the next independently measured target.
The newest input image must precede the target timestamp.

Recording is bounded to about 1 GB across archived image-window files. It
stops collecting when the budget is reached, and the readout then says NOT
RECORDING; it does not delete old sessions. Windows of silent water are left
out: on 2026-12-27 they filled the first 256 MB in one afternoon.
Pending records and the online model are checkpointed every 30 seconds and on
normal close. A disk error disables recording without stopping the finder.

After the finder exits, a low-priority CPU trainer checks whether there are at
least **64 valid windows in three separate recording groups**. Small/unchanged
datasets are skipped before loading Torch. ResNet training uses two CPU
threads, a frozen pretrained ResNet-18 image encoder, and a small GRU/head that
combines four visual embeddings with frequency, command, and timing history.
The main finder imports neither the ResNet nor Torch for this observer.

Splits are by entire recording group. Re-exporting one saved clip does not
make it a new independent group. Validation selects the training epoch; the
test group is evaluated after selection. If no trained epoch beats validation
persistence, the baseline is retained explicitly.

Results are in `runs/relations_models/`: `training.log`, `status.json` for
collection/budget status, and `latest.json` pointing at an immutable candidate
directory containing `candidate.pt` and `report.json`. Five automatic candidate
checkpoints are preserved before further automatic training pauses. There is
no automatic deployment into the drive controller.

The official ResNet-18 weights are pre-fetched and checksum-checked locally.
Training normally needs no network. To train manually:

```sh
python3 relational_resnet.py --data runs/relations --out runs/relations_models
```

The teacher is an optical-tracking estimator with assumptions, so this task
learns to predict its measurements. Cross-session/hardware tests and human
review remain necessary before treating the representation as physical truth.

## Verification and checkpoints

- Pre-change source checkpoint: `afa3774`.
- First relational observer integration: `16156fe`.
- `python3 harness/relational_motion_test.py`: transformations, uncertainty,
  prediction-before-update, bounded records, temporal leakage and group splits.
- `python3 harness/relations_run_test.py 12`: real finder loop with fake devices.
- `python3 harness/relational_replay.py --out report.json`: saved timestamped
  camera clips; optional `--record DIR` creates grouped training records.

Initial saved-clip replay took approximately 4 ms per observation. The online
predictor did not beat persistence. A 45-window temporal ResNet trial (below
the production collection minimum) used about 600 MB peak process memory and
selected epoch zero: no validation improvement. Those are pipeline checks,
not evidence that generalised physical understanding has been learned.

## The neural operator (2026-12-28)

`water_operator.py` trains a Fourier Neural Operator (the `neuraloperator`
package) on the same recordings to draw the pattern 2 to 8 seconds ahead, and
grades it on frequencies it has never seen against guesses that need no
learning. It has its own Python, `~/cymAGInation/.venv-neuralop`, set up from
`neuralop-requirements.txt`; the finder's Python is untouched.

```sh
~/cymAGInation/.venv-neuralop/bin/python water_operator.py
```

First result: not ready, it beat the simple guesses on 0 of 4 frequencies, so
nothing in the finder uses it. With five more frequencies the same day it stopped
failing badly on hidden ones but only drew level with "it will look the same",
still 0 wins of 5. Run it again when there are recordings at more
frequencies; it says READY only for what it has earned. The report is
`runs/operator_models/report.json`.

### The one that keeps learning (`water_learner.py`, 2026-12-28)

```sh
~/cymAGInation/.venv-neuralop/bin/python water_learner.py          # learn from what is new
~/cymAGInation/.venv-neuralop/bin/python water_learner.py --stay   # stay, and learn after every play
```

Every play of a frequency is first an exam, then a lesson. Two thirds of each
lesson is old plays, and a lesson that makes it worse at what it knew is thrown
away. Besides the pictures it is told the volume, the phase angle (the past
pictures are sorted by it) and how many waves fit across the dish. That last number
stands for the frequency and the dish's size together.

Result over 23 plays, 10 of them at frequencies new to it, against the best of two
simple guesses (same phase angle; a straight-line blend of the same pictures):

- It gets better as it goes: behind by up to 0.02 on the first five new frequencies,
  then level on three and ahead on two (32.1 Hz by 0.018, 30.7 Hz by 0.007).
  A second start (other random weights) gave the same shape: ahead on the same two,
  up to 0.008 behind on the other three.
- That is not a clear win, so it is not trusted and nothing in the finder uses it.
- Leaving out the waves-across number changed nothing. One dish cannot teach it
  size: that needs recordings from a second one.
- Practice on `cymatic_sim.py` was left out. The first try (163 runs) used the
  simulator's own 40 mm dish, half the real one's width, and at the real width the
  waves had not grown yet. Grown, they still look like scattered dots, not lace.

"""Observed movement in units of the picture's own feature relationships.

This is an experimental observer, not a physical displacement/energy meter.
It tracks sign-insensitive local texture, checks tracks forwards/backwards,
and expresses travel and neighbour deformation relative to feature spacing.
Camera sampling can hide motion: no reading here proves stillness.

A small online predictor is scored BEFORE it learns each new observation.
Optional bounded recordings support a separate temporal ResNet-18 learner.
No actuator, camera, audio, Torch, or network APIs are used in this module.
"""
from collections import deque
from pathlib import Path
import json
import math
import os
import time
import threading
import uuid

import cv2
import numpy as np

METRICS = ("relative_motion", "stretch", "turn", "travel", "coherent_travel", "neighbor_retention")
SCHEMA = 1
# The recorder's room. On 2026-12-27 the first 256 MB filled in one afternoon,
# 7,573 of its 8,587 windows of silent water, and nothing was recorded after
# that. Windows with no sound in them are now left out, and there is more room.
ARCHIVE_BYTES = 1024 * 1024 * 1024
SOUNDING = .01     # command amplitude: below this the dish is silent


def relationships(before, after):
    """Same feature identities at two times; length unit is their own spacing.

    relative_motion includes coherent rotation; stretch excludes rigid
    rotation/translation. turn is median signed edge rotation in radians.
    These are visual feature relationships, not a material-particle trace.
    """
    a, b = np.asarray(before, float), np.asarray(after, float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 2 or len(a) < 6:
        raise ValueError("Need six or more matched 2D features")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Features must be finite")
    distances = np.linalg.norm(a[:, None] - a[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    spacing = distances.min(axis=1)
    if np.any(spacing < 1e-6):
        raise ValueError("Coincident features have no usable spacing")
    neighbors = np.argsort(distances, axis=1)[:, :3]
    i = np.repeat(np.arange(len(a)), 3)
    j = neighbors.ravel()
    va, vb = a[j] - a[i], b[j] - b[i]
    lengths = np.linalg.norm(va, axis=1)
    moved_lengths = np.linalg.norm(vb, axis=1)
    u = b - a
    edge_motion = np.linalg.norm(u[j] - u[i], axis=1) / lengths
    angles = np.arctan2(va[:, 0] * vb[:, 1] - va[:, 1] * vb[:, 0], (va * vb).sum(axis=1))
    new_distances = np.linalg.norm(b[:, None] - b[None, :], axis=2)
    np.fill_diagonal(new_distances, np.inf)
    # A tolerance avoids inventing topology changes from tied neighbours.
    radius = np.sort(new_distances, axis=1)[:, 2] * 1.15
    retained = new_distances[i, j] <= radius[i]
    mean_travel = float(np.linalg.norm(u, axis=1).mean())
    return dict(relative_motion=float(np.median(edge_motion)),
                stretch=float(np.median(np.abs(moved_lengths / lengths - 1))),
                turn=float(np.median(angles)),
                travel=float(np.median(np.linalg.norm(u, axis=1) / spacing)),
                coherent_travel=float(np.linalg.norm(np.median(u, axis=0)) / np.median(spacing)),
                translation_coherence=(float(np.linalg.norm(u.mean(axis=0))) / mean_travel
                                       if mean_travel > .01 * np.median(spacing) else None),
                neighbor_retention=float(retained.mean()),
                spacing_px=float(np.median(spacing)), tracks=len(a))


def texture_image(gray, size=128):
    """A sign-insensitive texture view; brightness gain is normalised per look.

    Contrast itself is returned separately. This suppresses global strobe
    polarity/gain changes; it cannot remove all phase changes or reflections.
    """
    g = cv2.resize(np.asarray(gray, np.float32), (size, size), interpolation=cv2.INTER_AREA)
    yy, xx = np.ogrid[:size, :size]
    mask = (xx - (size - 1) / 2) ** 2 + (yy - (size - 1) / 2) ** 2 < (.42 * size) ** 2
    hp = g - cv2.GaussianBlur(g, (0, 0), 3)
    texture = cv2.GaussianBlur(np.abs(hp), (0, 0), .8)
    contrast = float(np.percentile(texture[mask], 90))
    scale = max(contrast, 1e-6)
    image = np.clip(texture * (180 / scale), 0, 255).astype(np.uint8)
    image[~mask] = 0
    return image, mask.astype(np.uint8) * 255, contrast


def track_pair(previous, current, mask):
    points = cv2.goodFeaturesToTrack(previous, maxCorners=72, qualityLevel=.08,
                                    minDistance=7, mask=mask, blockSize=5)
    if points is None or len(points) < 8:
        return None, "too few distinct features"
    options = dict(winSize=(19, 19), maxLevel=2,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, .02))
    forward, ok, error = cv2.calcOpticalFlowPyrLK(previous, current, points, None, **options)
    if forward is None:
        return None, "tracking unavailable"
    backward, back_ok, _ = cv2.calcOpticalFlowPyrLK(current, previous, forward, None, **options)
    if backward is None:
        return None, "tracking unavailable"
    a, b = points[:, 0], forward[:, 0]
    inside = np.logical_and.reduce((b[:, 0] >= 0, b[:, 1] >= 0,
                                    b[:, 0] < current.shape[1], b[:, 1] < current.shape[0]))
    keep = (ok.ravel() > 0) & (back_ok.ravel() > 0) & inside
    keep &= np.linalg.norm(backward[:, 0] - a, axis=1) < 1.0
    keep &= error.ravel() < 35
    index = np.rint(np.clip(b, 0, np.array(current.shape[::-1]) - 1)).astype(int)
    keep &= mask[index[:, 1], index[:, 0]] > 0
    fraction = float(keep.mean())
    if keep.sum() < 8 or fraction < .6:
        return None, "feature identities uncertain"
    result = relationships(a[keep], b[keep])
    result["tracked_fraction"] = fraction
    return result, None


def action_context(f0, a0, f1, a1, dt):
    """Commands describe the intervention, not an intrinsic state coordinate."""
    return np.array([math.log1p(max(f0, 0)) / 6, math.log1p(max(f1, 0)) / 6,
                     a0, a1, a1 - a0, min(dt, 2) / 2], dtype=float)


class ResponseLearner:
    """Bounded RLS predictor; prequential error is not held-out-session proof."""
    def __init__(self):
        self.W = np.zeros((len(METRICS), 2 * len(METRICS) + 1))
        self.P = np.eye(self.W.shape[1]) * .5
        self.n = 0
        self.error = self.baseline = None

    def observe(self, previous, context, target):
        x = np.r_[previous, context, 1.0]
        prediction = previous + self.W @ x
        # Bound only the learner's features/errors, never the displayed measures.
        error = float(np.mean((prediction - target) ** 2))
        baseline = float(np.mean((previous - target) ** 2))
        self.error = error if self.error is None else .98 * self.error + .02 * error
        self.baseline = baseline if self.baseline is None else .98 * self.baseline + .02 * baseline
        px = self.P @ x
        gain = px / (1.0 + x @ px)
        self.W += np.outer(np.clip(target - prediction, -3, 3), gain)
        self.P -= np.outer(gain, px)
        self.P = (self.P + self.P.T) / 2
        self.n += 1
        return prediction

    def summary(self):
        skill = None if self.n < 30 or not self.baseline or self.baseline < 1e-8 else 1 - self.error / self.baseline
        return {"samples": self.n, "prequential_skill": skill,
                "error": self.error, "persistence_error": self.baseline}


class SessionArchive:
    """Bounded source-image windows and measured targets, separated by run.

    A run is the unit for future train/validation/test splits. No class labels
    or predictions are substituted for measured targets. Full disks disable
    recording without interrupting the observer or finder.
    """
    def __init__(self, root, max_bytes=ARCHIVE_BYTES):
        self.root = Path(root)
        self.max_bytes = max_bytes
        self.session = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
        self.source_group = self.session
        self.folder = self.root / self.session
        self.pending = []
        self.chunk = 0
        self.saved = 0
        self.disabled = None
        self.last_saved = -float("inf")
        self.bytes = None

    def add(self, frames, context, previous, target, t, segment, times=None, drives=None):
        if self.disabled or t - self.last_saved < 1:
            return
        if self.bytes is None:
            self.root.mkdir(parents=True, exist_ok=True)
            self.bytes = sum(p.stat().st_size for p in self.root.rglob("*.npz"))
        # Conservative raw-size budget; compressed archives are smaller.
        item_bytes = frames.nbytes + 2048
        if self.bytes + sum(x[0].nbytes + 2048 for x in self.pending) + item_bytes > self.max_bytes:
            self.disabled = "recording budget reached"
            self.flush()
            return
        self.pending.append((frames.copy(), context.copy(), previous.copy(), target.copy(), t, segment,
                             np.asarray(times if times is not None else np.zeros(4), float),
                             np.asarray(drives if drives is not None else np.zeros((4, 2)), float)))
        self.last_saved = t
        if len(self.pending) >= 16:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            path = self.folder / f"{self.chunk:05d}.npz"
            temp = path.with_suffix(".tmp")
            rows = self.pending
            with temp.open("wb") as stream:
                np.savez_compressed(stream, schema=np.array(SCHEMA), metrics=np.array(METRICS),
                                    source_group=np.array(self.source_group),
                                    frames=np.stack([x[0] for x in rows]),
                                    context=np.stack([x[1] for x in rows]),
                                    previous=np.stack([x[2] for x in rows]),
                                    target=np.stack([x[3] for x in rows]),
                                    t=np.array([x[4] for x in rows]), segment=np.array([x[5] for x in rows]),
                                    frame_times=np.stack([x[6] for x in rows]),
                                    frame_drives=np.stack([x[7] for x in rows]))
            os.replace(temp, path)
            self.bytes = (self.bytes or 0) + path.stat().st_size
            self.saved += len(rows)
            self.pending = []
            self.chunk += 1
        except OSError as error:
            self.disabled = f"recording unavailable: {error}"
            self.pending = []

    def checkpoint(self, learner):
        self.flush()
        if not self.folder.exists():
            return
        try:
            path = self.folder / "online-model.json"
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps({"schema": SCHEMA, "metrics": METRICS,
                                        "weights": learner.W.tolist(), **learner.summary()}, allow_nan=False))
            os.replace(temp, path)
        except (OSError, ValueError) as error:
            self.disabled = f"checkpoint unavailable: {error}"


class RelationalObserver:
    def __init__(self, archive_root=None):
        self.previous_image = None
        self.previous_t = None
        self.previous_drive = None
        self.previous_vector = None
        self.frames = deque(maxlen=4)
        self.frame_times = deque(maxlen=4)
        self.frame_drives = deque(maxlen=4)
        self.history = deque(maxlen=48)
        self.context = None
        self.segment = 0
        self.learner = ResponseLearner()
        self.archive = SessionArchive(archive_root) if archive_root else None
        self.latest = None
        self._checkpoint_t = None

    def update(self, gray, freq, amplitude, t, view=None, mixed=False, record=True, phase=None):
        t, freq, amplitude = float(t), float(freq), float(amplitude)
        if not all(map(math.isfinite, (t, freq, amplitude))):
            return self.latest
        if self.previous_t is not None and 0 <= t - self.previous_t < .12:
            return self.latest
        image, mask, contrast = texture_image(gray)
        raw = cv2.resize(np.asarray(gray, np.uint8), (128, 128), interpolation=cv2.INTER_AREA)
        key = (tuple(view) if view is not None else None, np.shape(gray), bool(mixed))
        dt = None if self.previous_t is None else t - self.previous_t
        if key != self.context or dt is None or not .02 < dt <= 1.0:
            self.previous_image = self.previous_vector = self.previous_drive = None
            self.frames.clear()
            self.frame_times.clear()
            self.frame_drives.clear()
            self.history.clear()
            self.segment += 1
            self.context = key
            dt = None
        previous_image = self.previous_image
        self.previous_image, self.previous_t = image, t
        previous_drive, self.previous_drive = self.previous_drive, (freq, amplitude)
        result = dict(valid=False, reason="collecting a second look", t=t, frequency_hz=freq,
                      command_amplitude=amplitude, interval_s=dt, contrast=contrast,
                      phase_verdict=phase, mixed=bool(mixed), segment=self.segment)
        if previous_image is not None:
            if contrast < 1.5:
                result["reason"] = "not enough visible texture"
            else:
                measured, reason = track_pair(previous_image, image, mask)
                if measured is not None:
                    result.update(measured, valid=True, reason=None)
                else:
                    result["reason"] = reason
        # Image recurrence is explicitly a sampled-image comparison, not wave speed.
        inside = mask > 0
        z = image[inside].astype(float)
        z -= z.mean()
        norm = float(np.linalg.norm(z))
        recurrence = []
        if norm > 1e-6:
            z /= norm
            for old_t, old_f, old_z in self.history:
                if .8 <= t - old_t <= 8 and abs(old_f - freq) <= .05:
                    recurrence.append((float(z @ old_z), t - old_t))
            self.history.append((t, freq, z))
        if recurrence:
            similarity, lag = max(recurrence)
            result.update(recurrence_similarity=similarity, recurrence_lag_s=lag)
        if dt:
            # If drive and half-drive advance almost identically, this sampling
            # interval cannot distinguish them. Other aliasing remains possible.
            separation = abs((freq * dt / 2 + .5) % 1 - .5)
            result["drive_half_alias_ambiguous"] = separation < .1
        if result["valid"] and not mixed:
            vector = np.array([result[k] for k in METRICS])
            old_vector = self.previous_vector
            if old_vector is not None and previous_drive is not None:
                f0, a0 = previous_drive
                context = action_context(f0, a0, freq, amplitude, dt)
                # Clip the prediction task to keep isolated failed tracks from
                # destabilising the predictor; displayed raw measures stay raw.
                target = np.clip(vector, -3, 3)
                previous = np.clip(old_vector, -3, 3)
                self.learner.observe(previous, context, target)
                # Kept from the first look with sound to the last, so the water
                # rising and dying away is in; silent water has nothing to learn.
                sounding = max([amplitude] + [a for _, a in self.frame_drives]) > SOUNDING
                if record and sounding and self.archive and len(self.frames) == 4:
                    try:
                        self.archive.add(np.stack(self.frames), context, old_vector, vector, t, self.segment,
                                         times=np.array(self.frame_times), drives=np.array(self.frame_drives))
                    except OSError as error:
                        self.archive.disabled = str(error)
            self.previous_vector = vector
        else:
            self.previous_vector = None
        self.frames.append(raw)
        self.frame_times.append(t)
        self.frame_drives.append((freq, amplitude))
        result["learning"] = self.learner.summary()
        if self.archive:
            if self._checkpoint_t is None:
                self._checkpoint_t = t
            if t - self._checkpoint_t >= 30 or (not record and self.archive.pending):
                self.archive.checkpoint(self.learner)
                self._checkpoint_t = t
            result["recording"] = {"saved": self.archive.saved, "pending": len(self.archive.pending),
                                   "status": self.archive.disabled or ("recording" if record else "paused"),
                                   "session": self.archive.session}
        self.latest = result
        return result

    def status(self):
        text = self._reading()
        if self.archive and self.archive.disabled:
            text += " | NOT RECORDING: " + self.archive.disabled
        return text

    def _reading(self):
        s = self.latest
        if s is None:
            return "Relations: waiting for camera"
        if not s["valid"]:
            return "Relations: " + s["reason"] + " (motion unresolved)"
        skill = s["learning"]["prequential_skill"]
        learned = f" | prediction skill {skill:+.2f}" if skill is not None else f" | learning {self.learner.n} pairs"
        return (f"Relations: neighbour motion {s['relative_motion']:.3f} of own spacing"
                f" | stretch {100*s['stretch']:.1f}% | turn {math.degrees(s['turn']):+.1f}°"
                f" | travel {s['travel']:.3f} spacings / {s['interval_s']:.2f}s"
                + learned + (" | sampled motion; aliasing unresolved" if s.get("drive_half_alias_ambiguous") else " | sampled motion"))

    def close(self):
        if self.archive:
            self.archive.checkpoint(self.learner)


class Background:
    """Newest-frame-only observer; never block the camera/audio loop."""
    def __init__(self, archive_root=None, train_between_runs=False):
        self.observer = RelationalObserver(archive_root)
        self.train_between_runs = train_between_runs
        self.pending = deque(maxlen=1)
        self.wake = threading.Event()
        self.stopped = threading.Event()
        self.latest = None
        self._status = "Relations: waiting for camera"
        self.thread = threading.Thread(target=self._run, daemon=True, name="cymatic-relations")
        self.thread.start()

    def update(self, gray, *args, **kwargs):
        if not self.stopped.is_set():
            self.pending.append((np.asarray(gray).copy(), args, kwargs))
            self.wake.set()

    def _run(self):
        try:
            while not self.stopped.is_set():
                self.wake.wait(1)
                self.wake.clear()
                while self.pending and not self.stopped.is_set():
                    image, args, kwargs = self.pending.popleft()
                    try:
                        self.latest = self.observer.update(image, *args, **kwargs)
                        self._status = self.observer.status()
                    except Exception as error:
                        self.latest = None
                        self._status = f"Relations unavailable: {error}"
        finally:
            self.observer.close()

    def status(self):
        return self._status

    def close(self):
        self.stopped.set()
        self.wake.set()
        self.thread.join(timeout=3)
        if self.train_between_runs and not self.thread.is_alive() and self.observer.archive:
            try:
                self._schedule_training()
            except OSError as error:
                # A full disk or unavailable interpreter must not interrupt
                # the finder's remaining audio/camera cleanup.
                print(f"  [RELATIONS] Background training unavailable: {error}")

    def _schedule_training(self):
        archive = self.observer.archive
        if archive.saved:
            import subprocess
            import sys
            root = Path(__file__).resolve().parent
            out = root / "runs/relations_models"
            out.mkdir(parents=True, exist_ok=True)
            # The trainer waits for this finder process to exit; it checks
            # minimum data and unchanged datasets before importing Torch.
            with (out / "training.log").open("ab") as log:
                subprocess.Popen([sys.executable, str(root / "relational_resnet.py"),
                                  "--data", str(archive.root), "--out", str(out), "--auto",
                                  "--after-pid", str(os.getpid())],
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                 start_new_session=True)

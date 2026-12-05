"""One added sine, with carrier-only checks between trials.

No fitted collapse detector: the operator holds or stops the ramp. Elapsed time advances the sweep independently of carrier answers. This module never files mixed
responses in the resonance map.
"""
import json
import math


class SecondTone:
    def __init__(self, set_note, log_path=None):
        self.set_note = set_note
        self.log_path = log_path    # one JSON line per reading, kept across runs
        self.phase = "OFF"
        self.status = "Second tone off"
        self.level = 0.0
        self.samples = []
        self.reference = None
        self.reading = {}

    @property
    def active(self):
        # READY means the check passed: the carrier goes back to its normal lock,
        # and the synth and dial work again.
        return self.phase not in ("OFF", "READY")

    def start(self, controller, frequency, ceiling, now, seconds_to_limit=30.0):
        if not (math.isfinite(frequency) and 0.1 <= frequency <= 20000
                and math.isfinite(ceiling) and 0 < ceiling <= 0.85
                and math.isfinite(seconds_to_limit) and seconds_to_limit > 0):
            self.status = "Use 0.1–20000 Hz and a positive amplitude limit (up to 0.85), and positive sweep seconds"
            return
        lock = getattr(controller, "_fixed_lock", None)
        if self.phase not in ("OFF", "READY") or not lock or not lock["locked"]:
            self.status = "First lock the carrier; Stop and finish its check before another tone"
            return
        self.frequency, self.ceiling = frequency, ceiling
        self.seconds_to_limit = seconds_to_limit
        self.carrier_freq = controller.freq
        self.carrier_amp = self.original_amp = controller.current_amp
        self.reference = None
        self.baselines = []
        self.samples = []
        self.corrections = self.good = self.bad = 0
        self.level = 0.0
        self.set_note(None, 0.0)
        self.phase = "BASE"
        self.since = now
        self.discard = True
        self.status = "Reading locked carrier alone; second tone silent"

    def tick(self, now):
        """Advance by elapsed time, not frame count or completed answers."""
        if self.phase != "RAMP":
            return
        progress = min(1.0, max(0.0, (now - self.ramp_started) / self.seconds_to_limit))
        start = min(0.0005, self.ceiling)
        self.level = start * (self.ceiling / start) ** progress
        if progress >= 1.0:
            self.level = self.ceiling
            self.phase = "HOLD"
            self.held_since = now
        self.set_note(self.frequency, self.level)
        self.status = (f"{self.phase}: {self.frequency:g} Hz at {self.level:.4f} / {self.ceiling:g}; "
                       f"sweep {progress:.0%}. Hold to watch it settle; Stop to check carrier.")

    def hold(self, now):
        if self.phase == "RAMP":
            self.phase = "HOLD"
            self.held_since = now
            self.status = f"Holding {self.frequency:g} Hz at {self.level:.4f}; watching response. Stop to check carrier."

    def observe(self, now):
        """Log fresh topology against the frozen reference, before the next command.

        These are camera observations and commanded levels, not synchronized
        measurements of rendered audio or proof of a settled response.
        """
        if self.phase not in ("RAMP", "HOLD"):
            return
        row = dict(self.reading, time=now, phase=self.phase,
                   sample_kind="topology_frame", transient=self.phase == "RAMP",
                   hold_seconds=max(0.0, now - self.held_since) if self.phase == "HOLD" else 0.0,
                   carrier_hz=self.carrier_freq, carrier_amp=self.carrier_amp,
                   tone_hz=self.frequency, tone_amp_command=self.level)
        self._record(row)

    def _record(self, row):
        if self.reference:
            row["motion_change"] = row["motion"] - self.reference["motion"] if "motion" in row else None
            row["node_count_change"] = len(row.get("nodes", [])) - len(self.reference.get("nodes", []))
            # Descriptive distances only: neither is a collapse verdict.
            difference = 0.0
            for dimension in (0, 1):
                def lengths(reading):
                    return sorted((bar[2] - bar[1] for bar in reading.get("barcode", [])
                                   if bar[0] == dimension and bar[1] is not None and bar[2] is not None),
                                  reverse=True)
                a, b = lengths(row), lengths(self.reference)
                size = max(len(a), len(b), 1)
                a += [0.0] * (size - len(a))
                b += [0.0] * (size - len(b))
                difference += sum(abs(x - y) for x, y in zip(a, b)) / size
            row["barcode_length_difference"] = difference
            original = {n[0]: n[1:] for n in self.reference.get("nodes", [])}
            displacements = [math.hypot(n[1] - original[n[0]][0], n[2] - original[n[0]][1])
                             for n in row.get("nodes", []) if n[0] in original]
            row["matched_node_displacement"] = (sum(displacements) / len(displacements)
                                                 if displacements else None)
        self.samples.append(row)
        self.samples = self.samples[-1000:]
        # The data goes to the file: printing full barcodes and nodes every
        # topology reading would slow the camera loop. A bad value skips one row.
        if self.log_path:
            try:
                line = json.dumps(row, allow_nan=False)
                with open(self.log_path, "a") as f:
                    f.write(line + "\n")
            except (OSError, ValueError, TypeError) as e:
                print(f"[SECOND TONE] row not saved: {e}")
        if row.get("sample_kind") == "completed_answer_window":
            print(f"[SECOND TONE] {row.get('phase')} {row.get('tone_hz'):g} Hz at {self.level:.4f}: "
                  f"def {row.get('definition'):.2f} still {row.get('stillness'):.2f} "
                  f"motion {row.get('motion'):.0%}")

    def stop(self, now):
        if not self.active:
            return
        if self.phase == "BASE":
            # No tone has played, so there is nothing to check the carrier for.
            self.cancel("no tone had played; carrier untouched")
            return
        self.set_note(None, 0.0)
        self.level = 0.0
        self.phase = "GAP"
        self.since = now
        self.bad_since = None
        self.good = self.bad = 0
        self.discard = True
        self.status = "Second tone fading out; checking carrier alone"

    def cancel(self, reason):
        self.set_note(None, 0.0)
        self.level = 0.0
        self.phase = "OFF"
        self.status = "Second tone stopped: " + reason

    def answer(self, controller, now, response):
        if not self.active:
            return False
        if abs(controller.freq - self.carrier_freq) > 1e-6:
            self.cancel("carrier frequency changed")
            return False
        # The gate is before map/codex learning and the motion back-off.
        teach = controller._teacher(response)
        motion = getattr(controller, "_last_motion_x", None)
        controller._sense = []
        controller._drift = []
        controller._travel = []
        controller._a = 0.0
        controller._apply(self.carrier_amp, now)
        if teach is None or motion is None:
            return True
        definition, stillness = teach
        if not all(math.isfinite(v) for v in (definition, stillness, motion)):
            return True
        row = dict(self.reading, time=now, phase=self.phase,
                   carrier_hz=self.carrier_freq, carrier_amp=self.carrier_amp,
                   tone_hz=self.frequency, tone_amp=self.level,
                   definition=definition, stillness=stillness, motion=motion)
        row["sample_kind"] = "completed_answer_window"
        self._record(row)
        if self.discard:
            self.discard = False
            return True  # old score window / fade is not a carrier-only answer
        if self.phase in ("RAMP", "HOLD"):
            return True  # mixed readings NEVER move the carrier
        if self.phase == "NEEDS CHECK":
            return True
        # Require repeated intact, quiet answers in the silent gap. A failed
        # check gets only bounded local corrections, never a full new search.
        formed = definition >= (max(0.6, self.reference["definition"] - 0.2)
                                if self.reference else 0.9)
        quiet = stillness >= 0.9 and motion <= controller.STILL_X
        self.good = self.good + 1 if formed and quiet else 0
        self.bad = self.bad + 1 if not (formed and quiet) else 0
        if self.bad == 1:
            self.bad_since = now
        if self.phase == "BASE":
            if formed and quiet:
                self.baselines.append(row)
            else:
                self.baselines = []
            if self.good >= 3:
                self.reference = dict(row, readings=list(self.baselines))
                self.phase = "RAMP"
                self.level = min(0.0005, self.ceiling)
                self.set_note(self.frequency, self.level)
                self.since = self.ramp_started = now
                self.discard = True
                self.status = "Reference captured; gently raising second tone. Hold or Stop at any time."
            else:
                self.status = "Waiting for three intact, still carrier-only answers"
            return True
        if self.good >= 3:
            self.reference = dict(row)
            controller._fixed_lock = dict(amp=self.carrier_amp, since=now,
                                          hits=3, locked=True, bad_since=None, bad=0)
            self.phase = "READY"
            self.status = f"Carrier checked at {self.carrier_amp:.4f}; ready for another tone"
        # The same evidence the lock needs before it lets go: water still settling
        # from the tone must not read as drift.
        elif self.bad >= 4 and now - self.bad_since >= 10.0:
            if self.corrections >= 3:
                self.phase = "NEEDS CHECK"
                self.status = "Carrier check inconclusive; tone off. Use Find Resonance to search again."
                return True
            direction = -1 if not quiet else 1
            proposed = self.carrier_amp * (1 + direction * 0.02)
            self.carrier_amp = min(controller.amp_max, self.original_amp * 1.1,
                                   max(controller.amp_min, self.original_amp * 0.9, proposed))
            self.corrections += 1
            self.good = self.bad = 0
            self.discard = True
            controller._apply(self.carrier_amp, now)
            self.status = f"Carrier alone: checking small correction to {self.carrier_amp:.4f}"
        return True

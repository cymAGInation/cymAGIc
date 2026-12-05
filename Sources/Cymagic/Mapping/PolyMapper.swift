import Foundation
import Combine

struct ActiveVoice: Identifiable {
    let id: Int             // voice key (zone offset + n)
    let zone: String        // "" global, else i / m / r
    let n: Int
    let note: Int
    let energy: Float
    let periodMs: Double
    let sounding: Bool
}

/// One voice per angular harmonic.
///
/// The angular spectrum is already polyphonic — a real pattern carries energy at
/// several symmetry orders at once. Each order becomes a voice.
///
/// **Pitch.** Order → pitch by log2, so doubling the symmetry order is exactly an
/// octave. This isn't an arbitrary choice: the angular harmonics *are* a harmonic
/// series, so orders 4:5:6 sounding together give a major triad in just
/// intonation (0, 3.86, 7.02 semitones), and 2:3 gives a perfect fifth. The
/// chords come from the water, not from a lookup table.
///
/// **Rhythm.** Each voice's clock runs at a rate proportional to its order, so
/// orders 3, 4 and 5 active together produce a true 3:4:5 cross-rhythm. Voices
/// enter and leave as their energy crosses the threshold, which is what makes it
/// cascade rather than strum.
///
/// **Whole dish.** The same engine can run once per radial region (inner /
/// middle / rim) on that region's own spectrum and its own local agitation.
/// Nothing is remapped per zone — regions differ only by what their water
/// actually contains, so agreement doubles and disagreement is real polyphony.
final class PolyMapper: ObservableObject {
    @Published var enabled = false
    /// The original v1 engine: symmetry-order harmonic voices. Turn off to run
    /// only the other layers (MORPH, β₁) without the original sensors sounding.
    @Published var harmonicsEnabled = true
    @Published var channel: UInt8 = 0
    @Published var root = 45                 // A2 — the log2 map spans ~3 octaves up
    @Published var scale = Scale.all[0]

    /// Clock for the lowest order. Higher orders divide it.
    @Published var basePeriodMs: Double = 900
    /// Per-voice clocks at rates ∝ n. Off = every voice on the same clock (chords).
    @Published var polyrhythm = true
    /// Cap on simultaneous voices, taken by energy (per bank in whole-dish mode).
    @Published var maxVoices = 5
    /// Fraction of the strongest harmonic a voice needs to sound.
    @Published var voiceThreshold: Float = 0.35
    /// Below this the spectrum isn't a mode at all.
    @Published var confidenceGate: Float = 0.10
    /// Force pitches onto the scale. Off keeps the water's own ratios — which is
    /// where the just-intonation triads live, so this blurs them.
    @Published var quantiseToScale = false
    /// Stretch or compress the octave mapping.
    @Published var octaveSpan: Double = 1.0

    /// Run the engine per radial region instead of on the blended spectrum.
    @Published var wholeDish = false

    /// True water tuning: sound the exact log2 ratios via MPE per-voice pitch
    /// bend instead of rounding to equal temperament. Needs the synth in MPE
    /// mode. Only active when NOT quantising to scale — quantising is the
    /// opposite intent. 4:5:6 becomes a *just* major triad, beatless.
    @Published var trueTuning = false
    /// MPE member-channel bend range in semitones — must match the synth
    /// (Animoog Z default is 48).
    @Published var bendRangeSemitones: Double = 48

    /// How much movement speeds the clocks up. 0 = fixed tempo regardless of the
    /// water; 4 = a churning dish plays five times faster than a still one.
    @Published var motionToTempo: Double = 1.5
    /// Fire every admitted voice the instant motion spikes, instead of waiting for
    /// its clock. This is what makes a sudden change audible immediately.
    @Published var motionTrigger = true
    /// Rising-edge level for that trigger.
    @Published var motionTriggerLevel: Float = 0.45
    /// How much movement pushes velocity around.
    @Published var motionToVelocity: Double = 0.7

    // MARK: V2 — full-geometry mode. Off = byte-for-byte v1 behaviour.

    /// Everything the analyzer knows about the pattern beyond the spectrum.
    struct GeometryInput {
        let placements: [Int: Analyzer.HarmonicPlacement]
        let rotations: [Int: Double]
        let modeEnergies: [[Float]]
    }

    /// Master switch for the geometry layer.
    @Published var geometryMode = false
    /// Arm orientation → per-voice clock offset. Rotation reshuffles the groove.
    @Published var microtimeDepth: Double = 0.5
    /// Dominant harmonic's spin → pitch bend. Full bend ≈ half a semitone·depth
    /// at 0.5 rad/s of visible rotation.
    @Published var bendDepth: Double = 0.5
    /// Radial ring count (from the modal decomposition) shifts the octave.
    @Published var ringsToOctave = false

    private var lastBend = 8192
    private var lastCC74: Int = -1
    private var lastZoneCC: [Int] = [-1, -1, -1]

    @Published private(set) var voices: [ActiveVoice] = []
    @Published private(set) var suppressed = "—"
    @Published private(set) var triggerFlash = false

    /// Rolling ~20s record of what was actually played, for the live trace view.
    struct TraceEvent: Identifiable {
        let id: Int
        let time: Date
        let note: Int
        let velocity: Int
        let n: Int
    }
    @Published private(set) var trace: [TraceEvent] = []
    @Published private(set) var agitationTrace: [(t: Date, v: Float)] = []
    @Published private(set) var triggerTrace: [Date] = []
    private var eventCounter = 0

    private var lastFired: [Int: Date] = [:]
    private var sounding: Set<Int> = []
    private var previousAgitation: Float = 0

    private let minN = 2
    private let maxN = 16
    private static let zoneTags = ["i", "m", "r"]

    private func recordTick(agitation: Float) {
        let now = Date()
        agitationTrace.append((now, agitation))
        let cutoff = now.addingTimeInterval(-21)
        if let first = agitationTrace.first, first.t < cutoff {
            agitationTrace.removeAll { $0.t < cutoff }
            trace.removeAll { $0.time < cutoff }
            triggerTrace.removeAll { $0 < cutoff }
        }
    }

    func update(spectrum: [Float], features: Features, midi: MIDIOut,
                geometry: GeometryInput? = nil, zones: [[Float]] = []) {
        recordTick(agitation: features.agitation)
        guard enabled else {
            suppressed = "disabled"
            if !sounding.isEmpty { allOff(midi) }
            return
        }
        guard harmonicsEnabled else {
            suppressed = "harmonics off"
            if !sounding.isEmpty { releaseHarmonics(midi) }
            if lastBend != 8192 { midi.pitchBend(8192, channel: channel); lastBend = 8192 }
            return
        }
        guard features.confidence >= confidenceGate else {
            suppressed = String(format: "no mode (conf %.2f)", features.confidence)
            if !sounding.isEmpty { releaseHarmonics(midi) }
            return
        }

        let now = Date()
        let agitation = features.agitation

        // Rising edge through the trigger level: everything becomes due at once,
        // so a sudden change in the water lands as a chord rather than trickling
        // out over the next few clock periods.
        let spiked = motionTrigger
            && agitation >= motionTriggerLevel
            && previousAgitation < motionTriggerLevel
        if spiked {
            lastFired.removeAll()
            triggerTrace.append(now)
        }
        previousAgitation = agitation
        triggerFlash = spiked

        var display: [ActiveVoice] = []
        if wholeDish, zones.count >= 3 {
            for z in 0..<3 {
                let localAgit = features.zoneAgitation.count > z
                    ? features.zoneAgitation[z] : agitation
                display += bank(spectrum: zones[z], agitation: localAgit,
                                keyOffset: (z + 1) * 100, tag: Self.zoneTags[z],
                                geometry: geometry, midi: midi, now: now)
            }
            display.sort { $0.note > $1.note }
        } else {
            display = bank(spectrum: spectrum, agitation: agitation,
                           keyOffset: 0, tag: "",
                           geometry: geometry, midi: midi, now: now)
        }

        midi.controlChange(1, value: UInt8(min(max(agitation * 127, 0), 127)), channel: channel)

        // V2: expressive streams from the geometry, rate-limited to changes.
        if geometryMode, let geometry {
            let domN = min(max(Int(features.n.rounded()), minN), maxN)

            if let place = geometry.placements[domN] {
                let v = Int(min(max((1 - place.rNorm) * 127, 0), 127))
                if v != lastCC74 {
                    midi.controlChange(74, value: UInt8(v), channel: channel)
                    lastCC74 = v
                }
            }

            // Skip the global rotation bend under MPE tuning — bends live on the
            // member channels there, and a master-channel bend would fight them.
            if !(trueTuning && !quantiseToScale), let rot = geometry.rotations[domN] {
                let norm = max(-1.0, min(1.0, rot / 0.5))
                let bend = 8192 + Int(norm * bendDepth * 4096)
                if abs(bend - lastBend) > 16 {
                    midi.pitchBend(bend, channel: channel)
                    lastBend = bend
                }
            }

            for (i, za) in features.zoneAgitation.prefix(3).enumerated() {
                let v = Int(min(max(za * 127, 0), 127))
                if lastZoneCC[i] != v {
                    midi.controlChange(UInt8(20 + i), value: UInt8(v), channel: channel)
                    lastZoneCC[i] = v
                }
            }
        } else if lastBend != 8192 {
            midi.pitchBend(8192, channel: channel)
            lastBend = 8192
        }

        voices = display
        suppressed = sounding.isEmpty ? "no voice over threshold" : "—"
    }

    /// One v1 engine pass over one spectrum — the global blend, or one region.
    private func bank(spectrum: [Float], agitation: Float, keyOffset: Int,
                      tag: String, geometry: GeometryInput?, midi: MIDIOut,
                      now: Date) -> [ActiveVoice] {
        guard spectrum.count > maxN else { return [] }

        let band = (minN...maxN).map { spectrum[$0] }
        let peak = max(band.max() ?? 0, 1e-9)

        let ranked = (minN...maxN)
            .map { (n: $0, energy: spectrum[$0] / peak) }
            .sorted { $0.energy > $1.energy }
        let admitted = Set(ranked.prefix(maxVoices).filter { $0.energy >= voiceThreshold }.map(\.n))

        let useTuned = trueTuning && !quantiseToScale
        var display: [ActiveVoice] = []

        for n in minN...maxN {
            let energy = spectrum[n] / peak
            var noteFloat = noteFloatFor(order: n)
            let period = periodFor(order: n, agitation: agitation)
            let key = keyOffset + n

            var requiredMs = period
            if geometryMode, let geometry {
                if ringsToOctave, geometry.modeEnergies.count > n - minN {
                    let perM = geometry.modeEnergies[n - minN]
                    if let m = perM.indices.max(by: { perM[$0] < perM[$1] }) {
                        noteFloat += Double(m * 12)
                    }
                }
                if microtimeDepth > 0, let place = geometry.placements[n] {
                    var frac = place.phase / (2 * .pi)
                    frac -= frac.rounded(.down)
                    requiredMs += (frac - 0.5) * microtimeDepth * 0.8 * period
                }
            }
            let note = quantiseToScale ? snapToScale(Int(noteFloat.rounded()))
                                       : min(max(Int(noteFloat.rounded()), 0), 127)

            if admitted.contains(n) {
                let due = now.timeIntervalSince(lastFired[key] ?? .distantPast) * 1000 >= requiredMs
                if due {
                    let base = Double(energy) * 80 + 30
                    let moved = base * (1 - motionToVelocity)
                              + base * motionToVelocity * Double(agitation) * 2
                    let velocity = Int(min(max(moved, 1), 127))
                    if useTuned {
                        midi.retriggerTuned(voice: key, noteFloat: noteFloat,
                                            velocity: UInt8(velocity),
                                            bendRange: bendRangeSemitones)
                    } else {
                        midi.retrigger(voice: key, note: UInt8(note),
                                       velocity: UInt8(velocity), channel: channel)
                    }
                    lastFired[key] = now
                    sounding.insert(key)
                    eventCounter += 1
                    trace.append(TraceEvent(id: eventCounter, time: now,
                                            note: note, velocity: velocity, n: n))
                }
            } else if sounding.contains(key) {
                if useTuned { midi.releaseTuned(voice: key) }
                else { midi.release(voice: key, channel: channel) }
                sounding.remove(key)
            }

            display.append(ActiveVoice(id: key, zone: tag, n: n, note: note,
                                       energy: energy, periodMs: period,
                                       sounding: sounding.contains(key)))
        }

        return display
    }

    /// log2 mapping, unrounded: order 2n sits exactly an octave above order n.
    /// The fractional part is the water's true interval, which MPE tuning sounds.
    private func noteFloatFor(order n: Int) -> Double {
        Double(root) + 12.0 * log2(Double(n) / Double(minN)) * octaveSpan
    }

    /// Movement compresses the clock. A still dish runs at the base tempo; a
    /// churning one accelerates, so the rhythm tracks how hard the water is being
    /// driven rather than ignoring it.
    private func periodFor(order n: Int, agitation: Float) -> Double {
        let base = polyrhythm ? basePeriodMs * Double(minN) / Double(n) : basePeriodMs
        let speedup = 1.0 + Double(agitation) * motionToTempo
        return max(base / speedup, 45)
    }

    private func snapToScale(_ note: Int) -> Int {
        let relative = note - root
        let octave = Int(floor(Double(relative) / 12.0))
        let pitchClass = relative - octave * 12
        var best = scale.degrees[0]
        var bestDistance = Int.max
        for degree in scale.degrees {
            let d = abs(degree - pitchClass)
            if d < bestDistance { bestDistance = d; best = degree }
        }
        return root + octave * 12 + best
    }

    /// Release only the harmonic voices this engine holds — leaves other layers
    /// (MORPH, tuned MPE voices they own) untouched.
    private func releaseHarmonics(_ midi: MIDIOut) {
        let useTuned = trueTuning && !quantiseToScale
        for key in sounding {
            if useTuned { midi.releaseTuned(voice: key) }
            else { midi.release(voice: key, channel: channel) }
        }
        sounding.removeAll()
        voices = []
    }

    private func allOff(_ midi: MIDIOut) {
        midi.releaseAll(channel: channel)
        sounding.removeAll()
        voices = []
    }

    func panic(midi: MIDIOut) {
        allOff(midi)
        lastFired.removeAll()
        midi.pitchBend(8192, channel: channel)
        lastBend = 8192
        lastCC74 = -1
        lastZoneCC = [-1, -1, -1]
    }
}

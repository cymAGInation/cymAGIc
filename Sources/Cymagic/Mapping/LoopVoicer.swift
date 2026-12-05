import Foundation
import Combine

/// β₁ loops → sustained voices. Each enclosed cell of the pattern holds a note:
/// pitch from its radius (inner cells high, rim low), sustained while the cell
/// persists, released when it dies. A still but rich foam therefore sounds as a
/// full held chord — the topology sings without needing motion — and morphing is
/// heard as the chord re-voicing itself as cells are born and merge.
///
/// Cells are matched frame-to-frame by nearest position so a note sustains
/// rather than re-triggering every frame.
final class LoopVoicer: ObservableObject {
    @Published var enabled = false
    /// Its own channel, so cell notes never collide with harmonic notes of the
    /// same number on the shared channel (that collision silently killed them).
    @Published var channel: UInt8 = 1
    /// Max simultaneous cells (strongest by persistence win).
    @Published var maxVoices = 12
    /// How many octaves the centre→rim span covers.
    @Published var radiusOctaves: Double = 3
    /// Frames a cell may be missing before its note releases — smooths flicker
    /// into sustain so a still foam holds its chord instead of stuttering.
    @Published var graceFrames = 6

    struct Voice { var key: Int; var note: UInt8; var theta: Double; var r: Double; var missing: Int }
    private var active: [Voice] = []
    private var slot = 0

    @Published private(set) var soundingCount = 0

    /// Rolling record of cell note-ons, for the trace view.
    struct TraceEvent: Identifiable { let id: Int; let time: Date; let note: Int; let velocity: Int }
    @Published private(set) var trace: [TraceEvent] = []
    private var eventCounter = 0

    /// Keys offset clear of harmonic voices (0–399) and MORPH (2000+).
    private static let keyBase = 3_000

    private func record(note: Int, velocity: Int) {
        eventCounter += 1
        let now = Date()
        trace.append(TraceEvent(id: eventCounter, time: now, note: note, velocity: velocity))
        let cutoff = now.addingTimeInterval(-21)
        if let first = trace.first, first.time < cutoff {
            trace.removeAll { $0.time < cutoff }
        }
    }

    func update(loops: [LoopTracker.Loop], root: Int, scale: Scale, midi: MIDIOut) {
        let channel = self.channel
        guard enabled else {
            if !active.isEmpty { allOff(midi) }
            return
        }

        let targets = Array(loops.prefix(maxVoices))
        var used = [Bool](repeating: false, count: targets.count)
        var next: [Voice] = []

        // Sustain existing cells: match each to its nearest current loop.
        for var v in active {
            var best = -1
            var bestD = 0.22
            for (i, t) in targets.enumerated() where !used[i] {
                var dt = abs(t.theta - v.theta)
                if dt > .pi { dt = 2 * .pi - dt }
                let d = dt / (2 * .pi) + abs(t.rNorm - v.r)
                if d < bestD { bestD = d; best = i }
            }
            if best >= 0 {
                used[best] = true
                let t = targets[best]
                let note = noteFor(t, root: root, scale: scale)
                if note != v.note {                    // cell drifted to a new degree
                    let vel = velocity(t)
                    midi.retrigger(voice: v.key, note: note, velocity: vel, channel: channel)
                    v.note = note
                    record(note: Int(note), velocity: Int(vel))
                }
                v.theta = t.theta; v.r = t.rNorm; v.missing = 0
                next.append(v)
            } else if v.missing < graceFrames {
                v.missing += 1                          // brief flicker — hold the note
                next.append(v)
            } else {
                midi.release(voice: v.key, channel: channel)   // cell truly gone
            }
        }

        // New cells → new held notes.
        for (i, t) in targets.enumerated() where !used[i] {
            let key = Self.keyBase + slot
            slot = (slot + 1) % 900
            let note = noteFor(t, root: root, scale: scale)
            let vel = velocity(t)
            midi.retrigger(voice: key, note: note, velocity: vel, channel: channel)
            next.append(Voice(key: key, note: note, theta: t.theta, r: t.rNorm, missing: 0))
            record(note: Int(note), velocity: Int(vel))
        }

        active = next
        soundingCount = next.count
    }

    /// Pitch from position: angle picks the scale degree, radius picks the
    /// octave. So cells around a ring arpeggiate through the scale instead of
    /// piling on one note, and inner cells sit octaves above rim cells.
    private func noteFor(_ loop: LoopTracker.Loop, root: Int, scale: Scale) -> UInt8 {
        let s = scale.degrees.count
        var tn = loop.theta / (2 * .pi)
        tn -= tn.rounded(.down)                       // 0…1 around the dish
        let degree = min(Int(tn * Double(s)), s - 1)
        let octave = Int(((1 - loop.rNorm) * radiusOctaves).rounded())
        let index = octave * s + degree
        return UInt8(min(max(scale.note(root: root, index: index), 0), 127))
    }

    private func velocity(_ loop: LoopTracker.Loop) -> UInt8 {
        UInt8(min(max(Double(loop.persistence) * 280 + 35, 1), 127))
    }

    func allOff(_ midi: MIDIOut) {
        for v in active { midi.release(voice: v.key, channel: channel) }
        active.removeAll()
        soundingCount = 0
    }
}

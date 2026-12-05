import Foundation
import Combine
import simd

/// The selector. Reads the cymatic hypergraph and lets the water choose a chord
/// *within* the grammar — theory guarantees coherence, the dish decides what
/// happens.
///
/// - The mesh **regularity** (crystalline order of the standing wave) sets the
///   harmonic **tension target**: a crystal lattice wants rest (tonic), a
///   chaotic mesh wants tension (dominant/dissonant). This hands the water the
///   engine of composition — when to build and when to resolve.
/// - The mesh **angular centroid** picks the root among the chords in that
///   tension band, so the water chooses the actual harmony.
/// - The **triangle count** sets chord density (triad → 7th → 9th).
/// - A drop in regularity is a Faraday transition — a natural chord change.
///
/// Each chosen chord is voiced with minimal motion from the last, so it develops
/// rather than jumps.
final class HypergraphComposer: ObservableObject {
    @Published var enabled = false
    @Published var channel: UInt8 = 2
    @Published var modeIndex = 0
    @Published var tonic = 45                 // A2
    @Published var registerCenter = 60        // C4
    @Published var stepMs: Double = 1200
    /// How hard regularity swings the tension target. 0 = ignore the water.
    @Published var responsiveness: Double = 0.6

    @Published private(set) var currentDegree = 0
    @Published private(set) var currentNotes: [Int] = []
    @Published private(set) var tensionTarget: Double = 0
    @Published private(set) var regularity: Double = 0
    @Published private(set) var romanLabel = "—"

    struct TraceEvent: Identifiable { let id: Int; let time: Date; let note: Int; let velocity: Int }
    @Published private(set) var trace: [TraceEvent] = []

    private var heldBySlot: [Int: UInt8] = [:]     // slot → note
    private var lastStep = Date.distantPast
    private var prevReg = 0.0
    private var regEMA = 0.0
    private var eventCounter = 0
    private static let keyBase = 4_000
    private static let roman = ["I", "ii", "iii", "IV", "V", "vi", "vii°"]

    func update(mesh: Mesh, energy: Float, midi: MIDIOut) {
        guard enabled else {
            if !heldBySlot.isEmpty { allOff(midi) }
            return
        }
        let now = Date()
        regEMA = regEMA * 0.8 + mesh.regularity * 0.2
        regularity = regEMA
        let transition = (prevReg - regEMA) > 0.08     // crystal broke up
        prevReg = regEMA

        let elapsed = now.timeIntervalSince(lastStep) * 1000
        guard elapsed >= stepMs || (transition && elapsed >= stepMs * 0.4) else { return }
        lastStep = now

        // Disorder → tension target. Crystalline (reg→1) rests; chaos (reg→0) tenses.
        let disorder = 1 - regEMA
        let target = min(1, max(0, 0.5 + (disorder - 0.5) * (1 + responsiveness * 2)))
        tensionTarget = target

        let grammar = HarmonyGrammar(tonic: tonic, mode: HarmonyGrammar.allModes[modeIndex])
        let n = grammar.mode.degrees.count

        // Chords whose function matches the target tension; the mesh's angular
        // centroid picks among the closest three, so the water chooses the root.
        let ranked = (0..<n).sorted {
            abs(grammar.tension(ofDegree: $0) - target) < abs(grammar.tension(ofDegree: $1) - target)
        }
        let topK = Array(ranked.prefix(3))
        let ang = meshAngle(mesh)                       // 0…1
        let degree = topK[min(Int(ang * Double(topK.count)), topK.count - 1)]
        currentDegree = degree
        romanLabel = Self.roman[degree]

        // Denser mesh → richer chord.
        let ext = mesh.nTriangles >= 14 ? 2 : (mesh.nTriangles >= 7 ? 1 : 0)
        let tones = grammar.chordTones(degree: degree, extensions: ext)
        let voicing = grammar.voiceLead(previous: Array(heldBySlot.values.map(Int.init)),
                                        targetTones: tones, centerNote: registerCenter)

        emit(voicing, energy: energy, midi: midi)
        currentNotes = voicing
    }

    /// Energy-weighted mean angle of the mesh vertices, normalised to 0…1.
    private func meshAngle(_ mesh: Mesh) -> Double {
        guard !mesh.points.isEmpty else { return 0.5 }
        var sx = 0.0, sy = 0.0
        for p in mesh.points { sx += p.x; sy += p.y }
        let a = atan2(sy, sx) / (2 * .pi)
        return a - a.rounded(.down)
    }

    private func emit(_ voicing: [Int], energy: Float, midi: MIDIOut) {
        let velocity = UInt8(min(max(Double(energy) * 60 + 45, 1), 127))
        // Assign each target note to a slot; retrigger changed, release extras.
        for (slot, note) in voicing.enumerated() {
            let key = Self.keyBase + slot
            let n = UInt8(min(max(note, 0), 127))
            if heldBySlot[slot] != n {
                midi.retrigger(voice: key, note: n, velocity: velocity, channel: channel)
                heldBySlot[slot] = n
                eventCounter += 1
                let now = Date()
                trace.append(TraceEvent(id: eventCounter, time: now, note: Int(n), velocity: Int(velocity)))
                let cutoff = now.addingTimeInterval(-21)
                if let first = trace.first, first.time < cutoff { trace.removeAll { $0.time < cutoff } }
            }
        }
        for slot in heldBySlot.keys where slot >= voicing.count {
            midi.release(voice: Self.keyBase + slot, channel: channel)
            heldBySlot[slot] = nil
        }
    }

    func allOff(_ midi: MIDIOut) {
        for slot in heldBySlot.keys { midi.release(voice: Self.keyBase + slot, channel: channel) }
        heldBySlot.removeAll()
        currentNotes = []
    }
}

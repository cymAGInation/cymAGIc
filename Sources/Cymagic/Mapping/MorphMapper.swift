import Foundation
import Combine

/// Reader beads crawling along the living contour.
///
/// Each bead walks slowly around the snake and plays where it stands: pitch
/// from its distance from the centre (on the scale), velocity from how fast
/// it's moving — so the water morphing under the contour is heard as both
/// melody and dynamics. A still pattern gives a slow arpeggio of the shape's
/// outline; a reorganising one makes the creature writhe audibly.
final class MorphMapper: ObservableObject {
    @Published var enabled = false
    /// Seconds for a bead to walk the whole contour once.
    @Published var crawlSeconds: Double = 12
    /// Reader beads, spread evenly along the loop.
    @Published var beadCount = 6
    /// How hard the contour is pulled onto bright structure (lives in the
    /// analyzer; mirrored here for the UI and persistence).
    @Published var sense: Double = 0.5

    struct Bead: Identifiable {
        let id: Int
        let pos: SIMD2<Float>   // unit dish coords
        let note: Int
        let fired: Bool
    }
    @Published private(set) var beads: [Bead] = []

    private var phase: Double = 0
    private var lastTick: Date?
    private var held: [Int: UInt8] = [:]
    private var prevPos: [Int: SIMD2<Float>] = [:]

    /// Key offset: never collides with harmonic voices (n 2–16).
    private static let keyBase = 2_000

    func update(contour: [SIMD2<Float>], root: Int, scale: Scale,
                channel: UInt8, midi: MIDIOut) {
        let now = Date()
        guard enabled, contour.count > 4 else {
            if !held.isEmpty { allOff(midi, channel: channel) }
            lastTick = now
            return
        }

        let dt = lastTick.map { min(now.timeIntervalSince($0), 0.2) } ?? 0
        lastTick = now
        phase += dt / max(crawlSeconds, 0.5)
        phase -= phase.rounded(.down)

        var display: [Bead] = []
        for k in 0..<beadCount {
            var s = phase + Double(k) / Double(beadCount)
            s -= s.rounded(.down)
            let fpos = s * Double(contour.count)
            let i = Int(fpos) % contour.count
            let j = (i + 1) % contour.count
            let t = Float(fpos - fpos.rounded(.down))
            let a: SIMD2<Float> = contour[i]
            let b: SIMD2<Float> = contour[j]
            let p: SIMD2<Float> = a + (b - a) * t

            let r = Double(min(max((p.x * p.x + p.y * p.y).squareRoot(), 0), 1))
            let index = Int(((1 - r) * 14).rounded())
            let note = UInt8(min(max(scale.note(root: root, index: index), 0), 127))

            var speed = 0.0
            if let prev = prevPos[k] {
                let dx = Double(p.x - prev.x)
                let dy = Double(p.y - prev.y)
                speed = (dx * dx + dy * dy).squareRoot() / max(dt, 1e-3)
            }
            prevPos[k] = p

            var fired = false
            if held[k] != note {
                let velocity = UInt8(min(max(35 + speed * 250, 1), 127))
                midi.retrigger(voice: Self.keyBase + k, note: note,
                               velocity: velocity, channel: channel)
                held[k] = note
                fired = true
            }
            display.append(Bead(id: k, pos: p, note: Int(note), fired: fired))
        }

        // Bead count reduced: release the orphans.
        for (k, _) in held where k >= beadCount {
            midi.release(voice: Self.keyBase + k, channel: channel)
            held[k] = nil
            prevPos[k] = nil
        }

        beads = display
    }

    func allOff(_ midi: MIDIOut, channel: UInt8) {
        for (k, _) in held {
            midi.release(voice: Self.keyBase + k, channel: channel)
        }
        held.removeAll()
        prevPos.removeAll()
        beads = []
    }
}

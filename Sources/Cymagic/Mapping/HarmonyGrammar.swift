import Foundation

/// The music-theory grammar: the space of *coherent* moves. The cymatics never
/// chooses raw notes — it selects among these, so the output is always
/// grammatical (sounds like music) while the water decides which grammatical
/// thing happens (so the water composes).
///
/// This encodes a key, its diatonic chords, each chord's functional tension
/// (rest → motion → tension → resolution), and smooth voice-leading between
/// chords. The composer picks a chord by matching the water's disorder to a
/// tension level, then voices it with the least motion from the previous chord.
struct HarmonyGrammar {
    /// Semitone offsets of the scale from the tonic.
    struct Mode {
        let name: String
        let degrees: [Int]
        /// Functional tension of the triad on each scale degree, 0 (rest) … 1.
        let tension: [Double]
    }

    static let major = Mode(
        name: "Major",
        degrees: [0, 2, 4, 5, 7, 9, 11],
        //         I    ii   iii  IV   V    vi   vii°
        tension: [0.00, 0.50, 0.35, 0.45, 0.85, 0.20, 1.00])

    static let minor = Mode(
        name: "Minor (aeolian)",
        degrees: [0, 2, 3, 5, 7, 8, 10],
        //          i    ii°  III  iv   v    VI   VII
        tension: [0.00, 0.65, 0.30, 0.50, 0.75, 0.25, 0.55])

    static let dorian = Mode(
        name: "Dorian",
        degrees: [0, 2, 3, 5, 7, 9, 10],
        tension: [0.00, 0.45, 0.40, 0.60, 0.55, 0.35, 0.70])

    static let allModes = [major, minor, dorian]

    var tonic: Int          // MIDI pitch class base (e.g. 45 = A2)
    var mode: Mode

    /// Pitch classes (MIDI note numbers relative to `tonic`, before octave
    /// placement) of the diatonic chord on `degree`, stacking thirds through the
    /// scale. `extensions` adds the 7th (1) and 9th (2).
    func chordTones(degree: Int, extensions: Int) -> [Int] {
        let n = mode.degrees.count
        var offsets = [0, 2, 4]                       // triad: root, 3rd, 5th
        if extensions >= 1 { offsets.append(6) }      // 7th
        if extensions >= 2 { offsets.append(8) }      // 9th
        return offsets.map { off in
            let idx = degree + off
            let octave = idx / n
            return tonic + octave * 12 + mode.degrees[idx % n]
        }
    }

    func tension(ofDegree d: Int) -> Double { mode.tension[d % mode.degrees.count] }

    /// Voice `targetTones` (absolute pitch classes) near `previous`, one voice
    /// per tone, each placed in the octave that moves the least from the closest
    /// previous voice. This is the smooth-voice-leading rule — the thing that
    /// makes successive chords connect rather than jump.
    func voiceLead(previous: [Int], targetTones: [Int], centerNote: Int) -> [Int] {
        targetTones.map { tone in
            let pc = ((tone % 12) + 12) % 12
            // Candidate octaves around the register centre.
            var best = centerNote
            var bestCost = Double.infinity
            for octave in -1...9 {
                let cand = octave * 12 + pc
                guard cand >= 24, cand <= 96 else { continue }
                // Cost: distance to nearest previous voice, plus a gentle pull
                // toward the register centre so it doesn't drift.
                let toPrev = previous.map { abs($0 - cand) }.min() ?? abs(cand - centerNote)
                let cost = Double(toPrev) + Double(abs(cand - centerNote)) * 0.15
                if cost < bestCost { bestCost = cost; best = cand }
            }
            return best
        }
    }
}

import Foundation

struct Scale: Identifiable, Hashable {
    var id: String { name }
    let name: String
    let degrees: [Int]

    static let all: [Scale] = [
        Scale(name: "Minor pentatonic", degrees: [0, 3, 5, 7, 10]),
        Scale(name: "Major pentatonic", degrees: [0, 2, 4, 7, 9]),
        Scale(name: "Dorian",           degrees: [0, 2, 3, 5, 7, 9, 10]),
        Scale(name: "Aeolian",          degrees: [0, 2, 3, 5, 7, 8, 10]),
        Scale(name: "Whole tone",       degrees: [0, 2, 4, 6, 8, 10]),
        Scale(name: "Chromatic",        degrees: Array(0..<12)),
    ]

    /// Degree index → MIDI note, wrapping into octaves above the root.
    func note(root: Int, index: Int) -> Int {
        let count = degrees.count
        let octave = Int(floor(Double(index) / Double(count)))
        let degree = ((index % count) + count) % count
        return root + octave * 12 + degrees[degree]
    }

    static func name(forMIDI note: Int) -> String {
        let names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        let octave = note / 12 - 1
        return "\(names[((note % 12) + 12) % 12])\(octave)"
    }
}

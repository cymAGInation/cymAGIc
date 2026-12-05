import SwiftUI

/// The chord, as the water is currently spelling it. One row per sounding
/// harmonic: its order, the note it maps to, its energy, and its own clock rate.
struct VoiceScope: View {
    let voices: [ActiveVoice]

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            if voices.isEmpty {
                Text("no voices")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.tertiary)
                    .frame(height: 12)
            } else {
                ForEach(voices) { v in
                    HStack(spacing: 8) {
                        Text(v.zone.isEmpty ? "n\(v.n)" : "\(v.zone)\(v.n)")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(v.sounding ? Color.green : Color.secondary.opacity(0.5))
                            .frame(width: 30, alignment: .leading)

                        Text(Scale.name(forMIDI: v.note))
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(v.sounding ? Color.primary : Color.secondary.opacity(0.5))
                            .frame(width: 34, alignment: .leading)

                        GeometryReader { geo in
                            ZStack(alignment: .leading) {
                                RoundedRectangle(cornerRadius: 1)
                                    .fill(Color.secondary.opacity(0.12))
                                RoundedRectangle(cornerRadius: 1)
                                    .fill(v.sounding ? Color.green.opacity(0.65) : Color.secondary.opacity(0.25))
                                    .frame(width: geo.size.width * CGFloat(min(max(v.energy, 0), 1)))
                            }
                        }
                        .frame(height: 7)

                        Text("\(Int(v.periodMs))ms")
                            .font(.system(size: 9, design: .monospaced))
                            .monospacedDigit()
                            .lineLimit(1)
                            .foregroundStyle(.tertiary)
                            .frame(width: 46, alignment: .trailing)
                    }
                    .frame(height: 11)
                }
            }
        }
        // Constant height: the row count is fixed, but pin it anyway so nothing
        // above or below shifts.
        .frame(height: 15 * 13, alignment: .top)
    }
}

import SwiftUI

/// The dish's modal landscape: rows are arm counts (n), columns are ring counts
/// (m). Cell brightness is that mode's energy; a ring marks modes currently
/// sounding. A clean single pattern is one bright cell; real water is a
/// constellation — which is the whole reason the mapper is polyphonic.
struct ModeGrid: View {
    let energies: [[Float]]      // [n - 2][m - 1], normalised 0…1
    let soundingIDs: Set<Int>    // n * 100 + m

    private let minN = 2

    var body: some View {
        VStack(alignment: .leading, spacing: 1) {
            HStack(spacing: 1) {
                Text("n\\m")
                    .font(.system(size: 7, design: .monospaced))
                    .foregroundStyle(.tertiary)
                    .frame(width: 20, alignment: .trailing)
                ForEach(1...5, id: \.self) { m in
                    Text("\(m)")
                        .font(.system(size: 7, design: .monospaced))
                        .foregroundStyle(.tertiary)
                        .frame(width: 16)
                }
            }
            ForEach(Array(energies.enumerated()), id: \.offset) { row, perM in
                HStack(spacing: 1) {
                    Text("\(row + minN)")
                        .font(.system(size: 7, design: .monospaced))
                        .foregroundStyle(.tertiary)
                        .frame(width: 20, alignment: .trailing)
                    ForEach(Array(perM.enumerated()), id: \.offset) { col, e in
                        let sounding = soundingIDs.contains((row + minN) * 100 + col + 1)
                        RoundedRectangle(cornerRadius: 1.5)
                            .fill(Color.green.opacity(Double(min(max(e, 0), 1)) * 0.85 + 0.04))
                            .overlay(
                                RoundedRectangle(cornerRadius: 1.5)
                                    .strokeBorder(sounding ? Color.white.opacity(0.9) : .clear,
                                                  lineWidth: 1)
                            )
                            .frame(width: 16, height: 9)
                    }
                }
            }
        }
    }
}

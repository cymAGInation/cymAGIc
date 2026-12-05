import SwiftUI

/// Angular spectrum. Each bar is a rotational symmetry order; the tall one is the
/// mode the water is currently in. n=0 (DC) and n=1 (off-centre ROI) are omitted
/// because neither is a mode.
struct HarmonicScope: View {
    let spectrum: [Float]
    let dominant: Float
    let confidence: Float

    private let minN = 2
    private let maxN = 16

    var body: some View {
        let values = (minN...maxN).map { i in i < spectrum.count ? spectrum[i] : 0 }
        let peak = max(values.max() ?? 1, 1e-6)
        let dominantBin = Int(dominant.rounded())

        VStack(spacing: 4) {
            GeometryReader { geo in
                HStack(alignment: .bottom, spacing: 3) {
                    ForEach(Array(values.enumerated()), id: \.offset) { idx, v in
                        let n = idx + minN
                        let h = CGFloat(v / peak) * geo.size.height
                        RoundedRectangle(cornerRadius: 1.5)
                            .fill(n == dominantBin
                                  ? Color.green.opacity(0.35 + 0.65 * Double(confidence))
                                  : Color.secondary.opacity(0.28))
                            .frame(height: max(h, 1))
                    }
                }
                .frame(maxHeight: .infinity, alignment: .bottom)
            }

            HStack(spacing: 3) {
                ForEach(minN...maxN, id: \.self) { n in
                    Text("\(n)")
                        .font(.system(size: 8, design: .monospaced))
                        .foregroundStyle(n == dominantBin ? Color.green : Color.secondary.opacity(0.5))
                        .frame(maxWidth: .infinity)
                }
            }
        }
    }
}

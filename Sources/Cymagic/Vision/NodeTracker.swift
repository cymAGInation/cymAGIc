import Foundation

/// Bright-peak nodes — points that sit on the pattern's caustic ridges, the way
/// the browser reference tracks them. Local maxima of luminance above an
/// adaptive threshold (mean + k·stddev), so the dots follow the bright cymatic
/// structure itself rather than the enclosed cells that β₁ finds.
///
/// Emits the same `LoopTracker.Loop` shape (theta, rNorm, persistence=contrast)
/// so the loop voicer and displays consume nodes and cells interchangeably.
final class NodeTracker {
    private(set) var nodes: [LoopTracker.Loop] = []

    private let g = 104
    private var val: [Float]
    private var inside: [Bool]

    init() {
        val = [Float](repeating: 0, count: g * g)
        inside = [Bool](repeating: false, count: g * g)
    }

    /// - Parameter k: threshold in stddevs above the mean (reference uses 0.8).
    func update(polar: [Float], angularBins: Int, radialBins: Int, k: Float) {
        // Resample the polar image to a cartesian grid over the unit disk.
        var sum: Float = 0, sumSq: Float = 0, count: Float = 0
        for y in 0..<g {
            let vY = (Float(y) + 0.5) / Float(g) * 2 - 1
            for x in 0..<g {
                let u = (Float(x) + 0.5) / Float(g) * 2 - 1
                let r = (u * u + vY * vY).squareRoot()
                let idx = y * g + x
                if r > 0.985 { inside[idx] = false; val[idx] = 0; continue }
                inside[idx] = true
                var tf = atan2(vY, u) / (2 * Float.pi)
                tf -= tf.rounded(.down)
                let col = min(Int(tf * Float(angularBins)), angularBins - 1)
                let row = min(Int(r * Float(radialBins)), radialBins - 1)
                let b = polar[row * angularBins + col]
                val[idx] = b
                sum += b; sumSq += b * b; count += 1
            }
        }
        guard count > 0 else { nodes = []; return }
        let mean = sum / count
        let variance = max(0, sumSq / count - mean * mean)
        let threshold = mean + variance.squareRoot() * max(k, 0.01)

        // Local maxima above threshold (4-neighbour non-max suppression).
        var found: [LoopTracker.Loop] = []
        for y in 1..<(g - 1) {
            for x in 1..<(g - 1) {
                let idx = y * g + x
                guard inside[idx] else { continue }
                let v = val[idx]
                guard v > threshold else { continue }
                if v >= val[idx - 1] && v >= val[idx + 1] &&
                   v >= val[idx - g] && v >= val[idx + g] {
                    let u = (Float(x) + 0.5) / Float(g) * 2 - 1
                    let vY = (Float(y) + 0.5) / Float(g) * 2 - 1
                    found.append(LoopTracker.Loop(
                        theta: Double(atan2(vY, u)),
                        rNorm: Double((u * u + vY * vY).squareRoot()),
                        persistence: v - threshold))
                }
            }
        }
        // Strongest first, so the voicer's cap keeps the brightest nodes.
        nodes = found.sorted { $0.persistence > $1.persistence }
    }
}

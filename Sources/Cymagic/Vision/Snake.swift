import Foundation
import simd

/// An active contour living on the cymatic pattern.
///
/// A closed loop of points, pulled toward bright structure (gradient ascent on
/// luminance) and held together by elasticity. It drapes itself over the
/// pattern and re-molds continuously as the water morphs — a shape that
/// follows shapes. Points are resampled to uniform arc length every frame so
/// the loop never bunches and a crawl position along it stays meaningful.
final class SnakeTracker {
    private(set) var points: [SIMD2<Float>] = []
    private let n = 96

    func update(polar: [Float], angularBins: Int, radialBins: Int, sense: Float) {
        if points.count != n { reset() }

        // Bilinear luminance in unit dish coordinates (θ wraps, r clamps).
        func lum(_ p: SIMD2<Float>) -> Float {
            let r = min(max(length(p), 0.01), 0.985)
            var tf = atan2(p.y, p.x) / (2 * Float.pi)
            tf -= tf.rounded(.down)
            let fx = tf * Float(angularBins)
            let fy = r * Float(radialBins) - 0.5
            let x0 = Int(fx) % angularBins
            let x1 = (x0 + 1) % angularBins
            let y0 = min(max(Int(fy), 0), radialBins - 1)
            let y1 = min(y0 + 1, radialBins - 1)
            let tx = fx - Float(Int(fx))
            let ty = min(max(fy - Float(y0), 0), 1)
            let a = polar[y0 * angularBins + x0] * (1 - tx) + polar[y0 * angularBins + x1] * tx
            let b = polar[y1 * angularBins + x0] * (1 - tx) + polar[y1 * angularBins + x1] * tx
            return a * (1 - ty) + b * ty
        }

        let eps: Float = 0.02
        let maxStep: Float = 0.012
        var next = points

        for i in 0..<n {
            let p = points[i]
            let grad = SIMD2(lum(SIMD2(p.x + eps, p.y)) - lum(SIMD2(p.x - eps, p.y)),
                             lum(SIMD2(p.x, p.y + eps)) - lum(SIMD2(p.x, p.y - eps))) / (2 * eps)
            var step = grad * (0.004 * sense)
            let len = length(step)
            if len > maxStep { step *= maxStep / len }

            let prev = points[(i + n - 1) % n]
            let nxt = points[(i + 1) % n]
            let elastic = (prev + nxt - 2 * p) * 0.22

            var q = p + step + elastic
            let r = length(q)
            if r > 0.97 { q *= 0.97 / r }
            if r < 0.08 { q = r > 1e-5 ? q * (0.08 / r) : SIMD2(0.08, 0) }
            next[i] = q
        }

        points = resample(next)
    }

    func reset() {
        points = (0..<n).map { i in
            let a = Float(i) / Float(n) * 2 * .pi
            return SIMD2(cos(a), sin(a)) * 0.55
        }
    }

    /// Uniform arc-length resampling — keeps the crawl parameter honest.
    private func resample(_ pts: [SIMD2<Float>]) -> [SIMD2<Float>] {
        var lengths = [Float](repeating: 0, count: pts.count + 1)
        for i in 0..<pts.count {
            lengths[i + 1] = lengths[i] + length(pts[(i + 1) % pts.count] - pts[i])
        }
        let total = lengths[pts.count]
        guard total > 1e-4 else { return pts }

        var out = [SIMD2<Float>](repeating: .zero, count: n)
        var seg = 0
        for k in 0..<n {
            let target = Float(k) / Float(n) * total
            while seg < pts.count - 1 && lengths[seg + 1] < target { seg += 1 }
            let segLen = lengths[seg + 1] - lengths[seg]
            let t = segLen > 1e-6 ? (target - lengths[seg]) / segLen : 0
            out[k] = pts[seg] * (1 - t) + pts[(seg + 1) % pts.count] * t
        }
        return out
    }
}

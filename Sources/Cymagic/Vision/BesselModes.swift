import Foundation
import Accelerate

/// One resolved standing-wave mode of the dish: n arms × m rings.
struct DetectedMode: Identifiable {
    var id: Int { n * 100 + m }
    let n: Int              // angular order — arms
    let m: Int              // radial order — rings
    let energy: Float       // 0…1 relative to the strongest mode this frame
    let omega: Double       // rad/s — the frequency this mode physically hums at
    let pitchSemitones: Double  // 12·log2(ω / ω of the (minN,1) mode)
}

/// The dish's actual eigenbasis.
///
/// A circular surface doesn't vibrate in arbitrary shapes: its modes are
/// J_n(j_{n,m}·r/R)·cos(nθ) — n arms crossed with m rings, where j_{n,m} is the
/// m-th zero of the Bessel function J_n. The angular FFT already separates n;
/// this class separates m, by projecting each harmonic's complex radial profile
/// onto the J_n templates. A peak at (n,m) is a real geometric object — "8 arms,
/// 2 rings" — not a band of an EQ.
///
/// Pitch comes from the water itself: mode (n,m) has spatial wavenumber
/// k = j_{n,m}/R, and the capillary–gravity dispersion relation
/// ω² = gk + (σ/ρ)k³ gives the temporal frequency that spatial shape
/// oscillates at. The interval structure is therefore the overtone series of a
/// circular surface — the same Bessel-zero ratios that make gongs sound like
/// gongs — transposed into register, not designed.
///
/// Honest caveat: the camera sees luminance, not signed surface height, so real
/// radial profiles are a rectified, caustic-distorted version of J_n. The
/// projection still ranks ring-structure correctly in practice; it is not a
/// calibrated amplitude measurement.
final class ModalBasis {
    let minN: Int
    let maxN: Int
    let maxM: Int
    let rings: Int

    /// Radial rows used for projection, as fractions of the ROI radius. The
    /// centre is excluded because the polar transform is degenerate there.
    let rowStart: Int
    let rowEnd: Int

    /// zeros[n - minN][m - 1] = j_{n,m}
    private(set) var zeros: [[Double]] = []
    /// templates[n - minN][m - 1][row - rowStart], r-weighted and unit-norm under
    /// the Bessel inner product ⟨f,g⟩ = Σ f·g·r  (the weight that makes different
    /// m near-orthogonal).
    private var templates: [[[Float]]] = []

    init(rings: Int, minN: Int = 2, maxN: Int = 16, maxM: Int = 5,
         rStart: Double = 0.08, rEnd: Double = 0.95) {
        self.minN = minN
        self.maxN = maxN
        self.maxM = maxM
        self.rings = rings
        self.rowStart = max(0, Int(Double(rings) * rStart))
        self.rowEnd = min(rings, Int(Double(rings) * rEnd))

        for n in minN...maxN {
            let z = Self.besselZeros(n: n, count: maxM)
            zeros.append(z)
            var perM: [[Float]] = []
            for m in 1...maxM {
                let j = z[m - 1]
                var t = [Float](repeating: 0, count: rowEnd - rowStart)
                var norm2 = 0.0
                for row in rowStart..<rowEnd {
                    let rNorm = (Double(row) + 0.5) / Double(rings)
                    let v = jn(Int32(n), j * rNorm)
                    t[row - rowStart] = Float(v * rNorm)   // fold in the r weight
                    norm2 += v * v * rNorm
                }
                let inv = Float(1.0 / max(sqrt(norm2), 1e-12))
                vDSP_vsmul(t, 1, [inv], &t, 1, vDSP_Length(t.count))
                perM.append(t)
            }
            templates.append(perM)
        }
    }

    /// First `count` positive zeros of J_n, by sign-change scan + bisection.
    /// (J_n > 0 on (0, j_{n,1}) and j_{n,1} > n, so starting the scan at x = n
    /// cannot skip a zero.)
    static func besselZeros(n: Int, count: Int) -> [Double] {
        var found: [Double] = []
        var x = Double(n) + 1e-9
        var prev = jn(Int32(n), x)
        let step = 0.1
        while found.count < count && x < 500 {
            let nx = x + step
            let cur = jn(Int32(n), nx)
            if prev.sign != cur.sign {
                var lo = x, hi = nx
                for _ in 0..<60 {
                    let mid = (lo + hi) / 2
                    if jn(Int32(n), lo).sign == jn(Int32(n), mid).sign { lo = mid } else { hi = mid }
                }
                found.append((lo + hi) / 2)
            }
            x = nx
            prev = cur
        }
        return found
    }

    /// Capillary–gravity dispersion for water: ω² = gk + (σ/ρ)k³.
    static func dispersionOmega(k: Double) -> Double {
        let g = 9.81, sigma = 0.072, rho = 1000.0
        return sqrt(g * k + (sigma / rho) * k * k * k)
    }

    /// Frequency of mode (n,m) in a dish of the given radius (metres).
    func omega(n: Int, m: Int, dishRadius: Double) -> Double {
        let j = zeros[n - minN][m - 1]
        return Self.dispersionOmega(k: j / max(dishRadius, 1e-3))
    }

    /// Project per-ring complex angular coefficients onto the mode templates.
    /// `coefRe`/`coefIm` are laid out [harmonic * rings + ring].
    ///
    /// For a mode cos(nθ)·J_n(kr) the coefficient c_n(r) = e^{iφ}·J_n(kr): one
    /// global phase from the pattern's orientation, sign flips at radial nodes.
    /// The complex dot with the signed template therefore accumulates coherently
    /// and its magnitude is orientation-invariant.
    func project(coefRe: [Float], coefIm: [Float]) -> [(n: Int, m: Int, energy: Double)] {
        var out: [(Int, Int, Double)] = []
        out.reserveCapacity((maxN - minN + 1) * maxM)
        let len = vDSP_Length(rowEnd - rowStart)

        for n in minN...maxN {
            let base = n * rings + rowStart
            for m in 1...maxM {
                let t = templates[n - minN][m - 1]
                var dr: Float = 0
                var di: Float = 0
                coefRe.withUnsafeBufferPointer { p in
                    vDSP_dotpr(p.baseAddress! + base, 1, t, 1, &dr, len)
                }
                coefIm.withUnsafeBufferPointer { p in
                    vDSP_dotpr(p.baseAddress! + base, 1, t, 1, &di, len)
                }
                out.append((n, m, Double(dr) * Double(dr) + Double(di) * Double(di)))
            }
        }
        return out
    }
}

import Accelerate

/// Angular spectrum of the polar image.
///
/// Each radial band is an independent ring of samples around the dish. A mode of
/// order n repeats n times around every ring, so we FFT each ring and average the
/// *magnitudes* across rings — incoherent averaging, because the phase drifts with
/// radius but n does not.
///
/// No window function: the angular axis is genuinely periodic (θ=2π is θ=0), so
/// the transform is exact and leakage-free.
final class AngularFFT {
    let angularBins: Int
    private let halfN: Int
    private let log2n: vDSP_Length
    private let setup: FFTSetup

    private var real: [Float]
    private var imag: [Float]
    private var band: [Float]
    private var mags: [Float]

    init?(angularBins: Int) {
        guard angularBins > 0, (angularBins & (angularBins - 1)) == 0 else { return nil }
        self.angularBins = angularBins
        self.halfN = angularBins / 2
        self.log2n = vDSP_Length(log2(Double(angularBins)))
        guard let setup = vDSP_create_fftsetup(log2n, FFTRadix(kFFTRadix2)) else { return nil }
        self.setup = setup
        self.real = [Float](repeating: 0, count: halfN)
        self.imag = [Float](repeating: 0, count: halfN)
        self.band = [Float](repeating: 0, count: angularBins)
        self.mags = [Float](repeating: 0, count: halfN)
    }

    deinit { vDSP_destroy_fftsetup(setup) }

    /// Everything one pass over the rings can give: the band-averaged global
    /// spectrum, per-zone spectra, and the complex coefficient of each low
    /// harmonic at every ring — the raw material for the Bessel projection.
    struct RingAnalysis {
        var spectrum: [Float]        // mean magnitude per harmonic, global band
        var zoneSpectra: [[Float]]   // same, per radial zone
        var coefRe: [Float]          // [harmonic * rings + ring], harmonics 0…maxCoefN
        var coefIm: [Float]
        var rings: Int
    }

    func analyze(polar: [Float], radialBins: Int,
                 zoneBands: [(start: Double, end: Double)],
                 maxCoefN: Int = 16,
                 bandStart: Double = 0.35, bandEnd: Double = 0.92) -> RingAnalysis {
        var result = RingAnalysis(
            spectrum: [Float](repeating: 0, count: halfN),
            zoneSpectra: zoneBands.map { _ in [Float](repeating: 0, count: halfN) },
            coefRe: [Float](repeating: 0, count: (maxCoefN + 1) * radialBins),
            coefIm: [Float](repeating: 0, count: (maxCoefN + 1) * radialBins),
            rings: radialBins
        )

        let g0 = max(1, Int(Double(radialBins) * bandStart))
        let g1 = min(radialBins, Int(Double(radialBins) * bandEnd))
        let zoneRows = zoneBands.map { band in
            (max(0, Int(Double(radialBins) * band.start)),
             min(radialBins, Int(Double(radialBins) * band.end)))
        }
        var globalCount = 0
        var zoneCounts = [Int](repeating: 0, count: zoneBands.count)

        for r in 0..<radialBins {
            let offset = r * angularBins
            for i in 0..<angularBins { band[i] = polar[offset + i] }

            var mean: Float = 0
            vDSP_meanv(band, 1, &mean, vDSP_Length(angularBins))
            var negMean = -mean
            vDSP_vsadd(band, 1, &negMean, &band, 1, vDSP_Length(angularBins))

            band.withUnsafeBufferPointer { bp in
                bp.baseAddress!.withMemoryRebound(to: DSPComplex.self, capacity: halfN) { cp in
                    real.withUnsafeMutableBufferPointer { rp in
                        imag.withUnsafeMutableBufferPointer { ip in
                            var split = DSPSplitComplex(realp: rp.baseAddress!, imagp: ip.baseAddress!)
                            vDSP_ctoz(cp, 2, &split, 1, vDSP_Length(halfN))
                            vDSP_fft_zrip(setup, &split, 1, log2n, FFTDirection(FFT_FORWARD))
                            ip.baseAddress![0] = 0
                            vDSP_zvabs(&split, 1, &mags, 1, vDSP_Length(halfN))
                        }
                    }
                }
            }

            for k in 0...maxCoefN {
                result.coefRe[k * radialBins + r] = real[k]
                result.coefIm[k * radialBins + r] = imag[k]
            }
            if r >= g0 && r < g1 {
                vDSP_vadd(result.spectrum, 1, mags, 1, &result.spectrum, 1, vDSP_Length(halfN))
                globalCount += 1
            }
            for (z, rows) in zoneRows.enumerated() where r >= rows.0 && r < rows.1 {
                result.zoneSpectra[z].withUnsafeMutableBufferPointer { p in
                    vDSP_vadd(p.baseAddress!, 1, mags, 1, p.baseAddress!, 1, vDSP_Length(halfN))
                }
                zoneCounts[z] += 1
            }
        }

        if globalCount > 0 {
            var s = Float(1) / Float(globalCount)
            vDSP_vsmul(result.spectrum, 1, &s, &result.spectrum, 1, vDSP_Length(halfN))
        }
        for z in zoneCounts.indices where zoneCounts[z] > 0 {
            var s = Float(1) / Float(zoneCounts[z])
            result.zoneSpectra[z].withUnsafeMutableBufferPointer { p in
                vDSP_vsmul(p.baseAddress!, 1, &s, p.baseAddress!, 1, vDSP_Length(halfN))
            }
        }
        return result
    }

    /// - Parameter polar: row-major, `angularBins` wide, `radialBins` tall.
    /// - Returns: mean magnitude per angular harmonic, index 0…halfN-1.
    func spectrum(polar: [Float], radialBins: Int, bandStart: Double = 0.35, bandEnd: Double = 0.92) -> [Float] {
        var accum = [Float](repeating: 0, count: halfN)
        let r0 = max(1, Int(Double(radialBins) * bandStart))
        let r1 = min(radialBins, Int(Double(radialBins) * bandEnd))
        guard r1 > r0 else { return accum }

        for r in r0..<r1 {
            let offset = r * angularBins
            for i in 0..<angularBins { band[i] = polar[offset + i] }

            // Remove the ring's mean, else DC swamps everything.
            var mean: Float = 0
            vDSP_meanv(band, 1, &mean, vDSP_Length(angularBins))
            var negMean = -mean
            vDSP_vsadd(band, 1, &negMean, &band, 1, vDSP_Length(angularBins))

            band.withUnsafeBufferPointer { bp in
                bp.baseAddress!.withMemoryRebound(to: DSPComplex.self, capacity: halfN) { cp in
                    real.withUnsafeMutableBufferPointer { rp in
                        imag.withUnsafeMutableBufferPointer { ip in
                            var split = DSPSplitComplex(realp: rp.baseAddress!, imagp: ip.baseAddress!)
                            vDSP_ctoz(cp, 2, &split, 1, vDSP_Length(halfN))
                            vDSP_fft_zrip(setup, &split, 1, log2n, FFTDirection(FFT_FORWARD))
                            // zrip packs Nyquist into imag[0]; zero it so bin 0 is pure DC.
                            ip.baseAddress![0] = 0
                            vDSP_zvabs(&split, 1, &mags, 1, vDSP_Length(halfN))
                        }
                    }
                }
            }
            vDSP_vadd(accum, 1, mags, 1, &accum, 1, vDSP_Length(halfN))
        }

        var scale = Float(1.0 / Float(r1 - r0))
        vDSP_vsmul(accum, 1, &scale, &accum, 1, vDSP_Length(halfN))
        return accum
    }

    /// Dominant harmonic in `[minN, maxN]`, refined to sub-bin resolution.
    ///
    /// n=0 is DC and n=1 is just the dish being off-centre, so both are skipped —
    /// a mis-centred ROI would otherwise read as a permanent 1-fold "mode".
    static func dominant(spectrum: [Float], minN: Int = 2, maxN: Int = 16) -> (n: Float, confidence: Float) {
        let hi = min(maxN, spectrum.count - 2)
        guard hi > minN else { return (0, 0) }

        var peak = minN
        for i in minN...hi where spectrum[i] > spectrum[peak] { peak = i }

        let y0 = spectrum[peak - 1], y1 = spectrum[peak], y2 = spectrum[peak + 1]
        guard y1 > 0 else { return (0, 0) }

        // Parabolic interpolation through the three points around the peak.
        let denom = y0 - 2 * y1 + y2
        let delta = denom != 0 ? 0.5 * (y0 - y2) / denom : 0
        let refined = Float(peak) + max(-0.5, min(0.5, delta))

        // Peakiness against the in-band mean.
        var sum: Float = 0
        var count: Float = 0
        for i in minN...hi { sum += spectrum[i]; count += 1 }
        let mean = count > 0 ? sum / count : 0
        let confidence = mean > 0 ? min((y1 / mean - 1) / 3, 1) : 0

        return (refined, max(0, confidence))
    }
}

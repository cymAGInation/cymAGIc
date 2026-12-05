import Foundation

struct Features {
    /// Angular symmetry order — the dominant rotational harmonic. Fractional,
    /// via parabolic interpolation of the spectral peak, because with acoustic
    /// coupling the pattern breathes by tenths rather than jumping whole modes.
    var n: Float = 0
    /// Sharpness of the angular peak relative to the noise floor. Low means the
    /// water is mid-transition and genuinely has no symmetry order.
    var confidence: Float = 0
    /// Mean absolute frame-to-frame change in the polar image.
    var agitation: Float = 0
    /// Frame-to-frame change per radial layer: inner, middle, rim.
    var zoneAgitation: [Float] = []
    /// Slow-tracking resting value of `n` — the carrier's baseline.
    var baselineN: Float = 0
    /// Deviation from rest. This is what the music actually moves.
    var deltaN: Float = 0
    var settled: Bool = false
}

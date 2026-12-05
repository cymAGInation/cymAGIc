import Foundation
import Metal
import Combine
import CoreGraphics
import Accelerate

/// Owns the polar transform and the angular spectrum. Runs at a fixed rate well
/// below the camera's — the water settles in hundreds of milliseconds, so there
/// is nothing to gain from analysing every frame.
final class Analyzer: ObservableObject {
    @Published private(set) var features = Features()
    @Published private(set) var spectrum: [Float] = []
    /// Per-layer angular spectra: inner, middle, rim. The global `spectrum`
    /// blends the whole dish; these keep the regions separate so different
    /// radii can disagree — and be heard disagreeing.
    @Published private(set) var zoneSpectra: [[Float]] = []

    /// Where each angular harmonic sits on the dish: the energy-weighted
    /// radius of its ring, and the phase that locates its arms. This is what
    /// lets the UI point at the pattern and say "this note comes from here."
    struct HarmonicPlacement {
        let n: Int
        let rNorm: Double    // 0 centre … 1 rim
        let phase: Double    // arm k sits at θ = (phase + 2πk) / n
    }
    @Published private(set) var placements: [Int: HarmonicPlacement] = [:]

    /// Physical rotation rate of each harmonic's pattern, rad/s, signed.
    /// A pattern turning by α shifts harmonic n's phase by n·α, so this is
    /// dφ/dt ÷ n — the actual spin of the arms you can see.
    @Published private(set) var rotations: [Int: Double] = [:]

    /// The dish's standing-wave modes (n arms × m rings), strongest first,
    /// energies normalised to the strongest. This is the actual geometry —
    /// the coexisting shapes — not a spatial partition.
    @Published private(set) var modes: [DetectedMode] = []
    /// Full grid for display: [n - 2][m - 1], normalised 0…1.
    @Published private(set) var modeEnergies: [[Float]] = []

    /// Dish diameter in cm. Physical, not cosmetic: the dispersion relation is
    /// not a power law, so the size sets the *interval ratios* between modes,
    /// not just the register.
    @Published var dishDiameterCm: Double = 10

    /// Radial bands as fractions of the dish radius. Inner starts at 10%
    /// because the polar transform is degenerate near the centre.
    static let zoneBands: [(start: Double, end: Double)] = [
        (0.10, 0.38), (0.38, 0.66), (0.66, 0.92),
    ]

    /// Displayed by PolarMetalView. Written by the analysis pass.
    private(set) var polarTexture: MTLTexture?

    var center = CGPoint(x: 0.5, y: 0.5)
    var radius: CGFloat = 0.30

    /// Time constant for the resting-state tracker, in seconds. Long, because it
    /// must follow evaporation and thermal drift without following the music.
    var baselineTau: Double = 8.0
    /// Deviation gain. Acoustic coupling is weak, so ΔN is small and needs lifting.
    var deviationGain: Float = 1.0
    /// Scales raw frame-to-frame change into the 0…1 agitation reading. Ripple
    /// amplitude depends entirely on lighting and water depth, so there is no
    /// sensible fixed value — this is a calibration knob, not a preference.
    @Published var motionGain: Float = 12
    /// Smoothing on agitation. 0 = raw per-frame (twitchy), 1 = frozen.
    @Published var motionSmoothing: Float = 0.35

    /// The living contour, unit dish coordinates. Empty when morph is off.
    @Published private(set) var contour: [SIMD2<Float>] = []
    var morphEnabled = false
    var morphSense: Float = 0.5

    /// β₁ persistent homology — enclosed loops (cells) of the pattern.
    @Published private(set) var b1: Int = 0
    @Published private(set) var loopBars: [SIMD2<Float>] = []
    @Published private(set) var loops: [LoopTracker.Loop] = []
    var loopEnabled = false
    var loopFloor: Float = 0.15
    /// Track bright-ridge nodes instead of enclosed loops. Same downstream shape.
    var nodeMode = false

    /// The Delaunay hypergraph over the pattern's peaks, and whether to build it.
    @Published private(set) var mesh = Mesh()
    var meshEnabled = false

    private let frames: FrameStore
    private let queue = DispatchQueue(label: "org.galaxyfrog.cymagic.analysis")
    private var fft: AngularFFT?
    private var basis: ModalBasis?
    private let snake = SnakeTracker()
    private let loopTracker = LoopTracker()
    private let nodeTracker = NodeTracker()
    private var timer: Timer?
    private var busy = false

    private var angularBins = 0
    private var radialBins = 0
    private var scratch: [Float] = []
    private var previous: [Float]?
    private var baseline: Float?
    private var settledFrames = 0
    private var smoothedAgitation: Float = 0
    /// EMA state for placements: radius, and the phase as a unit vector so the
    /// smoothing survives wrap-around.
    private var smoothR: [Int: Double] = [:]
    private var smoothPhase: [Int: SIMD2<Double>] = [:]
    private var prevPhase: [Int: Double] = [:]
    private var smoothRotation: [Int: Double] = [:]
    /// Un-gained frame difference. Surfaced so the motion gain can be set against
    /// a real number instead of guessed.
    @Published private(set) var rawMotion: Float = 0

    private let rate = 1.0 / 30.0

    init(frames: FrameStore) {
        self.frames = frames
    }

    func configure(angularBins: Int, radialBins: Int) {
        guard angularBins != self.angularBins || radialBins != self.radialBins else { return }
        self.angularBins = angularBins
        self.radialBins = radialBins
        polarTexture = GPU.shared.makePolarTexture(angularBins: angularBins, radialBins: radialBins)
        fft = AngularFFT(angularBins: angularBins)
        basis = ModalBasis(rings: radialBins)
        scratch = [Float](repeating: 0, count: angularBins * radialBins)
        previous = nil
        baseline = nil
    }

    func start() {
        guard timer == nil else { return }
        let t = Timer(timeInterval: rate, repeats: true) { [weak self] _ in self?.tick() }
        RunLoop.main.add(t, forMode: .common)
        timer = t
    }

    func stop() {
        timer?.invalidate()
        timer = nil
    }

    private func tick() {
        guard !busy,
              let src = frames.texture,
              let polar = polarTexture,
              let cb = GPU.shared.queue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else { return }
        busy = true

        var params = PolarParams(
            centerPx: SIMD2(Float(center.x) * Float(src.width),
                            Float(center.y) * Float(src.height)),
            radiusPx: Float(radius) * Float(src.width)
        )

        enc.setComputePipelineState(GPU.shared.polarPipeline)
        enc.setTexture(src, index: 0)
        enc.setTexture(polar, index: 1)
        enc.setBytes(&params, length: MemoryLayout<PolarParams>.stride, index: 0)
        let tg = MTLSize(width: 16, height: 16, depth: 1)
        let groups = MTLSize(width: (polar.width + 15) / 16,
                             height: (polar.height + 15) / 16,
                             depth: 1)
        enc.dispatchThreadgroups(groups, threadsPerThreadgroup: tg)
        enc.endEncoding()

        cb.addCompletedHandler { [weak self] _ in
            guard let self else { return }
            self.queue.async { self.analyse(polar) }
        }
        cb.commit()
    }

    private func analyse(_ polar: MTLTexture) {
        defer { busy = false }
        guard let fft else { return }

        let w = polar.width, h = polar.height
        let region = MTLRegionMake2D(0, 0, w, h)
        scratch.withUnsafeMutableBytes { raw in
            polar.getBytes(raw.baseAddress!, bytesPerRow: w * MemoryLayout<Float>.size,
                           from: region, mipmapLevel: 0)
        }

        let analysis = fft.analyze(polar: scratch, radialBins: h, zoneBands: Analyzer.zoneBands)

        var snakePoints: [SIMD2<Float>] = []
        if morphEnabled {
            snake.update(polar: scratch, angularBins: w, radialBins: h, sense: morphSense)
            snakePoints = snake.points
        }

        // Bright-ridge peaks feed both the node display and the hypergraph mesh.
        var nodePeaks: [LoopTracker.Loop] = []
        if meshEnabled || (loopEnabled && nodeMode) {
            nodeTracker.update(polar: scratch, angularBins: w, radialBins: h,
                               k: 0.2 + loopFloor * 3)
            nodePeaks = nodeTracker.nodes
        }

        var loopCount = 0
        var loopBarsOut: [SIMD2<Float>] = []
        var loopsOut: [LoopTracker.Loop] = []
        if loopEnabled {
            if nodeMode {
                loopsOut = nodePeaks
                loopCount = loopsOut.count
            } else {
                loopTracker.update(polar: scratch, angularBins: w, radialBins: h, floor: loopFloor)
                loopCount = loopTracker.b1
                loopBarsOut = Array(loopTracker.bars.prefix(48))
                loopsOut = loopTracker.loops
            }
        }

        var meshOut = Mesh()
        if meshEnabled {
            // O(n²) triangulation — cap vertices for a steady frame rate.
            let pts = nodePeaks.prefix(60).map {
                SIMD2<Double>(cos($0.theta) * $0.rNorm, sin($0.theta) * $0.rNorm)
            }
            meshOut = Delaunay.triangulate(Array(pts))
        }
        let spec = analysis.spectrum
        let zones = analysis.zoneSpectra
        let (n, confidence) = AngularFFT.dominant(spectrum: spec)

        // Locate each harmonic on the dish. Radius is the magnitude-weighted
        // mean ring; phase comes from the strongest ring's coefficient
        // (arg X[n] = −φ for a cos(nθ−φ) component, so arms sit at
        // θ = (−arg + 2πk)/n).
        var placed: [Int: HarmonicPlacement] = [:]
        do {
            let rings = analysis.rings
            let p0 = max(1, Int(Double(rings) * 0.08))
            let p1 = min(rings, Int(Double(rings) * 0.95))
            for harmonic in 2...16 {
                var sumM = 0.0, sumMR = 0.0
                var bestRow = p0
                var bestM = -1.0
                for row in p0..<p1 {
                    let re = Double(analysis.coefRe[harmonic * rings + row])
                    let im = Double(analysis.coefIm[harmonic * rings + row])
                    let m = (re * re + im * im).squareRoot()
                    sumM += m
                    sumMR += m * (Double(row) + 0.5) / Double(rings)
                    if m > bestM { bestM = m; bestRow = row }
                }
                guard sumM > 0 else { continue }
                let rawR = sumMR / sumM
                let re = Double(analysis.coefRe[harmonic * rings + bestRow])
                let im = Double(analysis.coefIm[harmonic * rings + bestRow])
                let rawPhase = -atan2(im, re)
                let vec = SIMD2(cos(rawPhase), sin(rawPhase))

                let alpha = 0.25
                let r = (smoothR[harmonic] ?? rawR) * (1 - alpha) + rawR * alpha
                var v = (smoothPhase[harmonic] ?? vec) * (1 - alpha) + vec * alpha
                if (v.x * v.x + v.y * v.y).squareRoot() < 1e-6 { v = vec }
                smoothR[harmonic] = r
                smoothPhase[harmonic] = v
                let phase = atan2(v.y, v.x)
                placed[harmonic] = HarmonicPlacement(n: harmonic, rNorm: r,
                                                     phase: phase)

                // Spin: unwrapped phase step per tick → rad/s, ÷ n for the
                // physical rotation of the arms. EMA'd; it's a derivative of
                // an already-noisy angle.
                if let prev = prevPhase[harmonic] {
                    var d = phase - prev
                    if d > .pi { d -= 2 * .pi }
                    if d < -.pi { d += 2 * .pi }
                    let rawRate = d / rate / Double(harmonic)
                    let old = smoothRotation[harmonic] ?? 0
                    smoothRotation[harmonic] = old * 0.85 + rawRate * 0.15
                }
                prevPhase[harmonic] = phase
            }
        }
        let spins = smoothRotation

        // Project onto the dish's eigenbasis: which (arms × rings) shapes are
        // actually present, and how strongly.
        var detected: [DetectedMode] = []
        var grid: [[Float]] = []
        if let basis {
            let raw = basis.project(coefRe: analysis.coefRe, coefIm: analysis.coefIm)
            let peakE = max(raw.map(\.energy).max() ?? 0, 1e-12)
            let radius = dishDiameterCm / 200.0   // cm diameter → m radius
            let omegaRef = basis.omega(n: basis.minN, m: 1, dishRadius: radius)
            grid = Array(repeating: [Float](repeating: 0, count: basis.maxM),
                         count: basis.maxN - basis.minN + 1)
            for entry in raw {
                let e = Float(entry.energy / peakE)
                grid[entry.n - basis.minN][entry.m - 1] = e
                let omega = basis.omega(n: entry.n, m: entry.m, dishRadius: radius)
                detected.append(DetectedMode(
                    n: entry.n, m: entry.m, energy: e, omega: omega,
                    pitchSemitones: 12 * log2(omega / omegaRef)))
            }
            detected.sort { $0.energy > $1.energy }
        }

        var agitation: Float = 0
        var raw: Float = 0
        var zoneAgit = [Float](repeating: 0, count: Analyzer.zoneBands.count)
        if let prev = previous, prev.count == scratch.count {
            var diff = [Float](repeating: 0, count: scratch.count)
            vDSP_vsub(prev, 1, scratch, 1, &diff, 1, vDSP_Length(scratch.count))
            var mean: Float = 0
            vDSP_meamgv(diff, 1, &mean, vDSP_Length(diff.count))
            raw = mean
            agitation = min(mean * motionGain, 1)
            let s = min(max(motionSmoothing, 0), 0.98)
            agitation = smoothedAgitation * s + agitation * (1 - s)
            smoothedAgitation = agitation

            // Same measure per layer: rows are contiguous, so each band is a
            // slice of the diff buffer.
            for (i, band) in Analyzer.zoneBands.enumerated() {
                let r0 = max(0, Int(Double(h) * band.start))
                let r1 = min(h, Int(Double(h) * band.end))
                guard r1 > r0 else { continue }
                var m: Float = 0
                diff.withUnsafeBufferPointer { p in
                    vDSP_meamgv(p.baseAddress! + r0 * w, 1, &m, vDSP_Length((r1 - r0) * w))
                }
                zoneAgit[i] = min(m * motionGain, 1)
            }
        }
        previous = scratch

        // Track the carrier's resting state slowly; anything faster than this is
        // the music, and that is the signal.
        var f = Features()
        if confidence > 0.15 {
            let alpha = Float(rate / baselineTau)
            baseline = baseline.map { $0 + (n - $0) * alpha } ?? n
        }
        f.n = n
        f.confidence = confidence
        f.agitation = agitation
        f.zoneAgitation = zoneAgit
        f.baselineN = baseline ?? n
        f.deltaN = (n - (baseline ?? n)) * deviationGain

        settledFrames = agitation < 0.06 ? settledFrames + 1 : 0
        f.settled = settledFrames >= 4

        DispatchQueue.main.async {
            // Spectrum first: subscribers keyed on `features` must see a spectrum
            // from the same frame, not the previous one.
            self.rawMotion = raw
            self.spectrum = spec
            self.zoneSpectra = zones
            self.modes = detected
            self.modeEnergies = grid
            self.placements = placed
            self.rotations = spins
            self.contour = snakePoints
            self.b1 = loopCount
            self.loopBars = loopBarsOut
            self.loops = loopsOut
            self.mesh = meshOut
            self.features = f
        }
    }
}

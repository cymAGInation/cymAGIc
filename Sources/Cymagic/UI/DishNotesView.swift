import SwiftUI
import MetalKit
import simd

/// Live copy of the dish, zoomed to the ROI, with each sounding voice drawn
/// where it physically lives: an n-armed harmonic gets n dots sitting on its
/// arms (angle from the FFT phase, radius from its energy-weighted ring),
/// in the same colour the trace view uses. Dots pulse when their note fires.
struct DishNotesPanel: View {
    @EnvironmentObject var state: AppState
    @ObservedObject var analyzer: Analyzer
    @ObservedObject var mapper: PolyMapper
    @ObservedObject var morph: MorphMapper
    let frames: FrameStore

    /// Crop side = this × ROI radius; also fixes the on-screen dish scale.
    static let cropFactor: CGFloat = 2.3

    var body: some View {
        ZStack {
            CroppedDishView(frames: frames, center: state.roiCenter, radius: state.roiRadius)
            noteOverlay
        }
        .aspectRatio(1, contentMode: .fit)
        .background(Color.black)
    }

    private var noteOverlay: some View {
        Canvas { ctx, size in
            let mid = CGPoint(x: size.width / 2, y: size.height / 2)
            let dishR = size.width / Self.cropFactor
            let now = Date()

            // Hypergraph: the Delaunay mesh over the peaks. Edge brightness rides
            // the regularity — a crystalline (consonant) mesh glows, chaos dims.
            if state.showMesh {
                let mesh = analyzer.mesh
                func place(_ p: SIMD2<Double>) -> CGPoint {
                    CGPoint(x: mid.x + dishR * CGFloat(p.x), y: mid.y + dishR * CGFloat(p.y))
                }
                let glow = 0.2 + 0.7 * analyzer.mesh.regularity
                for e in mesh.edges {
                    var path = Path()
                    path.move(to: place(mesh.points[e.x]))
                    path.addLine(to: place(mesh.points[e.y]))
                    ctx.stroke(path, with: .color(.cyan.opacity(glow * 0.5)), lineWidth: 0.8)
                }
                for p in mesh.points {
                    let q = place(p)
                    ctx.fill(Path(ellipseIn: CGRect(x: q.x - 2, y: q.y - 2, width: 4, height: 4)),
                             with: .color(.cyan.opacity(0.9)))
                }
            }

            // Structure overlay: bright-ridge nodes as filled dots (they sit on
            // the caustics), or β₁ cells as rings (they mark enclosed regions).
            for loop in analyzer.loops {
                let p = CGPoint(x: mid.x + dishR * CGFloat(loop.rNorm * cos(loop.theta)),
                                y: mid.y + dishR * CGFloat(loop.rNorm * sin(loop.theta)))
                if state.nodeMode {
                    let dr: CGFloat = 2.5
                    ctx.fill(Path(ellipseIn: CGRect(x: p.x - dr, y: p.y - dr,
                                                    width: 2 * dr, height: 2 * dr)),
                             with: .color(.green.opacity(0.9)))
                } else {
                    let lr = 4 + 12 * CGFloat(min(max(loop.persistence, 0), 1))
                    ctx.stroke(Path(ellipseIn: CGRect(x: p.x - lr, y: p.y - lr,
                                                      width: 2 * lr, height: 2 * lr)),
                               with: .color(.cyan.opacity(0.8)), lineWidth: 1.5)
                }
            }

            // MORPH: the living contour draped over the pattern, and the reader
            // beads crawling along it. Beads flash as their note fires.
            if morph.enabled, analyzer.contour.count > 2 {
                var loop = Path()
                let pts = analyzer.contour
                func place(_ p: SIMD2<Float>) -> CGPoint {
                    CGPoint(x: mid.x + dishR * CGFloat(p.x),
                            y: mid.y + dishR * CGFloat(p.y))
                }
                loop.move(to: place(pts[0]))
                for p in pts.dropFirst() { loop.addLine(to: place(p)) }
                loop.closeSubpath()
                ctx.fill(loop, with: .color(.white.opacity(0.05)))
                ctx.stroke(loop, with: .color(.white.opacity(0.75)), lineWidth: 1.5)

                for bead in morph.beads {
                    let p = place(bead.pos)
                    let hue = Double(bead.id) / Double(max(morph.beads.count, 1)) * 0.8
                    let color = Color(hue: hue, saturation: 0.7, brightness: 1.0)
                    let br: CGFloat = bead.fired ? 7 : 4
                    ctx.fill(Path(ellipseIn: CGRect(x: p.x - br, y: p.y - br,
                                                    width: 2 * br, height: 2 * br)),
                             with: .color(color.opacity(bead.fired ? 1.0 : 0.8)))
                }
            }

            for voice in mapper.voices where voice.sounding {
                guard let place = analyzer.placements[voice.n] else { continue }
                let color = Color(hue: Double(voice.n - 2) / 14.0 * 0.75,
                                  saturation: 0.65, brightness: 0.95)

                // Pulse on the most recent firing of this voice.
                let lastFire = mapper.trace.last(where: { $0.n == voice.n })?.time
                let age = lastFire.map { now.timeIntervalSince($0) } ?? 10
                let pulse = max(0, 1 - age / 0.35)

                let r = dishR * CGFloat(place.rNorm)

                // The ring this harmonic lives on.
                ctx.stroke(
                    Path(ellipseIn: CGRect(x: mid.x - r, y: mid.y - r,
                                           width: 2 * r, height: 2 * r)),
                    with: .color(color.opacity(0.18 + 0.2 * pulse)),
                    lineWidth: 1
                )

                // One dot per arm.
                for k in 0..<voice.n {
                    let theta = (place.phase + 2 * .pi * Double(k)) / Double(voice.n)
                    let p = CGPoint(x: mid.x + r * CGFloat(cos(theta)),
                                    y: mid.y + r * CGFloat(sin(theta)))
                    let dotR = 3.5 + 3.5 * pulse
                    ctx.fill(
                        Path(ellipseIn: CGRect(x: p.x - dotR, y: p.y - dotR,
                                               width: 2 * dotR, height: 2 * dotR)),
                        with: .color(color.opacity(0.55 + 0.45 * pulse))
                    )
                }
            }
        }
        .allowsHitTesting(false)
    }
}

/// Metal view blitting a square crop around the ROI from the camera texture.
struct CroppedDishView: NSViewRepresentable {
    let frames: FrameStore
    var center: CGPoint
    var radius: CGFloat

    func makeCoordinator() -> Coordinator { Coordinator(frames: frames) }

    func makeNSView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero, device: GPU.shared.device)
        view.colorPixelFormat = .bgra8Unorm
        view.framebufferOnly = true
        view.preferredFramesPerSecond = 60
        view.isPaused = false
        view.enableSetNeedsDisplay = false
        view.delegate = context.coordinator
        return view
    }

    func updateNSView(_ view: MTKView, context: Context) {
        context.coordinator.center = center
        context.coordinator.radius = radius
    }

    final class Coordinator: NSObject, MTKViewDelegate {
        let frames: FrameStore
        var center = CGPoint(x: 0.5, y: 0.5)
        var radius: CGFloat = 0.3

        init(frames: FrameStore) { self.frames = frames }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

        func draw(in view: MTKView) {
            guard let src = frames.texture,
                  let drawable = view.currentDrawable,
                  let pass = view.currentRenderPassDescriptor,
                  let cb = GPU.shared.queue.makeCommandBuffer(),
                  let enc = cb.makeRenderCommandEncoder(descriptor: pass) else { return }

            let texW = CGFloat(src.width)
            let texH = CGFloat(src.height)
            let sidePx = DishNotesPanel.cropFactor * radius * texW
            var params = CropParams(
                origin: SIMD2(Float((center.x * texW - sidePx / 2) / texW),
                              Float((center.y * texH - sidePx / 2) / texH)),
                size: SIMD2(Float(sidePx / texW), Float(sidePx / texH))
            )

            enc.setRenderPipelineState(GPU.shared.cropBlitPipeline)
            enc.setFragmentTexture(src, index: 0)
            enc.setFragmentBytes(&params, length: MemoryLayout<CropParams>.stride, index: 0)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()
            cb.present(drawable)
            cb.commit()
        }
    }
}

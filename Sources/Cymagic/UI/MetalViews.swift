import SwiftUI
import MetalKit

/// Live camera passthrough.
struct PreviewMetalView: NSViewRepresentable {
    let frames: FrameStore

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

    func updateNSView(_ view: MTKView, context: Context) {}

    final class Coordinator: NSObject, MTKViewDelegate {
        let frames: FrameStore
        init(frames: FrameStore) { self.frames = frames }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

        func draw(in view: MTKView) {
            guard let src = frames.texture,
                  let drawable = view.currentDrawable,
                  let pass = view.currentRenderPassDescriptor,
                  let cb = GPU.shared.queue.makeCommandBuffer(),
                  let enc = cb.makeRenderCommandEncoder(descriptor: pass) else { return }
            enc.setRenderPipelineState(GPU.shared.blitPipeline)
            enc.setFragmentTexture(src, index: 0)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()
            cb.present(drawable)
            cb.commit()
        }
    }
}

/// The dish, unrolled: x is angle (0…2π), y is radius (centre → rim).
/// Displays whatever the Analyzer last wrote — the transform itself runs there,
/// so the image on screen is exactly the data the FFT saw.
struct PolarMetalView: NSViewRepresentable {
    let analyzer: Analyzer

    func makeCoordinator() -> Coordinator { Coordinator(analyzer: analyzer) }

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

    func updateNSView(_ view: MTKView, context: Context) {}

    final class Coordinator: NSObject, MTKViewDelegate {
        let analyzer: Analyzer
        init(analyzer: Analyzer) { self.analyzer = analyzer }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

        func draw(in view: MTKView) {
            guard let polar = analyzer.polarTexture,
                  let drawable = view.currentDrawable,
                  let pass = view.currentRenderPassDescriptor,
                  let cb = GPU.shared.queue.makeCommandBuffer(),
                  let enc = cb.makeRenderCommandEncoder(descriptor: pass) else { return }
            enc.setRenderPipelineState(GPU.shared.grayPipeline)
            enc.setFragmentTexture(polar, index: 0)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()
            cb.present(drawable)
            cb.commit()
        }
    }
}

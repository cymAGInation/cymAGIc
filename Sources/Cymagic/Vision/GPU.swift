import Metal
import MetalKit

struct PolarParams {
    var centerPx: SIMD2<Float>
    var radiusPx: Float
    var pad: Float = 0
}

struct CropParams {
    var origin: SIMD2<Float>
    var size: SIMD2<Float>
}

/// Device, queue, and pipelines. Shaders are compiled from source at launch so
/// the package stays a plain SwiftPM executable.
final class GPU {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let library: MTLLibrary

    let blitPipeline: MTLRenderPipelineState
    let grayPipeline: MTLRenderPipelineState
    let cropBlitPipeline: MTLRenderPipelineState
    let polarPipeline: MTLComputePipelineState

    static let shared: GPU = {
        do { return try GPU() }
        catch { fatalError("Metal init failed: \(error)") }
    }()

    private init() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw NSError(domain: "Cymagic", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "no Metal device"])
        }
        guard let queue = device.makeCommandQueue() else {
            throw NSError(domain: "Cymagic", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "no command queue"])
        }
        let lib = try device.makeLibrary(source: Shaders.source, options: nil)

        self.device = device
        self.queue = queue
        self.library = lib

        func renderPipeline(fragment: String) throws -> MTLRenderPipelineState {
            let d = MTLRenderPipelineDescriptor()
            d.vertexFunction = lib.makeFunction(name: "vsQuad")
            d.fragmentFunction = lib.makeFunction(name: fragment)
            d.colorAttachments[0].pixelFormat = .bgra8Unorm
            return try device.makeRenderPipelineState(descriptor: d)
        }

        self.blitPipeline = try renderPipeline(fragment: "fsBlit")
        self.grayPipeline = try renderPipeline(fragment: "fsGray")
        self.cropBlitPipeline = try renderPipeline(fragment: "fsBlitCrop")

        guard let polarFn = lib.makeFunction(name: "polarTransform") else {
            throw NSError(domain: "Cymagic", code: 3,
                          userInfo: [NSLocalizedDescriptionKey: "polarTransform missing"])
        }
        self.polarPipeline = try device.makeComputePipelineState(function: polarFn)
    }

    func makePolarTexture(angularBins: Int, radialBins: Int) -> MTLTexture? {
        let d = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Float,
            width: angularBins,
            height: radialBins,
            mipmapped: false
        )
        d.usage = [.shaderRead, .shaderWrite]
        // .shared so the CPU can read the polar image back for the FFT. Zero-copy
        // on Apple silicon.
        d.storageMode = .shared
        return device.makeTexture(descriptor: d)
    }
}

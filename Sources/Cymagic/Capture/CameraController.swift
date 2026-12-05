import AVFoundation
import Metal
import CoreVideo
import Combine

struct CameraDeviceInfo: Identifiable, Hashable {
    let id: String
    let name: String
}

final class CameraController: NSObject, ObservableObject {
    @Published private(set) var devices: [CameraDeviceInfo] = []
    @Published var selectedDeviceID: String? { didSet { if oldValue != selectedDeviceID { restart() } } }
    @Published private(set) var status: String = "idle"
    @Published private(set) var resolution: String = "—"
    /// Preview aspect, so the ROI overlay's normalised coords land on the texture.
    @Published private(set) var aspect: CGFloat = 16.0 / 9.0

    let frames = FrameStore()

    private let session = AVCaptureSession()
    private let output = AVCaptureVideoDataOutput()
    private let queue = DispatchQueue(label: "org.galaxyfrog.cymagic.capture")
    private let metal: MTLDevice
    private var textureCache: CVMetalTextureCache?

    init(metal: MTLDevice) {
        self.metal = metal
        super.init()
        CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, metal, nil, &textureCache)
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: queue)
        refreshDevices()
    }

    func refreshDevices() {
        var types: [AVCaptureDevice.DeviceType] = [.builtInWideAngleCamera, .external]
        if #available(macOS 14.0, *) { types.append(.continuityCamera) }
        let found = AVCaptureDevice.DiscoverySession(
            deviceTypes: types, mediaType: .video, position: .unspecified
        ).devices
        devices = found.map { CameraDeviceInfo(id: $0.uniqueID, name: $0.localizedName) }
        if selectedDeviceID == nil { selectedDeviceID = devices.first?.id }
    }

    func start() {
        AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
            DispatchQueue.main.async {
                guard let self else { return }
                guard granted else { self.status = "camera access denied"; return }
                self.configureAndRun()
            }
        }
    }

    private func restart() {
        guard session.isRunning || selectedDeviceID != nil else { return }
        queue.async { [weak self] in self?.session.stopRunning() }
        DispatchQueue.main.async { [weak self] in self?.configureAndRun() }
    }

    private func configureAndRun() {
        guard let id = selectedDeviceID,
              let device = AVCaptureDevice(uniqueID: id) else {
            status = "no camera"
            return
        }

        session.beginConfiguration()
        for input in session.inputs { session.removeInput(input) }
        if !session.outputs.contains(output), session.canAddOutput(output) { session.addOutput(output) }

        do {
            let input = try AVCaptureDeviceInput(device: device)
            guard session.canAddInput(input) else {
                session.commitConfiguration()
                status = "cannot add input"
                return
            }
            session.addInput(input)
        } catch {
            session.commitConfiguration()
            status = "error: \(error.localizedDescription)"
            return
        }

        // Prefer the highest frame rate available at a sane resolution. The water
        // is slow, but a fast shutter freezes the ripple instead of smearing it.
        if let best = bestFormat(for: device) {
            try? device.lockForConfiguration()
            device.activeFormat = best.format
            device.activeVideoMinFrameDuration = CMTime(value: 1, timescale: CMTimeScale(best.fps))
            device.unlockForConfiguration()
        }

        session.commitConfiguration()

        let dims = CMVideoFormatDescriptionGetDimensions(device.activeFormat.formatDescription)
        let fps = device.activeVideoMinFrameDuration.timescale
        resolution = "\(dims.width)×\(dims.height) @ \(fps)fps"
        if dims.height > 0 { aspect = CGFloat(dims.width) / CGFloat(dims.height) }
        status = "running — \(device.localizedName)"

        queue.async { [weak self] in self?.session.startRunning() }
    }

    private func bestFormat(for device: AVCaptureDevice) -> (format: AVCaptureDevice.Format, fps: Double)? {
        var best: (AVCaptureDevice.Format, Double)?
        for format in device.formats {
            let dims = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
            guard dims.width >= 640, dims.width <= 1920 else { continue }
            guard let range = format.videoSupportedFrameRateRanges.max(by: { $0.maxFrameRate < $1.maxFrameRate }) else { continue }
            let score = range.maxFrameRate
            if best == nil || score > best!.1 { best = (format, range.maxFrameRate) }
        }
        return best.map { ($0.0, $0.1) }
    }
}

extension CameraController: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput,
                       didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let cache = textureCache,
              let pixels = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }

        let w = CVPixelBufferGetWidth(pixels)
        let h = CVPixelBufferGetHeight(pixels)

        var cvTexture: CVMetalTexture?
        let result = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault, cache, pixels, nil, .bgra8Unorm, w, h, 0, &cvTexture
        )
        guard result == kCVReturnSuccess,
              let cvTexture,
              let texture = CVMetalTextureGetTexture(cvTexture) else { return }

        frames.set(texture, backing: cvTexture)
    }
}

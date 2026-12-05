import Metal
import CoreVideo

/// Latest camera frame as a Metal texture, handed from the capture queue to the
/// render loop. The CVMetalTexture must outlive the MTLTexture derived from it,
/// so both are retained together.
final class FrameStore: @unchecked Sendable {
    private let lock = NSLock()
    private var _texture: MTLTexture?
    private var _backing: CVMetalTexture?
    private var _count: UInt64 = 0

    func set(_ texture: MTLTexture, backing: CVMetalTexture) {
        lock.lock()
        _texture = texture
        _backing = backing
        _count &+= 1
        lock.unlock()
    }

    var texture: MTLTexture? {
        lock.lock(); defer { lock.unlock() }
        return _texture
    }

    var frameCount: UInt64 {
        lock.lock(); defer { lock.unlock() }
        return _count
    }
}

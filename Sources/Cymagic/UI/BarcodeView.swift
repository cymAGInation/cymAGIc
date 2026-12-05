import SwiftUI
import simd

/// Loops drawn on the live camera, mapped through the ROI circle so they sit on
/// the actual cells of the pattern. Radius ∝ persistence.
struct LoopsOnCamera: View {
    let loops: [LoopTracker.Loop]
    let center: CGPoint
    let radius: CGFloat

    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width, h = geo.size.height
            let cx = center.x * w, cy = center.y * h
            let rad = radius * w
            Canvas { ctx, _ in
                for loop in loops {
                    let px = cx + rad * CGFloat(loop.rNorm * cos(loop.theta))
                    let py = cy + rad * CGFloat(loop.rNorm * sin(loop.theta))
                    let lr = 3 + 16 * CGFloat(min(max(loop.persistence, 0), 1))
                    let rect = CGRect(x: px - lr, y: py - lr, width: 2 * lr, height: 2 * lr)
                    ctx.fill(Path(ellipseIn: rect), with: .color(.cyan.opacity(0.18)))
                    ctx.stroke(Path(ellipseIn: rect),
                               with: .color(.cyan.opacity(0.95)), lineWidth: 2)
                }
            }
        }
        .allowsHitTesting(false)
    }
}

/// The β₁ persistence barcode — one horizontal bar per enclosed loop, spanning
/// its birth→death in luminance. Long bars are real cells; short bars near the
/// bottom are noise. The same diagram the browser reference draws from its
/// Ripser server, here from the native tracker.
struct BarcodeView: View {
    let bars: [SIMD2<Float>]     // (birth, death)
    let floor: Float

    var body: some View {
        Canvas { ctx, size in
            guard !bars.isEmpty else { return }
            let rowH = min(6.0, size.height / CGFloat(max(bars.count, 1)))
            for (i, b) in bars.enumerated() {
                let y = CGFloat(i) * rowH
                guard y < size.height else { break }
                let x0 = CGFloat(min(max(b.x, 0), 1)) * size.width
                let x1 = CGFloat(min(max(b.y, 0), 1)) * size.width
                let significant = (b.y - b.x) >= floor
                let rect = CGRect(x: x0, y: y + 0.5, width: max(x1 - x0, 1), height: rowH - 1)
                ctx.fill(Path(rect),
                         with: .color(significant ? .cyan : Color.secondary.opacity(0.4)))
            }
        }
        .background(Color.black)
    }
}

import SwiftUI

/// Draggable dish boundary. Drag the ring to move the centre, drag the handle to
/// resize. Everything is normalised, so it survives window resizes and maps
/// straight onto the camera texture.
struct ROIOverlay: View {
    @Binding var center: CGPoint
    @Binding var radius: CGFloat

    @State private var centerAtDragStart: CGPoint?
    @State private var radiusAtDragStart: CGFloat?

    var body: some View {
        GeometryReader { geo in
            let size = geo.size
            let c = CGPoint(x: center.x * size.width, y: center.y * size.height)
            let r = radius * size.width

            ZStack {
                spokes(c: c, r: r)
                ring(c: c, r: r, size: size)
                crosshair(c: c)
                handle(c: c, r: r, size: size)
            }
        }
    }

    /// A rough symmetry guide while you line the dish up.
    private func spokes(c: CGPoint, r: CGFloat) -> some View {
        Path { p in
            for i in 0..<12 {
                let a: CGFloat = (CGFloat(i) / 12.0) * 2.0 * CGFloat.pi
                let ca: CGFloat = cos(a)
                let sa: CGFloat = sin(a)
                let inner = CGPoint(x: c.x + ca * r * 0.12, y: c.y + sa * r * 0.12)
                let outer = CGPoint(x: c.x + ca * r, y: c.y + sa * r)
                p.move(to: inner)
                p.addLine(to: outer)
            }
        }
        .stroke(Color.green.opacity(0.18), lineWidth: 1)
        .allowsHitTesting(false)
    }

    private func ring(c: CGPoint, r: CGFloat, size: CGSize) -> some View {
        let drag = DragGesture()
            .onChanged { v in
                if centerAtDragStart == nil { centerAtDragStart = center }
                guard let s = centerAtDragStart else { return }
                let nx = s.x + v.translation.width / size.width
                let ny = s.y + v.translation.height / size.height
                center = CGPoint(x: min(max(nx, 0), 1), y: min(max(ny, 0), 1))
            }
            .onEnded { _ in centerAtDragStart = nil }

        return Circle()
            .strokeBorder(Color.green.opacity(0.9), lineWidth: 2)
            .frame(width: r * 2, height: r * 2)
            .contentShape(Circle())
            .position(c)
            .gesture(drag)
    }

    private func crosshair(c: CGPoint) -> some View {
        Path { p in
            p.move(to: CGPoint(x: c.x - 10, y: c.y))
            p.addLine(to: CGPoint(x: c.x + 10, y: c.y))
            p.move(to: CGPoint(x: c.x, y: c.y - 10))
            p.addLine(to: CGPoint(x: c.x, y: c.y + 10))
        }
        .stroke(Color.green.opacity(0.9), lineWidth: 1)
        .allowsHitTesting(false)
    }

    private func handle(c: CGPoint, r: CGFloat, size: CGSize) -> some View {
        let drag = DragGesture()
            .onChanged { v in
                if radiusAtDragStart == nil { radiusAtDragStart = radius }
                guard let s = radiusAtDragStart else { return }
                radius = min(max(s + v.translation.width / size.width, 0.02), 0.9)
            }
            .onEnded { _ in radiusAtDragStart = nil }

        return Circle()
            .fill(Color.green)
            .frame(width: 11, height: 11)
            .position(x: c.x + r, y: c.y)
            .gesture(drag)
    }
}

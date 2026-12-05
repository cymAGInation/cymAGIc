import SwiftUI

/// The music as it happens: a scrolling 15-second window, newest at the right
/// edge. Each mark is a note-on — height is velocity, colour is which harmonic
/// fired it, vertical position is pitch. Sounding voices extend as sustain
/// lines to the now-edge. The dim band along the bottom is agitation; orange
/// verticals are motion triggers.
struct MusicTraceView: View {
    @ObservedObject var mapper: PolyMapper
    @ObservedObject var loopVoicer: LoopVoicer

    private let window: TimeInterval = 15
    private let noteLow = 20.0
    private let noteHigh = 110.0

    var body: some View {
        TimelineView(.animation) { timeline in
            Canvas { ctx, size in
                let now = timeline.date

                func xPos(_ t: Date) -> CGFloat {
                    size.width * (1 - CGFloat(now.timeIntervalSince(t) / window))
                }
                func yPos(_ note: Int) -> CGFloat {
                    let f = (Double(note) - noteLow) / (noteHigh - noteLow)
                    return size.height * (1 - CGFloat(min(max(f, 0), 1))) * 0.82 + size.height * 0.04
                }
                func hue(_ n: Int) -> Color {
                    Color(hue: Double(n - 2) / 14.0 * 0.75, saturation: 0.65, brightness: 0.95)
                }

                // Agitation as a filled band along the bottom.
                let samples = mapper.agitationTrace
                if samples.count > 1 {
                    var path = Path()
                    let base = size.height
                    let bandH = size.height * 0.16
                    path.move(to: CGPoint(x: xPos(samples[0].t), y: base))
                    for s in samples {
                        path.addLine(to: CGPoint(x: xPos(s.t), y: base - bandH * CGFloat(min(max(s.v, 0), 1))))
                    }
                    path.addLine(to: CGPoint(x: xPos(samples[samples.count - 1].t), y: base))
                    path.closeSubpath()
                    ctx.fill(path, with: .color(Color.green.opacity(0.14)))
                }

                // Motion triggers.
                for t in mapper.triggerTrace {
                    let x = xPos(t)
                    guard x >= 0 else { continue }
                    var line = Path()
                    line.move(to: CGPoint(x: x, y: 0))
                    line.addLine(to: CGPoint(x: x, y: size.height))
                    ctx.stroke(line, with: .color(Color.orange.opacity(0.35)), lineWidth: 1)
                }

                // Sustain lines: from each sounding voice's last firing to now.
                for v in mapper.voices where v.sounding {
                    guard let last = mapper.trace.last(where: { $0.n == v.n }) else { continue }
                    let y = yPos(last.note)
                    var line = Path()
                    line.move(to: CGPoint(x: max(xPos(last.time), 0), y: y))
                    line.addLine(to: CGPoint(x: size.width, y: y))
                    ctx.stroke(line, with: .color(hue(v.n).opacity(0.30)), lineWidth: 2)
                }

                // Harmonic note-ons, coloured by order.
                for e in mapper.trace {
                    let x = xPos(e.time)
                    guard x >= -4 else { continue }
                    let h = 3 + CGFloat(e.velocity) / 127 * 12
                    let rect = CGRect(x: x - 2, y: yPos(e.note) - h / 2, width: 4, height: h)
                    ctx.fill(Path(roundedRect: rect, cornerRadius: 1.5),
                             with: .color(hue(e.n)))
                }

                // β₁ cell note-ons, in cyan (diamonds, so they read distinct).
                for e in loopVoicer.trace {
                    let x = xPos(e.time)
                    guard x >= -4 else { continue }
                    let s = 3 + CGFloat(e.velocity) / 127 * 5
                    let y = yPos(e.note)
                    var dia = Path()
                    dia.move(to: CGPoint(x: x, y: y - s))
                    dia.addLine(to: CGPoint(x: x + s, y: y))
                    dia.addLine(to: CGPoint(x: x, y: y + s))
                    dia.addLine(to: CGPoint(x: x - s, y: y))
                    dia.closeSubpath()
                    ctx.fill(dia, with: .color(.cyan.opacity(0.9)))
                }
            }
        }
        .background(Color.black)
    }
}

import SwiftUI

/// A numeric entry field that is safe next to a 30Hz-updating view.
///
/// Typing: text is protected while keystrokes are recent; values commit live
/// ~0.5s after you stop typing, and immediately on Enter or focus loss,
/// clamped to range. Slider drags sync back into the field any time you're
/// not mid-keystroke — focus alone doesn't block updates, because on macOS a
/// field keeps focus forever once clicked. No grouping separators.
struct NumField: View {
    @Binding var value: Double
    let range: ClosedRange<Double>
    let digits: Int

    @State private var text = ""
    @State private var programmatic = false
    @State private var lastKeystroke = Date.distantPast
    @State private var pending: DispatchWorkItem?
    @FocusState private var focused: Bool

    var body: some View {
        TextField("", text: $text)
            .textFieldStyle(.roundedBorder)
            .controlSize(.small)
            .font(.system(size: 10, design: .monospaced))
            .multilineTextAlignment(.trailing)
            .focused($focused)
            .onSubmit { commit() }
            .onChange(of: focused) { _, isFocused in
                if !isFocused { commit() }
            }
            .onChange(of: text) { _, _ in
                if programmatic { programmatic = false; return }
                lastKeystroke = Date()
                guard focused else { return }
                pending?.cancel()
                let work = DispatchWorkItem { applyText(reformat: false) }
                pending = work
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.5, execute: work)
            }
            .onChange(of: value) { _, v in
                if Date().timeIntervalSince(lastKeystroke) > 1.2 {
                    setText(format(v))
                }
            }
            .onAppear { setText(format(value)) }
    }

    private func setText(_ s: String) {
        guard text != s else { return }
        programmatic = true
        text = s
    }

    private func format(_ v: Double) -> String {
        digits == 0 ? String(Int(v.rounded())) : String(format: "%.\(digits)f", v)
    }

    private func applyText(reformat: Bool) {
        let cleaned = text.replacingOccurrences(of: ",", with: ".")
        if let v = Double(cleaned) {
            value = min(max(v, range.lowerBound), range.upperBound)
        }
        if reformat { setText(format(value)) }
    }

    private func commit() {
        pending?.cancel()
        applyText(reformat: true)
    }
}

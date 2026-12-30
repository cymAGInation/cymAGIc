// A bare window with one page in it: knot_window ADDRESS. Started by knot_panel.py; it goes when its standard input closes.
import Cocoa
import WebKit

let app = NSApplication.shared
app.setActivationPolicy(.accessory)                                     // no icon in the Dock, and it doesn't take the keyboard

let screen = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1200, height: 800)
let side = min(620, screen.width - 40, screen.height - 80)
let window = NSWindow(contentRect: NSRect(x: screen.maxX - side - 20, y: screen.maxY - side - 48, width: side, height: side),
                      styleMask: [.titled, .closable, .miniaturizable, .resizable], backing: .buffered, defer: false)
window.title = "Knot"
window.appearance = NSAppearance(named: .darkAqua)
window.backgroundColor = .black
window.contentMinSize = NSSize(width: 240, height: 240)
window.isReleasedWhenClosed = false
window.setFrameAutosaveName("CymagicKnot")                              // it remembers its place and size

let page = WKWebView(frame: window.contentView!.bounds)
page.autoresizingMask = [.width, .height]
page.underPageBackgroundColor = .black
window.contentView!.addSubview(page)
let title = page.observe(\.title) { page, _ in if let t = page.title, !t.isEmpty { window.title = t } }

class Closing: NSObject, NSWindowDelegate { func windowWillClose(_ note: Notification) { app.terminate(nil) } }
let closing = Closing()
window.delegate = closing

Thread.detachNewThread {
    while let more = try? FileHandle.standardInput.read(upToCount: 1), !more.isEmpty {}
    exit(0)
}
page.load(URLRequest(url: URL(string: CommandLine.arguments[1])!))
window.orderFrontRegardless()
app.run()

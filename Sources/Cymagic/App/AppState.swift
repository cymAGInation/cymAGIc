import SwiftUI

final class AppState: ObservableObject {
    /// Dish centre, normalised to the preview (0…1 on each axis).
    @Published var roiCenter = CGPoint(x: 0.5, y: 0.5)
    /// Dish radius, normalised to preview *width* so the ROI stays circular.
    @Published var roiRadius: CGFloat = 0.30

    @Published var angularBins = 512
    @Published var radialBins = 256

    /// Show the draggable ROI ring over the camera. Off once the dish is framed.
    @Published var showOverlay = true

    /// β₁ loop tracking (persistent homology) — costs CPU, so gated.
    @Published var loopEnabled = false
    @Published var loopFloor: Double = 0.06
    /// Track bright-ridge nodes (dots on the caustics) instead of enclosed loops.
    @Published var nodeMode = true

    /// Draw the Delaunay hypergraph mesh over the dish copy.
    @Published var showMesh = true
}

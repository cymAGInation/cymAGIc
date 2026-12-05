import Foundation
import simd

/// Native cubical persistent homology, dimension 1 — the enclosed loops of the
/// pattern. This is the browser reference's headline "β₁", computed here without
/// its localhost Ripser server.
///
/// A cymatic cell is a region walled off by bright caustic ridges: topologically
/// a *loop* (a hole in the bright set). Loops are the right invariant for the
/// foam — a still but rich pattern has many loops, so it need not be silent, and
/// morphing is loops being born and dying. By Alexander duality in 2D, a loop in
/// the bright super-level set is an enclosed component of the dark sub-level set
/// that never reaches the dish boundary; those are counted with union-find, the
/// same machinery that gives β₀ for components.
///
/// Loop-finding is done in *cartesian* dish space (resampled from the polar
/// image), because "enclosed" is a spatial notion the polar transform distorts —
/// the centre would otherwise read as a whole edge.
final class LoopTracker {
    struct Loop { var theta: Double; var rNorm: Double; var persistence: Float }

    /// Enclosed loops surviving to the end of the sweep, for display.
    private(set) var loops: [Loop] = []
    /// Persistence bars (birth, death) in luminance units, longest first.
    private(set) var bars: [SIMD2<Float>] = []
    /// Number of significant loops — bars with persistence ≥ floor.
    private(set) var b1: Int = 0

    private let g = 84
    private var val: [Float]
    private var inside: [Bool]
    private var parent: [Int32]
    private var birth: [Float]
    private var birthPix: [Int32]   // deepest pixel of each component — the cell centre
    private var grounded: [Bool]
    private var active: [Bool]
    private var order: [Int]

    init() {
        let n = g * g
        val = [Float](repeating: 0, count: n)
        inside = [Bool](repeating: false, count: n)
        parent = [Int32](repeating: -1, count: n)
        birth = [Float](repeating: 0, count: n)
        birthPix = [Int32](repeating: 0, count: n)
        grounded = [Bool](repeating: false, count: n)
        active = [Bool](repeating: false, count: n)
        order = Array(0..<n)
    }

    private func loopAt(pixel: Int32, persistence: Float) -> Loop {
        let u = (Double(Int(pixel) % g) + 0.5) / Double(g) * 2 - 1
        let v = (Double(Int(pixel) / g) + 0.5) / Double(g) * 2 - 1
        return Loop(theta: atan2(v, u),
                    rNorm: (u * u + v * v).squareRoot(),
                    persistence: persistence)
    }

    /// - Parameter polar: luminance, `angularBins` × `radialBins`, row-major.
    func update(polar: [Float], angularBins: Int, radialBins: Int, floor: Float) {
        buildCartesian(polar: polar, angularBins: angularBins, radialBins: radialBins)
        computeLoops(floor: floor)
    }

    /// Resample the polar image onto a cartesian grid over the unit disk.
    private func buildCartesian(polar: [Float], angularBins: Int, radialBins: Int) {
        for y in 0..<g {
            let v = (Float(y) + 0.5) / Float(g) * 2 - 1
            for x in 0..<g {
                let u = (Float(x) + 0.5) / Float(g) * 2 - 1
                let r = (u * u + v * v).squareRoot()
                let idx = y * g + x
                if r > 0.985 { inside[idx] = false; val[idx] = 0; continue }
                inside[idx] = true
                var tf = atan2(v, u) / (2 * Float.pi)
                tf -= tf.rounded(.down)
                let col = min(Int(tf * Float(angularBins)), angularBins - 1)
                let row = min(Int(r * Float(radialBins)), radialBins - 1)
                val[idx] = polar[row * angularBins + col]
            }
        }
    }

    private func find(_ i: Int32) -> Int32 {
        var root = i
        while parent[Int(root)] != root { root = parent[Int(root)] }
        var walk = i
        while parent[Int(walk)] != root {
            let next = parent[Int(walk)]
            parent[Int(walk)] = root
            walk = next
        }
        return root
    }

    /// Sub-level (dark-first) union-find. A component is *grounded* once it
    /// touches the dish boundary; a non-grounded component is an enclosed loop.
    /// Elder rule: on a merge the younger loop dies, and any loop that connects
    /// to the ground dies there — those deaths are the β₁ persistence bars.
    private func computeLoops(floor: Float) {
        bars.removeAll(keepingCapacity: true)
        var found: [Loop] = []

        order = order.filter { inside[$0] }
        order.sort { val[$0] < val[$1] }

        for i in order { active[i] = false }

        func touchesBoundary(_ idx: Int) -> Bool {
            let x = idx % g, y = idx / g
            if x == 0 || y == 0 || x == g - 1 || y == g - 1 { return true }
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let nx = x + dx, ny = y + dy
                if !inside[ny * g + nx] { return true }   // just outside the disk
            }
            return false
        }

        for idx in order {
            let v = val[idx]
            parent[idx] = Int32(idx)
            birth[idx] = v
            birthPix[idx] = Int32(idx)
            grounded[idx] = touchesBoundary(idx)
            active[idx] = true

            let x = idx % g, y = idx / g
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let nx = x + dx, ny = y + dy
                guard nx >= 0, ny >= 0, nx < g, ny < g else { continue }
                let nb = ny * g + nx
                guard inside[nb], active[nb] else { continue }
                let ra = find(Int32(idx)), rb = find(Int32(nb))
                guard ra != rb else { continue }
                let a = Int(ra), b = Int(rb)

                if grounded[a] && grounded[b] {
                    let keep = birth[a] <= birth[b] ? a : b
                    let drop = keep == a ? b : a
                    parent[drop] = Int32(keep)
                } else if grounded[a] != grounded[b] {
                    let loop = grounded[a] ? b : a       // the enclosed one dies here
                    let p = v - birth[loop]
                    bars.append(SIMD2(birth[loop], v))
                    if p >= floor { found.append(loopAt(pixel: birthPix[loop], persistence: p)) }
                    let keep = grounded[a] ? a : b
                    let drop = keep == a ? b : a
                    if birth[drop] < birth[keep] { birthPix[keep] = birthPix[drop] }
                    birth[keep] = min(birth[a], birth[b])
                    grounded[keep] = true
                    parent[drop] = Int32(keep)
                } else {
                    // both enclosed loops → the younger (higher birth) dies
                    let keep = birth[a] <= birth[b] ? a : b
                    let drop = keep == a ? b : a
                    let p = v - birth[drop]
                    bars.append(SIMD2(birth[drop], v))
                    if p >= floor { found.append(loopAt(pixel: birthPix[drop], persistence: p)) }
                    birth[keep] = min(birth[a], birth[b])
                    parent[drop] = Int32(keep)
                }
            }
        }

        // Loops still enclosed at the end die at the top of the range.
        let top = val[order.last ?? 0]
        var seen = Set<Int32>()
        for idx in order {
            let root = find(Int32(idx))
            guard !grounded[Int(root)], !seen.contains(root) else { continue }
            seen.insert(root)
            let p = top - birth[Int(root)]
            bars.append(SIMD2(birth[Int(root)], top))
            if p >= floor { found.append(loopAt(pixel: birthPix[Int(root)], persistence: p)) }
        }

        bars.sort { ($0.y - $0.x) > ($1.y - $1.x) }
        b1 = found.count
        loops = found.sorted { $0.persistence > $1.persistence }
    }
}

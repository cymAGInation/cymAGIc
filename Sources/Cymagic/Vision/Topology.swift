import Foundation

/// Persistent homology of the pattern's cells, with the cells' actual shapes.
///
/// Sweep a threshold through the inverted luminance: each dark basin (cell
/// interior) is born at its deepest point and dies merging into an older
/// neighbour — its bar in the topology barcode. Long bars are real cells;
/// short bars are noise, so denoising is built into the math.
///
/// The top cells are then *segmented*: flood-filled from their peaks so each
/// carries its whole region — an arc of angular columns, each with the cell's
/// radial extent there. The sequencer reads those shapes: enter = note-on,
/// exit = note-off, and the outline's slope becomes melodic contour. A cell
/// that closes into a full ring occupies the whole circle — a drone.
final class TopologyAnalyzer {

    struct Cell: Identifiable {
        let id: Int
        var persistence: Float
        /// Peak (deepest point), polar-normalised — used for tracking.
        var theta: Double
        var rNorm: Double
        var framesAlive: Int
        var framesMissing: Int

        // The shape: a wrap-aware arc of angular columns.
        var colStart: Int         // first occupied column
        var colCount: Int         // arc length in columns (== gridW for a ring)
        var rMid: [Float]         // per arc column: mean radius, 0…1
        var rLo: [Float]          //                inner edge
        var rHi: [Float]          //                outer edge

        var thetaStart: Double { (Double(colStart)) / Double(TopologyAnalyzer.gridW) * 2 * .pi }
        var thetaWidth: Double { Double(colCount) / Double(TopologyAnalyzer.gridW) * 2 * .pi }
    }

    private(set) var cells: [Cell] = []
    private var nextID = 1

    static let gridW = 128
    static let gridH = 64
    private let w = TopologyAnalyzer.gridW
    private let h = TopologyAnalyzer.gridH

    private var small: [Float]
    private var order: [Int]
    private var parent: [Int32]
    private var birth: [Float]
    private var peak: [Int32]
    private var active: [Bool]
    private var claimed: [Int16]

    private struct RawCell {
        let persistence: Float
        let peakIndex: Int
        var colStart = 0
        var colCount = 0
        var rMid: [Float] = []
        var rLo: [Float] = []
        var rHi: [Float] = []
    }

    init() {
        let count = w * h
        small = [Float](repeating: 0, count: count)
        order = Array(0..<count)
        parent = [Int32](repeating: -1, count: count)
        birth = [Float](repeating: 0, count: count)
        peak = [Int32](repeating: 0, count: count)
        active = [Bool](repeating: false, count: count)
        claimed = [Int16](repeating: -1, count: count)
    }

    func update(polar: [Float], angularBins: Int, radialBins: Int,
                minPersistence: Float, maxCells: Int) {
        downsample(polar: polar, angularBins: angularBins, radialBins: radialBins)
        var raw = barcode(minPersistence: minPersistence)
        raw = Array(raw.prefix(maxCells))
        segment(&raw)
        track(raw: raw)
    }

    private func downsample(polar: [Float], angularBins: Int, radialBins: Int) {
        let bx = angularBins / w
        let by = radialBins / h
        let inv = 1.0 / Float(bx * by)
        for y in 0..<h {
            for x in 0..<w {
                var s: Float = 0
                for dy in 0..<by {
                    let row = (y * by + dy) * angularBins + x * bx
                    for dx in 0..<bx { s += polar[row + dx] }
                }
                small[y * w + x] = 1.0 - s * inv   // inverted: basins become peaks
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

    private func barcode(minPersistence: Float) -> [RawCell] {
        for i in 0..<(w * h) {
            parent[i] = Int32(i)
            active[i] = false
        }
        order.sort { small[$0] > small[$1] }

        var features: [RawCell] = []

        for idx in order {
            let v = small[idx]
            birth[idx] = v
            peak[idx] = Int32(idx)
            active[idx] = true

            let x = idx % w
            let y = idx / w
            var neighbours: [Int] = [y * w + (x + 1) % w, y * w + (x + w - 1) % w]
            if y > 0 { neighbours.append(idx - w) }
            if y < h - 1 { neighbours.append(idx + w) }

            for nb in neighbours where active[nb] {
                let rootA = find(Int32(idx))
                let rootB = find(Int32(nb))
                guard rootA != rootB else { continue }
                let (winner, loser) = birth[Int(rootA)] >= birth[Int(rootB)]
                    ? (rootA, rootB) : (rootB, rootA)
                let p = birth[Int(loser)] - v
                if p >= minPersistence {
                    features.append(RawCell(persistence: p, peakIndex: Int(peak[Int(loser)])))
                }
                parent[Int(loser)] = winner
            }
        }

        let floorValue = small[order[order.count - 1]]
        for i in 0..<(w * h) where active[i] && parent[i] == Int32(i) {
            let p = birth[i] - floorValue
            if p >= minPersistence { features.append(RawCell(persistence: p, peakIndex: Int(peak[i]))) }
        }

        features.sort { $0.persistence > $1.persistence }
        return features
    }

    /// Flood-fill each surviving cell from its peak, down to a fraction of its
    /// persistence, first-claimed-wins (strongest cells claim first). Then
    /// reduce each region to a wrap-aware arc with per-column radial extent.
    private func segment(_ raw: inout [RawCell]) {
        for i in claimed.indices { claimed[i] = -1 }

        for (rank, cell) in raw.enumerated() {
            let threshold = small[cell.peakIndex] - cell.persistence * 0.8
            var stack = [cell.peakIndex]
            claimed[cell.peakIndex] = Int16(rank)
            while let idx = stack.popLast() {
                let x = idx % w
                let y = idx / w
                var neighbours: [Int] = [y * w + (x + 1) % w, y * w + (x + w - 1) % w]
                if y > 0 { neighbours.append(idx - w) }
                if y < h - 1 { neighbours.append(idx + w) }
                for nb in neighbours where claimed[nb] == -1 && small[nb] >= threshold {
                    claimed[nb] = Int16(rank)
                    stack.append(nb)
                }
            }
        }

        for rank in raw.indices {
            var occupied = [Bool](repeating: false, count: w)
            var lo = [Float](repeating: 1, count: w)
            var hi = [Float](repeating: 0, count: w)
            var mid = [Float](repeating: 0, count: w)
            var cnt = [Int](repeating: 0, count: w)

            for y in 0..<h {
                for x in 0..<w where claimed[y * w + x] == Int16(rank) {
                    let r = (Float(y) + 0.5) / Float(h)
                    occupied[x] = true
                    lo[x] = min(lo[x], r)
                    hi[x] = max(hi[x], r)
                    mid[x] += r
                    cnt[x] += 1
                }
            }
            for x in 0..<w where cnt[x] > 0 { mid[x] /= Float(cnt[x]) }

            // Wrap-aware arc: the occupied columns minus the largest empty gap.
            let total = occupied.filter { $0 }.count
            if total == 0 { raw[rank].colCount = 0; continue }
            var start = 0
            var count = w
            if total < w {
                var gapStart = 0, gapLen = 0, bestStart = 0, bestLen = 0
                for x in 0..<(2 * w) {
                    if !occupied[x % w] {
                        if gapLen == 0 { gapStart = x }
                        gapLen += 1
                        if gapLen > bestLen { bestLen = gapLen; bestStart = gapStart }
                        if bestLen >= w { break }
                    } else {
                        gapLen = 0
                    }
                }
                start = (bestStart + bestLen) % w
                count = w - min(bestLen, w)
            }

            var rm = [Float](repeating: 0, count: count)
            var rl = [Float](repeating: 0, count: count)
            var rh = [Float](repeating: 0, count: count)
            var lastMid: Float = mid[start]
            var lastLo: Float = lo[start]
            var lastHi: Float = hi[start]
            for i in 0..<count {
                let x = (start + i) % w
                if cnt[x] > 0 {
                    lastMid = mid[x]; lastLo = lo[x]; lastHi = hi[x]
                }
                rm[i] = lastMid; rl[i] = lastLo; rh[i] = lastHi
            }
            raw[rank].colStart = start
            raw[rank].colCount = count
            raw[rank].rMid = rm
            raw[rank].rLo = rl
            raw[rank].rHi = rh
        }

        raw.removeAll { $0.colCount == 0 }
    }

    private func track(raw: [RawCell]) {
        struct Incoming {
            let raw: RawCell
            let theta: Double
            let r: Double
        }
        let incoming = raw.map { c -> Incoming in
            let x = c.peakIndex % w
            let y = c.peakIndex / w
            return Incoming(raw: c,
                            theta: (Double(x) + 0.5) / Double(w) * 2 * .pi,
                            r: (Double(y) + 0.5) / Double(h))
        }

        var matched = [Bool](repeating: false, count: incoming.count)
        for c in cells.indices {
            var bestJ = -1
            var bestD = 0.12
            for j in incoming.indices where !matched[j] {
                var dt = abs(incoming[j].theta - cells[c].theta)
                if dt > .pi { dt = 2 * .pi - dt }
                let d = (dt / (2 * .pi)) + abs(incoming[j].r - cells[c].rNorm)
                if d < bestD { bestD = d; bestJ = j }
            }
            if bestJ >= 0 {
                matched[bestJ] = true
                let inc = incoming[bestJ]
                cells[c].persistence = inc.raw.persistence
                cells[c].theta = inc.theta
                cells[c].rNorm = inc.r
                cells[c].colStart = inc.raw.colStart
                cells[c].colCount = inc.raw.colCount
                cells[c].rMid = inc.raw.rMid
                cells[c].rLo = inc.raw.rLo
                cells[c].rHi = inc.raw.rHi
                cells[c].framesAlive += 1
                cells[c].framesMissing = 0
            } else {
                cells[c].framesMissing += 1
            }
        }

        cells.removeAll { $0.framesMissing >= 3 }

        for j in incoming.indices where !matched[j] {
            let inc = incoming[j]
            cells.append(Cell(id: nextID, persistence: inc.raw.persistence,
                              theta: inc.theta, rNorm: inc.r,
                              framesAlive: 1, framesMissing: 0,
                              colStart: inc.raw.colStart, colCount: inc.raw.colCount,
                              rMid: inc.raw.rMid, rLo: inc.raw.rLo, rHi: inc.raw.rHi))
            nextID += 1
        }
    }
}

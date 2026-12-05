import Foundation
import simd

/// The cymatic hypergraph: a Delaunay triangulation of the pattern's peaks.
/// Vertices are the bright nodes, edges are adjacencies, triangles are the
/// hyperedges. Its regularity — how close the mesh is to a perfect hexagonal
/// lattice — is the physical order of the standing wave, which the composer
/// reads as harmonic consonance.
///
/// Ported from the Windows resonance finder's `compute_delaunay_regularity`.
struct Mesh {
    var points: [SIMD2<Double>] = []
    var triangles: [SIMD3<Int>] = []
    var edges: [SIMD2<Int>] = []

    var nTriangles: Int = 0
    var regularity: Double = 0     // 0…1, 1 = perfect hex lattice
    var meanDegree: Double = 0     // 6 = perfect hex
    var areaCV: Double = 999
    var edgeCV: Double = 999
}

enum Delaunay {
    /// Bowyer–Watson incremental triangulation, then the regularity stats the
    /// Python computes. Points are normalised (any finite range works).
    static func triangulate(_ pts: [SIMD2<Double>]) -> Mesh {
        var mesh = Mesh()
        mesh.points = pts
        guard pts.count >= 3 else { return mesh }

        // Super-triangle enclosing every point.
        var minX = pts[0].x, maxX = pts[0].x, minY = pts[0].y, maxY = pts[0].y
        for p in pts {
            minX = min(minX, p.x); maxX = max(maxX, p.x)
            minY = min(minY, p.y); maxY = max(maxY, p.y)
        }
        let dx = maxX - minX, dy = maxY - minY
        let dmax = max(dx, dy) * 20 + 1
        let midX = (minX + maxX) / 2, midY = (minY + maxY) / 2

        var verts = pts
        let s0 = verts.count, s1 = verts.count + 1, s2 = verts.count + 2
        verts.append(SIMD2(midX - dmax, midY - dmax))
        verts.append(SIMD2(midX, midY + dmax))
        verts.append(SIMD2(midX + dmax, midY - dmax))

        var tris: [SIMD3<Int>] = [SIMD3(s0, s1, s2)]

        for i in 0..<pts.count {
            let p = verts[i]
            var badEdges: [SIMD2<Int>] = []
            var kept: [SIMD3<Int>] = []
            kept.reserveCapacity(tris.count)

            for t in tris {
                if inCircumcircle(p, verts[t.x], verts[t.y], verts[t.z]) {
                    badEdges.append(SIMD2(t.x, t.y))
                    badEdges.append(SIMD2(t.y, t.z))
                    badEdges.append(SIMD2(t.z, t.x))
                } else {
                    kept.append(t)
                }
            }

            // Boundary of the hole = edges not shared by two bad triangles.
            for (j, e) in badEdges.enumerated() {
                var shared = false
                for (k, f) in badEdges.enumerated() where k != j {
                    if (e.x == f.x && e.y == f.y) || (e.x == f.y && e.y == f.x) {
                        shared = true; break
                    }
                }
                if !shared { kept.append(SIMD3(e.x, e.y, i)) }
            }
            tris = kept
        }

        // Drop triangles touching a super-triangle vertex.
        tris = tris.filter { $0.x < s0 && $0.y < s0 && $0.z < s0 }
        mesh.triangles = tris
        mesh.nTriangles = tris.count
        guard tris.count >= 2 else { return mesh }

        // Regularity: uniformity of triangle areas and edge lengths, scaled by
        // mesh density (few triangles are trivially regular).
        var areas: [Double] = []
        var edgeLens: [Double] = []
        var degree: [Int: Int] = [:]
        var edgeSet = Set<Int64>()
        var uniqueEdges: [SIMD2<Int>] = []

        func addEdge(_ a: Int, _ b: Int) {
            let lo = min(a, b), hi = max(a, b)
            let key = Int64(lo) << 32 | Int64(hi)
            if edgeSet.insert(key).inserted {
                uniqueEdges.append(SIMD2(lo, hi))
                edgeLens.append(simd_length(verts[a] - verts[b]))
            }
        }

        for t in tris {
            let p0 = verts[t.x], p1 = verts[t.y], p2 = verts[t.z]
            let area = 0.5 * abs((p1.x - p0.x) * (p2.y - p0.y) - (p2.x - p0.x) * (p1.y - p0.y))
            areas.append(area)
            addEdge(t.x, t.y); addEdge(t.y, t.z); addEdge(t.z, t.x)
            for v in [t.x, t.y, t.z] { degree[v, default: 0] += 1 }
        }

        mesh.edges = uniqueEdges
        let meanArea = areas.reduce(0, +) / Double(areas.count)
        let meanEdge = edgeLens.reduce(0, +) / Double(edgeLens.count)
        mesh.areaCV = std(areas) / max(meanArea, 1e-9)
        mesh.edgeCV = std(edgeLens) / max(meanEdge, 1e-9)
        mesh.meanDegree = Double(degree.values.reduce(0, +)) / Double(degree.count)

        let rawReg = 1.0 / (1.0 + mesh.areaCV + mesh.edgeCV)
        let density = min(1.0, Double(tris.count) / 10.0)
        mesh.regularity = rawReg * density
        return mesh
    }

    /// True if p lies inside the circumcircle of triangle a,b,c.
    private static func inCircumcircle(_ p: SIMD2<Double>, _ a: SIMD2<Double>,
                                       _ b: SIMD2<Double>, _ c: SIMD2<Double>) -> Bool {
        let ax = a.x - p.x, ay = a.y - p.y
        let bx = b.x - p.x, by = b.y - p.y
        let cx = c.x - p.x, cy = c.y - p.y
        let det =
            (ax * ax + ay * ay) * (bx * cy - cx * by) -
            (bx * bx + by * by) * (ax * cy - cx * ay) +
            (cx * cx + cy * cy) * (ax * by - bx * ay)
        // Orientation of a,b,c: positive = CCW.
        let orient = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)
        return orient > 0 ? det > 0 : det < 0
    }

    private static func std(_ xs: [Double]) -> Double {
        guard xs.count > 1 else { return 0 }
        let m = xs.reduce(0, +) / Double(xs.count)
        let v = xs.reduce(0) { $0 + ($1 - m) * ($1 - m) } / Double(xs.count)
        return v.squareRoot()
    }
}

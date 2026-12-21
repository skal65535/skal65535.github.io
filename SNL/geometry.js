const MARGIN = 60;   // keep generated/animated points this far from the canvas edge
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
// An N×N array prefilled with `v` (used for distance matrices and pair masks).
const square = (n, v) => Array.from({ length: n }, () => Array(n).fill(v));

function randomGaussian() {
    let u = 0, v = 0;
    while(u === 0) u = Math.random();
    while(v === 0) v = Math.random();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function generateGroundTruth(N, width, height) {
    return Array.from({ length: N }, () => ({
        x: MARGIN + Math.random() * (width - 2 * MARGIN),
        y: MARGIN + Math.random() * (height - 2 * MARGIN),
    }));
}

function simulateMeasurements(truth, N, noiseAmp, M) {
    const matrix = square(N, 0);
    for(let i=0; i<N; i++) {
        for(let j=i+1; j<N; j++) {
            const trueDist = dist(truth[i], truth[j]);

            let measuredSum = 0;
            for(let m=0; m<M; m++) {
                measuredSum += Math.max(0.1, trueDist + randomGaussian() * noiseAmp);
            }
            const avgDist = measuredSum / M;
            matrix[i][j] = avgDist;
            matrix[j][i] = avgDist;
        }
    }
    return matrix;
}

// Pick a random subset of the N*(N-1)/2 unordered pairs to "measure".
// Returns a symmetric NxN boolean mask (diagonal false). `frac` in (0,1].
function selectPairs(N, frac) {
    const pairs = [];
    for(let i=0; i<N; i++) {
        for(let j=i+1; j<N; j++) pairs.push([i, j]);
    }
    for(let i=pairs.length-1; i>0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [pairs[i], pairs[j]] = [pairs[j], pairs[i]];
    }
    const count = Math.max(1, Math.round(pairs.length * frac));
    const mask = square(N, false);
    for(let k=0; k<count; k++) {
        const [i, j] = pairs[k];
        mask[i][j] = true;
        mask[j][i] = true;
    }
    return mask;
}

function recoverGeometry(N, measuredMatrix, width, height, startPts = null, attempts = 10, maxIter = 1000, mask = null, tol = 0) {
    // Flatten the measured pairs into a flat edge list once. The descent then
    // loops over edges instead of scanning the full N×N matrix: each pair's
    // force is computed a single time (one sqrt) and applied antisymmetrically
    // to both endpoints, and masked-out pairs are simply absent (no per-step
    // branch). Typed arrays keep positions/gradients out of the GC's way.
    const maxE = (N * (N - 1)) / 2;
    const ei = new Int32Array(maxE), ej = new Int32Array(maxE), ed = new Float64Array(maxE);
    let E = 0;
    for (let i = 0; i < N; i++) {
        for (let j = i + 1; j < N; j++) {
            if (mask && !mask[i][j]) continue;
            ei[E] = i; ej[E] = j; ed[E] = measuredMatrix[i][j]; E++;
        }
    }

    const px = new Float64Array(N), py = new Float64Array(N);
    const gx = new Float64Array(N), gy = new Float64Array(N);
    let bestX = null, bestY = null, minStress = Infinity;

    for (let attempt = 0; attempt < attempts; attempt++) {
        if (startPts) {
            for (let i = 0; i < N; i++) { px[i] = startPts[i].x; py[i] = startPts[i].y; }
        } else {
            for (let i = 0; i < N; i++) { px[i] = Math.random() * width; py[i] = Math.random() * height; }
        }

        let lr = 0.5;
        for (let iter = 0; iter < maxIter; iter++) {
            gx.fill(0); gy.fill(0);

            for (let e = 0; e < E; e++) {
                const i = ei[e], j = ej[e];
                const dx = px[i] - px[j], dy = py[i] - py[j];
                const d = Math.sqrt(dx * dx + dy * dy) || 0.001;
                const f = (d - ed[e]) / d;           // (error / dist), shared by both ends
                const fx = f * dx, fy = f * dy;
                gx[i] += fx; gy[i] += fy;
                gx[j] -= fx; gy[j] -= fy;
            }

            // Step, tracking the largest point displacement for the exit test.
            let maxStep = 0;
            const k = lr / N;
            for (let i = 0; i < N; i++) {
                const sx = k * gx[i], sy = k * gy[i];
                px[i] -= sx; py[i] -= sy;
                const ax = sx < 0 ? -sx : sx, ay = sy < 0 ? -sy : sy;
                const s = ax > ay ? ax : ay;
                if (s > maxStep) maxStep = s;
            }
            lr *= 0.995;
            // Converged: nothing is moving meaningfully any more.
            if (tol > 0 && iter >= 5 && maxStep < tol) break;
        }

        let stress = 0;
        for (let e = 0; e < E; e++) {
            const dx = px[ei[e]] - px[ej[e]], dy = py[ei[e]] - py[ej[e]];
            const diff = Math.sqrt(dx * dx + dy * dy) - ed[e];
            stress += diff * diff;
        }

        if (stress < minStress) {
            minStress = stress;
            bestX = px.slice(); bestY = py.slice();
        }
    }

    if (!bestX) return null;
    const out = new Array(N);
    for (let i = 0; i < N; i++) out[i] = { x: bestX[i], y: bestY[i] };
    return out;
}

// Best similarity transform (rotation + scale, optional reflection) of the
// recovered cloud onto the ground truth, à la Procrustes. Points in `exclude`
// are still transformed and returned, but don't influence the fit — so a
// wandering irrecoverable point can't distort everyone else's alignment.
function alignPoints(truth, recovered, exclude = null) {
    const N = truth.length;
    const use = i => !exclude || !exclude.has(i);

    let txs = 0, tys = 0, rxs = 0, rys = 0, m = 0;
    for(let i = 0; i < N; i++) {
        if (!use(i)) continue;
        txs += truth[i].x; tys += truth[i].y;
        rxs += recovered[i].x; rys += recovered[i].y; m++;
    }
    m = m || 1;
    const tc = {x: txs / m, y: tys / m}, rc = {x: rxs / m, y: rys / m};
    const tC = truth.map(p => ({x: p.x - tc.x, y: p.y - tc.y}));
    const rC = recovered.map(p => ({x: p.x - rc.x, y: p.y - rc.y}));

    const evaluate = (reflectY) => {
        const r = rC.map(p => ({x: p.x, y: reflectY ? -p.y : p.y}));

        let num = 0, den = 0, varRec = 0;
        for(let i = 0; i < N; i++) {
            if (!use(i)) continue;
            num += r[i].x * tC[i].y - r[i].y * tC[i].x;
            den += r[i].x * tC[i].x + r[i].y * tC[i].y;
            varRec += r[i].x * r[i].x + r[i].y * r[i].y;
        }

        const angle = Math.atan2(num, den);
        const cosA = Math.cos(angle), sinA = Math.sin(angle);

        let cov = 0;
        for(let i = 0; i < N; i++) {
            if (!use(i)) continue;
            cov += (r[i].x * cosA - r[i].y * sinA) * tC[i].x
                 + (r[i].x * sinA + r[i].y * cosA) * tC[i].y;
        }
        const scale = varRec > 0 ? (cov / varRec) : 1;

        const points = [];
        let err = 0, c = 0;
        for(let i = 0; i < N; i++) {
            const ax = (r[i].x * cosA - r[i].y * sinA) * scale + tc.x;
            const ay = (r[i].x * sinA + r[i].y * cosA) * scale + tc.y;
            points.push({x: ax, y: ay});
            if (use(i)) {
                const ex = truth[i].x - ax, ey = truth[i].y - ay;
                err += ex * ex + ey * ey; c++;
            }
        }
        return { points, error: err / (c || 1) };
    };

    const normal = evaluate(false), reflected = evaluate(true);
    return normal.error < reflected.error ? normal : reflected;
}

// Delaunay triangulation (Bowyer-Watson). Returns a list of unique edges
// {a, b} as indices into `points`. N is modest (<=100), so the simple
// incremental algorithm is plenty fast.
function triangulate(points) {
    const N = points.length;
    if (N < 3) {
        return N === 2 ? [{a: 0, b: 1}] : [];
    }

    // Vertices: the real points followed by a big enclosing "super triangle".
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const p of points) {
        minX = Math.min(minX, p.x); minY = Math.min(minY, p.y);
        maxX = Math.max(maxX, p.x); maxY = Math.max(maxY, p.y);
    }
    const dmax = Math.max(maxX - minX, maxY - minY) * 10 + 1;
    const midX = (minX + maxX) / 2, midY = (minY + maxY) / 2;

    const verts = points.map(p => ({x: p.x, y: p.y}));
    verts.push({x: midX - dmax, y: midY - dmax});  // N
    verts.push({x: midX + dmax, y: midY - dmax});  // N+1
    verts.push({x: midX,        y: midY + dmax});  // N+2
    let triangles = [[N, N + 1, N + 2]];

    const inCircumcircle = (tri, p) => {
        const a = verts[tri[0]], b = verts[tri[1]], c = verts[tri[2]];
        const ax = a.x - p.x, ay = a.y - p.y;
        const bx = b.x - p.x, by = b.y - p.y;
        const cx = c.x - p.x, cy = c.y - p.y;
        const det = (ax * ax + ay * ay) * (bx * cy - cx * by)
                  - (bx * bx + by * by) * (ax * cy - cx * ay)
                  + (cx * cx + cy * cy) * (ax * by - bx * ay);
        const orient = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
        return orient > 0 ? det > 0 : det < 0;
    };
    const triEdges = tri => [[tri[0], tri[1]], [tri[1], tri[2]], [tri[2], tri[0]]];
    const triHasEdge = (tri, u, v) => tri.includes(u) && tri.includes(v);

    for (let i = 0; i < N; i++) {
        const p = verts[i];
        const bad = triangles.filter(t => inCircumcircle(t, p));

        // Boundary of the polygonal hole = edges not shared by two bad triangles.
        const boundary = [];
        for (const tri of bad) {
            for (const e of triEdges(tri)) {
                const shared = bad.some(o =>
                    o !== tri && triHasEdge(o, e[0], e[1]));
                if (!shared) boundary.push(e);
            }
        }

        triangles = triangles.filter(t => !bad.includes(t));
        for (const e of boundary) triangles.push([e[0], e[1], i]);
    }

    // Collect unique edges, dropping anything touching the super triangle.
    const seen = new Set();
    const edges = [];
    for (const tri of triangles) {
        if (tri.some(v => v >= N)) continue;
        for (let [a, b] of triEdges(tri)) {
            if (a > b) [a, b] = [b, a];
            const key = a + ',' + b;
            if (!seen.has(key)) { seen.add(key); edges.push({a, b}); }
        }
    }
    return edges;
}

export { MARGIN, generateGroundTruth, simulateMeasurements, selectPairs, recoverGeometry, alignPoints, triangulate };

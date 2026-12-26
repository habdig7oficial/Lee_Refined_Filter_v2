// Sigma range + MMSE (Lee et al., 2020, eqs. 3-7) on the GPU, after `refine_select`.
// Rust side, documentation and the CPU reference: lib/src/gpu/mod.rs, lib/src/model/mmse.rs.
//
// One invocation per output centre of the band. It reads the selection record `out` written by
// `refine_select`, the phasors `u` of the band and the noise table, and writes `fout`.
//
// No absolute phase is ever formed: every angle is taken relative to a phasor,
// arg(u_k * conj(A)) = wrap(psi_k - arg A), which is what the CPU computes as a wrapped
// difference of f64 phases. The final phase is arg A + (relative result), wrapped.
//
// `__KREV__` / `__NREV__` are replaced by the host with the side K of the centre revision (0: none)
// and max(K^2, 1), so the rank array has a compile-time size; `__CHEB__` / `__CHEBD__` with the
// noise table's interpolation (true: Chebyshev of degree CHEB_D, false: PCHIP).

struct Params {
    rows: u32,
    cols: u32,
    out_c: u32,
    out_r: u32,
    e: u32,
    n_in: u32,
    coarse_rows: u32,
    off: u32,
    centre: vec4<u32>,
    e2a: vec4<f32>,
    e2b: vec4<f32>,
    literal: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

// MMSE settings, the noise-table mapping and the strip-width rule.
struct MParams {
    rho_max: f32,   // largest tabulated coherence
    scale: f32,     // PCHIP: t = asin(rho) * scale + extra; Chebyshev: cell = asin(rho) * scale
    extra: f32,
    nodes: u32,     // PCHIP: nodes per table array; Chebyshev: cells of the index
    variant: u32,   // 0 centre, 1 literal, 2 anchor, 3 complex (MmseVariant)
    revised: u32,   // 1: eq. 6 on the revised centre (CentreValue::Revised)
    trim: u32,      // revision trim t
    has_coh: u32,   // 1: coherence raster bound, 0: use the window's homogeneity
    omega_len: u32, // points of Omega (first in mlist)
    m: u32,         // directional windows
    has_rule: u32,  // 1: StripRule (mstart has n_w * m + 1 entries), 0: one strip set
    n_psi: u32,     // psi_xi edges
    n_k: u32,       // fringe-rate edges (0: the rule does not read k)
    rule_off: u32,  // offset in `table` of [psi edges, k edges, cells]
    planes: u32,    // output planes: 1 (phase only) or 4 (phase, b, rho, count | width index)
    nint: u32,      // Chebyshev intervals (0 for PCHIP)
};

// the selection record of `refine_select` (select.wgsl)
struct Out {
    win: u32, // sector | q0 << 8 | selected window << 16 | q* << 24
    pre_mag: f32,
    omni_h2: f32,
    sel_mag: f32,
};

// Filtered (crate::model::mmse::Filtered) in f32; count holds n (low 16 bits) and the candidate
// width index (high 16 bits, 0xffff: Omega). Written as planes of `fout` (see the end of `mmse`).
struct FOut {
    phase: f32,
    b: f32,
    rho: f32,
    count: u32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(2) var<storage, read_write> u: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> out: array<Out>;
@group(0) @binding(10) var<uniform> M: MParams;
// Omega's points, then strip q of candidate width i at mstart[i * m + q] .. mstart[i * m + q + 1]
@group(0) @binding(11) var<storage, read> mlist: array<vec2<i32>>;
@group(0) @binding(15) var<storage, read> mstart: array<u32>;
@group(0) @binding(12) var<storage, read> coh: array<f32>;
// noise table, then the rule at rule_off. PCHIP: [psi_y, psi_d, sig_y, sig_d] (nodes each).
// Chebyshev: the interval of each cell (nodes), (midpoint, 2 / width) per interval, then per
// interval the CHEB_D + 1 monomial coefficients (in the local x) of g, then of r (NoiseTable::stats).
@group(0) @binding(13) var<storage, read> table: array<f32>;
// planar output: plane k of the band at [k * out_r * out_c, (k + 1) * out_r * out_c), M.planes planes
@group(0) @binding(14) var<storage, read_write> fout: array<u32>;
// row sums of the fringe-rate products (`fringe_rows`), input rows x centre columns of the band
@group(0) @binding(16) var<storage, read_write> fr: array<vec4<f32>>;

const PI: f32 = 3.14159265358979323846;
const KREV: u32 = __KREV__u;
const CHEB: bool = __CHEB__;
const CHEB_D: u32 = __CHEBD__u;
const NREV: u32 = __NREV__u; // max(K^2, 1), substituted with KREV

fn wrap(x: f32) -> f32 {
    return x - 2.0 * PI * round(x / (2.0 * PI));
}

// arg of a complex number; 0 for 0 (Rust atan2(0, 0) = 0).
fn arg(v: vec2<f32>) -> f32 {
    if (v.x == 0.0 && v.y == 0.0) {
        return 0.0;
    }
    return atan2(v.y, v.x);
}

// arg(a * conj(b)) = wrap(arg a - arg b).
fn rel(a: vec2<f32>, b: vec2<f32>) -> f32 {
    return arg(vec2<f32>(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y));
}

// Monotone cubic Hermite interpolation of table array `k` (0: psi_xi, 1: sigma_v^2) at t,
// as Pchip::eval on the CPU.
fn table_eval(k: u32, t_in: f32) -> f32 {
    let n = M.nodes - 1u;
    let t = clamp(t_in, 0.0, f32(n));
    let i = min(u32(t), n - 1u);
    let s = t - f32(i);
    let y = 2u * k * M.nodes;
    let d = y + M.nodes;
    let h00 = (1.0 + 2.0 * s) * (1.0 - s) * (1.0 - s);
    let h10 = s * (1.0 - s) * (1.0 - s);
    let h01 = s * s * (3.0 - 2.0 * s);
    let h11 = s * s * (s - 1.0);
    return h00 * table[y + i] + h10 * table[d + i] + h01 * table[y + i + 1u] + h11 * table[d + i + 1u];
}

// (g, r) = the two polynomials sum_k a_k x^k with the CHEB_D + 1 monomial coefficients at
// table[o..] and the next CHEB_D + 1, by Horner's rule (one fma per degree and function).
fn poly2(o: u32, x: f32) -> vec2<f32> {
    let o2 = o + CHEB_D + 1u;
    var p = vec2<f32>(table[o + CHEB_D], table[o2 + CHEB_D]);
    for (var n = CHEB_D; n >= 1u; n = n - 1u) {
        p = p * x + vec2<f32>(table[o + n - 1u], table[o2 + n - 1u]);
    }
    return p;
}

// (psi_xi, sigma_v^2) at |rho|, clamped to rho_max, as NoiseTable::stats on the CPU.
fn noise_stats(rho_in: f32) -> vec2<f32> {
    let r = min(abs(rho_in), M.rho_max);
    let phi = asin(r);
    if (CHEB) {
        let i = min(u32(phi * M.scale), M.nodes - 1u);
        let j = u32(table[i]);
        let e = M.nodes + 2u * j;
        let x = clamp((phi - table[e]) * table[e + 1u], -1.0, 1.0);
        let o = M.nodes + 2u * M.nint + 2u * j * (CHEB_D + 1u);
        let gr = poly2(o, x);
        let p = gr.x * sqrt((1.0 - r) * (1.0 + r));
        return vec2<f32>(p, gr.y * p * p);
    }
    let t = phi * M.scale + M.extra;
    return vec2<f32>(table_eval(0u, t), table_eval(1u, t));
}

// Local fringe rate k = |(arg Sx, arg Sy)|, Sx / Sy the sums of u[x+1] conj(u[x]) / u[y+1] conj(u[y])
// over the neighbour pairs inside the N x N window (crate::model::fringe), separably as on the CPU:
// `fringe_rows` stores per input row r and centre column c the row sums over the window's columns
// (fr.xy: the 2e horizontal pairs, fr.zw: the 2e + 1 vertical pairs to row r + 1); here the
// 2e + 1 (Sx) and 2e (Sy) rows of the window are added: 4e + 1 reads instead of 3 (2e + 1)^2.
fn fringe(rc: u32, c: u32) -> f32 {
    var sx = vec2<f32>(0.0, 0.0);
    var sy = vec2<f32>(0.0, 0.0);
    let e2 = 2u * P.e;
    for (var y = 0u; y <= e2; y = y + 1u) {
        let f = fr[(rc + y) * P.out_c + c];
        sx = sx + f.xy;
        if (y < e2) {
            sy = sy + f.zw;
        }
    }
    let gx = arg(sx);
    let gy = arg(sy);
    return sqrt(gx * gx + gy * gy);
}

// Row sums of the neighbour products for `fringe`, per input row r of the band and centre
// column c (window columns c .. c + 2e). Only dispatched when the strip rule reads k.
@compute @workgroup_size(16, 16)
fn fringe_rows(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    let r = g.y;
    if (c >= P.out_c || r >= P.rows) {
        return;
    }
    let e2 = 2u * P.e;
    let row = r * P.cols + c;
    var sx = vec2<f32>(0.0, 0.0);
    var sy = vec2<f32>(0.0, 0.0);
    for (var dx = 0u; dx <= e2; dx = dx + 1u) {
        let a = u[row + dx];
        if (dx < e2) {
            let b = u[row + dx + 1u];
            sx = sx + vec2<f32>(b.x * a.x + b.y * a.y, b.y * a.x - b.x * a.y);
        }
        if (r + 1u < P.rows) {
            let b = u[row + P.cols + dx];
            sy = sy + vec2<f32>(b.x * a.x + b.y * a.y, b.y * a.x - b.x * a.y);
        }
    }
    fr[r * P.out_c + c] = vec4<f32>(sx, sy);
}

// StripRule::pick: candidate index from the psi_xi and k bins.
fn pick(psi_xi: f32, k: f32) -> u32 {
    var bp = 0u;
    for (var i = 0u; i < M.n_psi; i = i + 1u) {
        bp = bp + select(0u, 1u, table[M.rule_off + i] <= psi_xi);
    }
    var bk = 0u;
    for (var i = 0u; i < M.n_k; i = i + 1u) {
        bk = bk + select(0u, 1u, table[M.rule_off + M.n_psi + i] <= k);
    }
    return u32(table[M.rule_off + M.n_psi + M.n_k + bp * (M.n_k + 1u) + bk]);
}

// BEGIN revise (the host replaces this function for K <= 5 by a sorting network, `revise_network`)
// Revised centre relative to the observed one: the trimmed mean of the K x K values
// d_k = wrap(psi_k - psi_c) if the centre (d = 0) lies outside ranks t+1 .. n-t, else 0.
// Ranks by counting (ties broken by index), O(n^2): for K = 3 that is 81 comparisons.
fn revise(base: i32, w: i32, uc: vec2<f32>) -> f32 {
    if (KREV == 0u) {
        return 0.0;
    }
    var v: array<f32, NREV>;
    let r = i32(KREV / 2u);
    var k = 0u;
    var le = 0u;
    var ge = 0u;
    for (var dy = -r; dy <= r; dy = dy + 1) {
        for (var dx = -r; dx <= r; dx = dx + 1) {
            // the centre is exactly 0, as on the CPU: rel(uc, uc) can leave a +-1e-8 residual
            // (the compiler fuses x*y - y*x into an fma), which would flip the rank test
            var d = 0.0;
            if (dy != 0 || dx != 0) {
                d = rel(u[u32(base + dy * w + dx)], uc);
            }
            v[k] = d;
            le = le + select(0u, 1u, d <= 0.0);
            ge = ge + select(0u, 1u, d >= 0.0);
            k = k + 1u;
        }
    }
    let t = M.trim;
    if (le > t && ge > t) {
        return 0.0;
    }
    var sum = 0.0;
    for (var a = 0u; a < NREV; a = a + 1u) {
        var rank = 0u;
        for (var b = 0u; b < NREV; b = b + 1u) {
            rank = rank + select(0u, 1u, v[b] < v[a] || (v[b] == v[a] && b < a));
        }
        if (rank >= t && rank < NREV - t) {
            sum = sum + v[a];
        }
    }
    return sum / f32(NREV - 2u * t);
}
// END revise

// Sigma-range sums of the MMSE window: n, sum d, sum d^2 and sum u_k over the points in range.
struct Acc {
    n: f32,
    s: f32,
    s2: f32,
    cs: vec2<f32>,
};

// Adds point u_k to the sums if d = wrap(arg(u_k conj A) - alpha) lies in (lo, hi] (branch-free).
fn acc_point(a: ptr<function, Acc>, uk: vec2<f32>, A: vec2<f32>, alpha: f32, lo: f32, hi: f32) {
    let d = wrap(rel(uk, A) - alpha);
    let keep = select(0.0, 1.0, d > lo && d <= hi);
    (*a).n = (*a).n + keep;
    (*a).s = (*a).s + keep * d;
    (*a).s2 = (*a).s2 + keep * d * d;
    (*a).cs = (*a).cs + keep * uk;
}

@compute @workgroup_size(16, 16)
fn mmse(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    let r = g.y;
    if (c >= P.out_c || r >= P.out_r) {
        return;
    }
    let o = out[r * P.out_c + c];
    let sel_window = (o.win >> 16u) & 0xffu;
    let e = P.e;
    let w = i32(P.cols);
    let base = i32(r + P.off + e) * w + i32(c + e);
    let m = M.m;

    // |rho|: the coherence raster (band rows) or the chosen window's homogeneity.
    var rho = o.sel_mag;
    if (M.has_coh == 1u) {
        rho = coh[u32(base)];
    }
    let st = noise_stats(rho);
    let psi_xi = st.x;
    let sigma_v2 = st.y;

    // Anchor phasor A = e^{j phi_0} from the 3 x 3 sum; phi_0 = arg of that sum.
    var s3 = vec2<f32>(0.0, 0.0);
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            s3 = s3 + u[u32(base + dy * w + dx)];
        }
    }
    let a_abs = arg(s3); // 0 when s3 = 0, as atan2(0, 0) on the CPU
    let A = vec2<f32>(cos(a_abs), sin(a_abs));
    let uc = u[u32(base)];
    let dc = rel(uc, A);                  // psi_c - phi_0
    let rv = wrap(dc + revise(base, w, uc)); // revised centre - phi_0

    // Anchor alpha and range centre delta, both relative to phi_0 (MmseVariant).
    var alpha = 0.0;
    var delta = 0.0;
    if (M.variant == 0u) {
        alpha = rv;
    } else if (M.variant == 1u) {
        delta = rv;
    }
    let lo = delta - psi_xi;
    let hi = delta + psi_xi;

    // the points: Omega, or strip q-hat of candidate width wi (0 without a rule)
    var wi = 0xffffu;
    var first = 0u;
    var len = M.omega_len;
    if (sel_window < m) {
        wi = 0u;
        if (M.has_rule == 1u) {
            var kk = 0.0;
            if (M.n_k > 0u) {
                kk = fringe(r + P.off, c);
            }
            wi = pick(psi_xi, kk);
        }
        first = mstart[wi * m + sel_window];
        len = mstart[wi * m + sel_window + 1u] - first;
    }
    var ac = Acc(0.0, 0.0, 0.0, vec2<f32>(0.0, 0.0));
    // BEGIN points (the host replaces this loop by a switch over `first` with constant offsets, `mmse_points`)
    for (var k = 0u; k < len; k = k + 1u) {
        let p = mlist[first + k];
        acc_point(&ac, u[u32(base + p.y * w + p.x)], A, alpha, lo, hi);
    }
    // END points
    let n = ac.n;
    let s = ac.s;
    let s2 = ac.s2;
    let cs = ac.cs;

    var res: FOut;
    if (n == 0.0) {
        res = FOut(wrap(a_abs + alpha + delta), 0.0, rho, wi << 16u);
    } else {
        let mean = s / n;
        let var_ = max(s2 / n - mean * mean, 0.0);
        var b = 0.0;
        if (var_ > 0.0) {
            b = max((var_ - sigma_v2) / var_, 0.0);
        }
        var mrel = alpha + mean;
        if (M.variant == 3u && dot(cs, cs) > 0.0) {
            mrel = rel(cs, A);
        }
        var cval = dc;
        if (M.revised == 1u) {
            cval = rv;
        }
        res = FOut(wrap(a_abs + mrel + b * wrap(cval - mrel)), b, rho, u32(n) | (wi << 16u));
    }
    // (-pi, pi], the phase convention of arg
    if (res.phase <= -PI) {
        res.phase = res.phase + 2.0 * PI;
    }
    // planar: neighbouring invocations write neighbouring words, and phase-only reads back 4 B
    let i = r * P.out_c + c;
    let np = P.out_r * P.out_c;
    fout[i] = bitcast<u32>(res.phase);
    if (M.planes == 4u) {
        fout[np + i] = bitcast<u32>(res.b);
        fout[2u * np + i] = bitcast<u32>(res.rho);
        fout[3u * np + i] = res.count;
    }
}

// Sigma range + MMSE (Lee et al., 2020, eqs. 3-7) in double-f32 (df64.wgsl, prepended by the host),
// after `refine_select` of select_df64.wgsl. Rust side and documentation: lib/src/gpu/mod.rs,
// lib/src/gpu/df64.rs; the CPU reference: lib/src/model/mmse.rs.
//
// Unlike mmse.wgsl, this works on absolute phases, exactly as the f64 CPU: psi = arg z (df64,
// written by the phasor pass), the anchor phi_0 = arg of the 3 x 3 sum, d_k = wrap(psi_k - a),
// result wrap(m + b wrap(c - m)) into (-pi, pi].
//
// `__FULL__`: true for GpuPrecision::Df64Full (every per-point value in df64), false for
// Df64Sums (d_k, the range test, the revision's values, the fringe rate and the table index in
// f32 from the hi parts; their sums, the noise table, phi_0, the mean and the result in df64).
// `__KREV__` / `__NREV__`: revision side K (0: none) and max(K^2, 1).

const FULL: bool = __FULL__;
const KREV: u32 = __KREV__u;
const NREV: u32 = __NREV__u;
// fringe-rate row sums per (row, centre column): 2 vec4 (Sx, Sy as df64 complex) or 1 (f32)
const FR_STRIDE: u32 = select(1u, 2u, FULL);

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
    zero: u32,
    _pad1: u32,
    _pad2: u32,
    e2a_lo: vec4<f32>,
    e2b_lo: vec4<f32>,
};

struct MParams {
    rho_max: f32,
    scale: f32,     // PCHIP: t = asin(rho) * scale + extra; Chebyshev: cell = asin(rho) * scale
    extra: f32,
    nodes: u32,     // PCHIP: nodes per table array; Chebyshev: cells of the index
    variant: u32,   // 0 centre, 1 literal, 2 anchor, 3 complex (MmseVariant)
    revised: u32,   // 1: eq. 6 on the revised centre
    trim: u32,
    has_coh: u32,
    omega_len: u32,
    m: u32,
    has_rule: u32,
    n_psi: u32,
    n_k: u32,
    rule_off: u32,  // offset in `table` (in f32) of [psi edges, k edges (df64 pairs), cells]
    planes: u32,    // output planes: 2 (phase hi, lo) or 5 (phase hi, b, rho, count | width, phase lo)
    nint: u32,      // Chebyshev intervals (0 for PCHIP)
    rho_max_lo: f32,
    scale_lo: f32,
    _p2: f32,
    _p3: f32,
};

struct Out {
    win: u32,
    _p: u32,
    pre_mag: vec2<f32>,
    omni_h2: vec2<f32>,
    sel_mag: vec2<f32>,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(2) var<storage, read_write> u: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> out: array<Out>;
@group(0) @binding(10) var<uniform> M: MParams;
@group(0) @binding(11) var<storage, read> mlist: array<vec2<i32>>;
@group(0) @binding(15) var<storage, read> mstart: array<u32>;
@group(0) @binding(12) var<storage, read> coh: array<vec2<f32>>;
// noise table, then the rule at rule_off. PCHIP: [psi_y, psi_d, sig_y, sig_d] (nodes df64 pairs
// each). Chebyshev (as in mmse.wgsl, every value a df64 pair): the interval of each cell, (midpoint,
// 2 / width) per interval, the CHEB_D + 1 monomial coefficients of g then of r per interval.
@group(0) @binding(13) var<storage, read> table: array<f32>;
@group(0) @binding(14) var<storage, read_write> fout: array<u32>;
@group(0) @binding(16) var<storage, read_write> fr: array<vec4<f32>>;
@group(0) @binding(17) var<storage, read_write> psi: array<vec2<f32>>;

fn df_zero() -> u32 {
    return P.zero;
}

const PI: f32 = 3.14159265358979323846;
const CHEB: bool = __CHEB__;
const CHEB_D: u32 = __CHEBD__u;

fn wrap(x: f32) -> f32 {
    return x - 2.0 * PI * round(x / (2.0 * PI));
}

fn tab(i: u32) -> vec2<f32> {
    return vec2<f32>(table[2u * i], table[2u * i + 1u]);
}

// Monotone cubic Hermite interpolation of table array `k` (0: psi_xi, 1: sigma_v^2) at t, as
// Pchip::eval on the CPU, in df64.
fn table_eval(k: u32, t_in: vec2<f32>) -> vec2<f32> {
    let n = M.nodes - 1u;
    var t = t_in;
    if (t.x < 0.0) {
        t = vec2<f32>(0.0, 0.0);
    }
    if (df_gt(t, df(f32(n)))) {
        t = df(f32(n));
    }
    let i = min(u32(df_floor(t)), n - 1u);
    let s = df_add_f(t, -f32(i));
    let y = 2u * k * M.nodes;
    let d = y + M.nodes;
    let s1 = df_add_f(-s, 1.0);           // 1 - s
    let s11 = df_sqr(s1);                 // (1 - s)^2
    let ss = df_sqr(s);
    let h00 = df_mul(df_add_f(2.0 * s, 1.0), s11);
    let h10 = df_mul(s, s11);
    let h01 = df_mul(ss, df_add_f(-2.0 * s, 3.0));
    let h11 = df_mul(ss, df_add_f(s, -1.0));
    var f = df_mul(h00, tab(y + i));
    f = df_add(f, df_mul(h10, tab(d + i)));
    f = df_add(f, df_mul(h01, tab(y + i + 1u)));
    return df_add(f, df_mul(h11, tab(d + i + 1u)));
}

// (g, r) as df64 (xy, zw): the two polynomials with the CHEB_D + 1 df64 monomial coefficients
// from pair o and the next CHEB_D + 1, by Horner's rule.
fn poly2(o: u32, x: vec2<f32>) -> vec4<f32> {
    let o2 = o + CHEB_D + 1u;
    var g = tab(o + CHEB_D);
    var r = tab(o2 + CHEB_D);
    for (var n = CHEB_D; n >= 1u; n = n - 1u) {
        g = df_add(df_mul(g, x), tab(o + n - 1u));
        r = df_add(df_mul(r, x), tab(o2 + n - 1u));
    }
    return vec4<f32>(g, r);
}

// (psi_xi, sigma_v^2) as df64 (xy, zw) at |rho|, clamped to rho_max, as NoiseTable::stats on the
// CPU. phi = asin |rho| in df64 (FULL) or f32 (sums only, as the PCHIP t of that mode).
fn noise_stats(rho_in: vec2<f32>) -> vec4<f32> {
    let rmax = vec2<f32>(M.rho_max, M.rho_max_lo);
    var r: vec2<f32>;
    var phi: vec2<f32>;
    if (FULL) {
        r = df_min(df_abs(rho_in), rmax);
        phi = df_asin(r);
    } else {
        r = df(min(abs(rho_in.x), M.rho_max));
        phi = df(asin(r.x));
    }
    if (CHEB) {
        let i = min(u32(phi.x * M.scale), M.nodes - 1u);
        let j = u32(table[2u * i]);
        let e = M.nodes + 2u * j;
        var x = df_mul(df_sub(phi, tab(e)), tab(e + 1u));
        if (x.x > 1.0) {
            x = df(1.0);
        }
        if (x.x < -1.0) {
            x = df(-1.0);
        }
        let o = M.nodes + 2u * M.nint + 2u * j * (CHEB_D + 1u);
        let gr = poly2(o, x);
        let p = df_mul(gr.xy, df_sqrt(df_mul(df_add_f(-r, 1.0), df_add_f(r, 1.0))));
        return vec4<f32>(p, df_mul(gr.zw, df_sqr(p)));
    }
    var t: vec2<f32>;
    if (FULL) {
        t = df_add_f(df_mul(phi, vec2<f32>(M.scale, M.scale_lo)), M.extra);
    } else {
        t = df(phi.x * M.scale + M.extra);
    }
    return vec4<f32>(table_eval(0u, t), table_eval(1u, t));
}

// Local fringe rate k = |(arg Sx, arg Sy)| from the row sums of `fringe_rows` (see mmse.wgsl).
fn fringe(rc: u32, c: u32) -> vec2<f32> {
    let e2 = 2u * P.e;
    if (FULL) {
        var sx = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        var sy = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        for (var y = 0u; y <= e2; y = y + 1u) {
            let i = FR_STRIDE * ((rc + y) * P.out_c + c);
            sx = c_add(sx, fr[i]);
            if (y < e2) {
                sy = c_add(sy, fr[i + 1u]);
            }
        }
        let gx = c_arg(sx);
        let gy = c_arg(sy);
        return df_sqrt(df_add(df_sqr(gx), df_sqr(gy)));
    }
    var sx = vec2<f32>(0.0, 0.0);
    var sy = vec2<f32>(0.0, 0.0);
    for (var y = 0u; y <= e2; y = y + 1u) {
        let f = fr[(rc + y) * P.out_c + c];
        sx = sx + f.xy;
        if (y < e2) {
            sy = sy + f.zw;
        }
    }
    var gx = 0.0;
    var gy = 0.0;
    if (sx.x != 0.0 || sx.y != 0.0) { gx = atan2(sx.y, sx.x); }
    if (sy.x != 0.0 || sy.y != 0.0) { gy = atan2(sy.y, sy.x); }
    return df(sqrt(gx * gx + gy * gy));
}

@compute @workgroup_size(16, 16)
fn fringe_rows(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    let r = g.y;
    if (c >= P.out_c || r >= P.rows) {
        return;
    }
    let e2 = 2u * P.e;
    let row = r * P.cols + c;
    if (FULL) {
        var sx = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        var sy = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        for (var dx = 0u; dx <= e2; dx = dx + 1u) {
            let a = u[row + dx];
            if (dx < e2) {
                sx = c_add(sx, c_mul_conj(u[row + dx + 1u], a));
            }
            if (r + 1u < P.rows) {
                sy = c_add(sy, c_mul_conj(u[row + P.cols + dx], a));
            }
        }
        let i = FR_STRIDE * (r * P.out_c + c);
        fr[i] = sx;
        fr[i + 1u] = sy;
        return;
    }
    var sx = vec2<f32>(0.0, 0.0);
    var sy = vec2<f32>(0.0, 0.0);
    for (var dx = 0u; dx <= e2; dx = dx + 1u) {
        let a = u[row + dx].xy;
        if (dx < e2) {
            let b = u[row + dx + 1u].xy;
            sx = sx + vec2<f32>(b.x * a.x + b.y * a.y, b.y * a.x - b.x * a.y);
        }
        if (r + 1u < P.rows) {
            let b = u[row + P.cols + dx].xy;
            sy = sy + vec2<f32>(b.x * a.x + b.y * a.y, b.y * a.x - b.x * a.y);
        }
    }
    fr[r * P.out_c + c] = vec4<f32>(sx, sy);
}

// StripRule::pick: candidate index from the psi_xi and k bins (edges as df64 pairs).
fn pick(psi_xi: vec2<f32>, k: vec2<f32>) -> u32 {
    let o = M.rule_off;
    var bp = 0u;
    for (var i = 0u; i < M.n_psi; i = i + 1u) {
        let e = vec2<f32>(table[o + 2u * i], table[o + 2u * i + 1u]);
        bp = bp + select(0u, 1u, df_le(e, psi_xi));
    }
    let ok = o + 2u * M.n_psi;
    var bk = 0u;
    for (var i = 0u; i < M.n_k; i = i + 1u) {
        let e = vec2<f32>(table[ok + 2u * i], table[ok + 2u * i + 1u]);
        bk = bk + select(0u, 1u, df_le(e, k));
    }
    return u32(table[ok + 2u * M.n_k + bp * (M.n_k + 1u) + bk]);
}

// BEGIN revise (the host replaces this function for K <= 5 by a sorting network, `revise_network_df`)
// Revised centre psi~_c (absolute, (-pi, pi]) from the K x K window around `base`: if the centre
// (d = 0) lies outside ranks t+1 .. n-t of d_k = wrap(psi_k - psi_c), psi_c + the trimmed mean of
// the d_k, wrapped; else psi_c (revise::revise_at). Ranks by counting, ties broken by index.
fn revise(base: i32, w: i32, pc: vec2<f32>) -> vec2<f32> {
    if (KREV == 0u) {
        return pc;
    }
    var v: array<vec2<f32>, NREV>;
    let r = i32(KREV / 2u);
    var k = 0u;
    var le = 0u;
    var ge = 0u;
    for (var dy = -r; dy <= r; dy = dy + 1) {
        for (var dx = -r; dx <= r; dx = dx + 1) {
            var d = vec2<f32>(0.0, 0.0);
            if (dy != 0 || dx != 0) {
                let pk = psi[u32(base + dy * w + dx)];
                if (FULL) {
                    d = df_wrap(df_sub(pk, pc));
                } else {
                    d = df(wrap(pk.x - pc.x));
                }
            }
            v[k] = d;
            le = le + select(0u, 1u, d.x <= 0.0);
            ge = ge + select(0u, 1u, d.x >= 0.0);
            k = k + 1u;
        }
    }
    let t = M.trim;
    if (le > t && ge > t) {
        return pc;
    }
    var sum = vec2<f32>(0.0, 0.0);
    for (var a = 0u; a < NREV; a = a + 1u) {
        var rank = 0u;
        for (var b = 0u; b < NREV; b = b + 1u) {
            rank = rank + select(0u, 1u, df_lt(v[b], v[a]) || (all(v[b] == v[a]) && b < a));
        }
        if (rank >= t && rank < NREV - t) {
            sum = df_add(sum, v[a]);
        }
    }
    return df_wrap_half_open(df_add(pc, df_div_f(sum, f32(NREV - 2u * t))));
}
// END revise

// Sigma-range sums of the MMSE window: n, sum d, sum d^2 and sum u_k over the points in range.
struct Acc {
    n: f32,
    s: vec2<f32>,
    s2: vec2<f32>,
    cs: vec4<f32>,
};

// Adds point k (phase pk, phasor uk) to the sums if d = wrap(pk - a) lies in (lo, hi].
fn acc_point(acc: ptr<function, Acc>, pk: vec2<f32>, uk: vec4<f32>, a: vec2<f32>, lo: vec2<f32>, hi: vec2<f32>) {
    if (FULL) {
        let d = df_wrap(df_sub(pk, a));
        if (df_gt(d, lo) && df_le(d, hi)) {
            (*acc).n = (*acc).n + 1.0;
            (*acc).s = df_add((*acc).s, d);
            (*acc).s2 = df_add((*acc).s2, df_sqr(d));
            (*acc).cs = c_add((*acc).cs, uk);
        }
    } else {
        let d = wrap(pk.x - a.x);
        if (d > lo.x && d <= hi.x) {
            (*acc).n = (*acc).n + 1.0;
            (*acc).s = df_add_f((*acc).s, d);
            (*acc).s2 = df_add((*acc).s2, two_prod(d, d));
            (*acc).cs = c_add((*acc).cs, uk);
        }
    }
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

    // |rho|: the coherence raster or the chosen window's homogeneity; t, psi_xi, sigma_v^2
    var rho = o.sel_mag;
    if (M.has_coh == 1u) {
        rho = coh[u32(base)];
    }
    let st = noise_stats(rho);
    let psi_xi = st.xy;
    let sigma_v2 = st.zw;

    // anchor phi_0 = arg of the 3 x 3 phasor sum (anchor3)
    var s3 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            s3 = c_add(s3, u[u32(base + dy * w + dx)]);
        }
    }
    let anchor = c_arg(s3);
    let pc = psi[u32(base)];
    let rv = revise(base, w, pc); // psi~_c (= psi_c without a revision)

    // anchor a and range centre rr (MmseVariant), absolute
    var a = anchor;
    var rr = anchor;
    if (M.variant == 0u) {
        a = rv;
        rr = rv;
    } else if (M.variant == 1u) {
        rr = rv;
    }
    let delta = df_wrap(df_sub(rr, a));
    let lo = df_sub(delta, psi_xi);
    let hi = df_add(delta, psi_xi);

    var wi = 0xffffu;
    var first = 0u;
    var len = M.omega_len;
    if (sel_window < m) {
        wi = 0u;
        if (M.has_rule == 1u) {
            var kk = vec2<f32>(0.0, 0.0);
            if (M.n_k > 0u) {
                kk = fringe(r + P.off, c);
            }
            wi = pick(psi_xi, kk);
        }
        first = mstart[wi * m + sel_window];
        len = mstart[wi * m + sel_window + 1u] - first;
    }
    var ac = Acc(0.0, vec2<f32>(0.0, 0.0), vec2<f32>(0.0, 0.0), vec4<f32>(0.0, 0.0, 0.0, 0.0));
    for (var k = 0u; k < len; k = k + 1u) {
        let p = mlist[first + k];
        let j = u32(base + p.y * w + p.x);
        acc_point(&ac, psi[j], u[j], a, lo, hi);
    }

    var phase: vec2<f32>;
    var b = vec2<f32>(0.0, 0.0);
    if (ac.n == 0.0) {
        phase = df_wrap_half_open(rr);
    } else {
        let mean = df_div_f(ac.s, ac.n);
        let var_ = df_max(df_sub(df_div_f(ac.s2, ac.n), df_sqr(mean)), vec2<f32>(0.0, 0.0));
        if (var_.x > 0.0) {
            b = df_max(df_div(df_sub(var_, sigma_v2), var_), vec2<f32>(0.0, 0.0));
        }
        var mm = df_add(a, mean);
        if (M.variant == 3u && c_norm2(ac.cs).x > 0.0) {
            mm = c_arg(ac.cs);
        }
        var cval = pc;
        if (M.revised == 1u) {
            cval = rv;
        }
        phase = df_wrap_half_open(df_add(mm, df_mul(b, df_wrap(df_sub(cval, mm)))));
    }
    let i = r * P.out_c + c;
    let np = P.out_r * P.out_c;
    fout[i] = bitcast<u32>(phase.x);
    fout[(M.planes - 1u) * np + i] = bitcast<u32>(phase.y);
    if (M.planes == 5u) {
        fout[np + i] = bitcast<u32>(b.x);
        fout[2u * np + i] = bitcast<u32>(rho.x);
        fout[3u * np + i] = u32(ac.n) | (wi << 16u);
    }
}

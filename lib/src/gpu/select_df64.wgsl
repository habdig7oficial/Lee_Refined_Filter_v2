// The selection passes of select.wgsl in double-f32 (df64.wgsl, prepended by the host).
// Rust side and documentation: lib/src/gpu/mod.rs, lib/src/gpu/df64.rs.
//
// Same entry points, point lists and summation order as select.wgsl and the f64 CPU. The phasor
// pass also writes the phase psi = arg z (df64), which the MMSE pass reads, so that it can form
// every angle as a wrapped df64 difference of phases, as the CPU does in f64.
//
// `__FULL__` is replaced by the host: true for GpuPrecision::Df64Full (the IDW weights, Max_c,
// the threshold and the direction in df64), false for Df64Sums (those in f32 from the hi parts).

const FULL: bool = __FULL__;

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
    e2a: vec4<f32>,   // hi parts of e^{j k gamma_0}, e^{j k gamma_1}
    e2b: vec4<f32>,
    literal: u32,
    zero: u32,        // 0 at run time: the fast-math guard of df64.wgsl
    _pad1: u32,
    _pad2: u32,
    e2a_lo: vec4<f32>, // lo parts
    e2b_lo: vec4<f32>,
};

// Coarse result of one centre: sector | q0 << 8, then h and h_Omega^2 in df64 (24 bytes).
struct Coarse {
    sw: u32,
    _p: u32,
    mag: vec2<f32>,
    omni_h2: vec2<f32>,
};

// Output of one centre (32 bytes): the packed window indices as in select.wgsl, then df64 values.
struct Out {
    win: u32,
    _p: u32,
    pre_mag: vec2<f32>,
    omni_h2: vec2<f32>,
    sel_mag: vec2<f32>,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> z: array<vec4<f32>>;        // z as (re.hi, im.hi, re.lo, im.lo)
@group(0) @binding(2) var<storage, read_write> u: array<vec4<f32>>;  // e^{j psi}, same layout
@group(0) @binding(3) var<storage, read> atoms: array<vec2<i32>>;
@group(0) @binding(4) var<storage, read> fine: array<vec2<i32>>;
@group(0) @binding(5) var<storage, read> fine_start: array<u32>;
@group(0) @binding(6) var<storage, read_write> out: array<Out>;
@group(0) @binding(7) var<storage, read> atom_start: array<u32>;
@group(0) @binding(8) var<storage, read_write> coarse: array<Coarse>;
@group(0) @binding(9) var<storage, read> idw: array<vec2<f32>>;      // T_idw[r^2] in df64
@group(0) @binding(10) var<storage, read_write> rmax: array<vec2<f32>>;
@group(0) @binding(17) var<storage, read_write> psi: array<vec2<f32>>; // arg z in df64

fn df_zero() -> u32 {
    return P.zero;
}

const PHASOR_WG: u32 = 256u;
const PI: f32 = 3.14159265358979323846;

// e^{j psi} = z / |z| and psi = arg z, in df64. z is first scaled by the power of two 2^k <= max(|Re|,
// |Im|) (exact), so |z|^2 cannot overflow or underflow; z = 0 gives 1 and psi = 0.
@compute @workgroup_size(256)
fn phasor(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let p = g.x + g.y * nw.x * PHASOR_WG;
    if (p >= P.n_in) {
        return;
    }
    let v = z[p];
    let a = max(abs(v.x), abs(v.y));
    if (a == 0.0) {
        u[p] = vec4<f32>(1.0, 0.0, 0.0, 0.0);
        psi[p] = vec2<f32>(0.0, 0.0);
        return;
    }
    // 1 / 2^k as bits: exponent 254 - (k + 127), k <= 126
    let k2 = min(bitcast<u32>(a) & 0x7f800000u, 0x7e800000u);
    let inv = bitcast<f32>(0x7f000000u - k2);
    let s = v * inv;
    let re = c_re(s);
    let im = c_im(s);
    let r = df_sqrt(c_norm2(s));
    u[p] = c_make(df_div(re, r), df_div(im, r));
    psi[p] = df_atan2(im, re);
}

// Coarse step at coarse-map row `rr` (band coordinates), column `c`, as select.wgsl in df64.
@compute @workgroup_size(16, 16)
fn coarse_step(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    let rr = g.y;
    if (c >= P.out_c || rr >= P.coarse_rows) {
        return;
    }
    let w = i32(P.cols);
    let base = i32(rr + P.e) * w + i32(c + P.e);
    let zero = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var s0 = zero;
    var s1 = zero;
    var s2 = zero;
    var s3 = zero;
    var ao = zero;
    var n0 = 0u;
    var n1 = 0u;
    var n2 = 0u;
    var n3 = 0u;
    // BEGIN atoms (the host replaces this loop by straight-line code per window set, `coarse_atoms`)
    for (var m = 1u; m < 32u; m = m + 1u) {
        let a0 = atom_start[m];
        let a1 = atom_start[m + 1u];
        if (a0 == a1) {
            continue;
        }
        var acc = zero;
        for (var k = a0; k < a1; k = k + 1u) {
            let d = atoms[k];
            acc = c_add(acc, u[u32(base + d.y * w + d.x)]);
        }
        let n = a1 - a0;
        if ((m & 1u) != 0u) { s0 = c_add(s0, acc); n0 = n0 + n; }
        if ((m & 2u) != 0u) { s1 = c_add(s1, acc); n1 = n1 + n; }
        if ((m & 4u) != 0u) { s2 = c_add(s2, acc); n2 = n2 + n; }
        if ((m & 8u) != 0u) { s3 = c_add(s3, acc); n3 = n3 + n; }
        if ((m & 16u) != 0u) {
            ao = c_add(ao, acc);
        }
    }
    // END atoms
    let sec = array<vec4<f32>, 4>(s0, s1, s2, s3);
    let ns = array<u32, 4>(n0, n1, n2, n3);
    var best = vec2<f32>(-1.0, 0.0);
    var bs = 0u;
    for (var s = 0u; s < 4u; s = s + 1u) {
        let n = f32(ns[s]);
        let h2 = df_div_f(c_norm2(sec[s]), n * n);
        if (df_gt(h2, best)) {
            best = h2;
            bs = s;
        }
    }
    var pm = vec2<f32>(0.0, 0.0);
    if (best.x > 0.0) {
        pm = df_sqrt(best);
    }
    coarse[rr * P.out_c + c] = Coarse(bs | (P.centre[bs] << 8u), 0u, pm, df_div_f(c_norm2(ao), 625.0));
}

// Sum of e^{j psi} over the strip `fine[start..end]` around the linear index `base`.
fn strip_sum(base: i32, w: i32, start: u32, end: u32) -> vec4<f32> {
    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var k = start; k < end; k = k + 1u) {
        let d = fine[k];
        acc = c_add(acc, u[u32(base + d.y * w + d.x)]);
    }
    return acc;
}

// Row maxima of the coarse magnitudes (exact in any precision: max does not round).
@compute @workgroup_size(16, 16)
fn max_rows(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    let rc = g.y;
    if (c >= P.out_c || rc >= P.coarse_rows) {
        return;
    }
    let e = P.e;
    let x0 = select(c - e, 0u, c < e);
    let x1 = min(c + e, P.out_c - 1u);
    var mx = vec2<f32>(-1.0, 0.0);
    for (var x = x0; x <= x1; x = x + 1u) {
        mx = df_max(mx, coarse[rc * P.out_c + x].mag);
    }
    rmax[rc * P.out_c + c] = mx;
}

// One IDW vote (generic loop and generated code): ws[s] += T * (h if h > thr else 0).
fn vote(ws: ptr<function, array<vec2<f32>, 4>>, n: Coarse, t: vec2<f32>, thr: vec2<f32>) {
    let s = n.sw & 0xffu;
    if (FULL) {
        let d = select(vec2<f32>(0.0, 0.0), n.mag, df_gt(n.mag, thr));
        (*ws)[s] = df_add((*ws)[s], df_mul(t, d));
    } else {
        let d = select(0.0, n.mag.x, n.mag.x > thr.x);
        (*ws)[s].x = (*ws)[s].x + t.x * d;
    }
}

@compute @workgroup_size(16, 16)
fn refine_select(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    let r = g.y;
    if (c >= P.out_c || r >= P.out_r) {
        return;
    }
    let rc = r + P.off;
    let cn = coarse[rc * P.out_c + c];
    let e = P.e;
    let y0 = select(rc - e, 0u, rc < e);
    let y1 = min(rc + e, P.coarse_rows - 1u);
    let x0 = select(c - e, 0u, c < e);
    let x1 = min(c + e, P.out_c - 1u);

    var mx = vec2<f32>(-1.0, 0.0);
    for (var y = y0; y <= y1; y = y + 1u) {
        mx = df_max(mx, rmax[y * P.out_c + c]);
    }
    var thr = df_mul(DF_03, mx);
    if (!FULL) {
        thr = vec2<f32>(0.3 * mx.x, 0.0);
    }
    var ws = array<vec2<f32>, 4>(vec2<f32>(0.0, 0.0), vec2<f32>(0.0, 0.0), vec2<f32>(0.0, 0.0), vec2<f32>(0.0, 0.0));
    // BEGIN idw (the host adds an unrolled interior path per window set, `refine_idw`)
    for (var y = y0; y <= y1; y = y + 1u) {
        let dy = i32(y) - i32(rc);
        for (var x = x0; x <= x1; x = x + 1u) {
            let dx = i32(x) - i32(c);
            vote(&ws, coarse[y * P.out_c + x], idw[u32(dx * dx + dy * dy)], thr);
        }
    }
    // END idw
    let m = arrayLength(&fine_start) - 1u;
    var q = (cn.sw >> 8u) & 0xffu; // no vote: keep q0
    if (FULL) {
        // E = sum_s W_s e^{j k gamma_s}, in the CPU's order
        var er = vec2<f32>(0.0, 0.0);
        var ei = vec2<f32>(0.0, 0.0);
        let ph = array<vec4<f32>, 4>(
            vec4<f32>(P.e2a.x, P.e2a.y, P.e2a_lo.x, P.e2a_lo.y),
            vec4<f32>(P.e2a.z, P.e2a.w, P.e2a_lo.z, P.e2a_lo.w),
            vec4<f32>(P.e2b.x, P.e2b.y, P.e2b_lo.x, P.e2b_lo.y),
            vec4<f32>(P.e2b.z, P.e2b.w, P.e2b_lo.z, P.e2b_lo.w),
        );
        for (var s = 0u; s < 4u; s = s + 1u) {
            er = df_add(er, df_mul(c_re(ph[s]), ws[s]));
            ei = df_add(ei, df_mul(c_im(ph[s]), ws[s]));
        }
        if (er.x != 0.0 || ei.x != 0.0) {
            var gam = df_atan2(ei, er);
            if (P.literal == 0u) {
                gam = 0.5 * gam;
            }
            if (gam.x < 0.0) {
                gam = df_add(gam, DF_PI);
            }
            let t = u32(df_floor(df_add_f(df_div(df_mul_f(gam, f32(m)), DF_PI), 0.5)));
            if (P.literal == 0u) {
                q = t % m;
            } else {
                q = min(t, m - 1u);
            }
        }
    } else {
        let ev = P.e2a.xy * ws[0].x + P.e2a.zw * ws[1].x + P.e2b.xy * ws[2].x + P.e2b.zw * ws[3].x;
        if (dot(ev, ev) != 0.0) {
            var gam = atan2(ev.y, ev.x);
            if (P.literal == 0u) {
                gam = 0.5 * gam;
            }
            if (gam < 0.0) {
                gam = gam + PI;
            }
            let t = u32(floor(gam * f32(m) / PI + 0.5));
            if (P.literal == 0u) {
                q = t % m;
            } else {
                q = min(t, m - 1u);
            }
        }
    }

    let w = i32(P.cols);
    let base = i32(rc + e) * w + i32(c + e);
    let st = fine_start[q];
    let en = fine_start[q + 1u];
    let aq = strip_sum(base, w, st, en);
    let lq = f32(en - st);
    let hq2 = df_div_f(c_norm2(aq), lq * lq);
    var sel = q;
    var h2 = hq2;
    if (df_gt(cn.omni_h2, hq2)) {
        sel = m;
        h2 = cn.omni_h2;
    }
    out[r * P.out_c + c] = Out(cn.sw | (sel << 16u) | (q << 24u), 0u, cn.mag, cn.omni_h2, df_sqrt(h2));
}

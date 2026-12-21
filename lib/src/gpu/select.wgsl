// Native GPU kernel of the window selection (Lee et al., 2020, Sec. III and Fig. 4).
// Rust side, documentation and the CPU reference: lib/src/gpu/mod.rs.
//
// Three entry points, run one after the other on the same band of rows:
//   1. `phasor`: e^{j psi} = z / |z| for every pixel of the band (z = 0 -> 1, as arg 0 = 0);
//   2. `coarse`: per coarse-map centre, PreMask::narrow_down_with (shared-point atoms ->
//      4 sectors + Omega, argmax), written to the `coarse` buffer, which stays on the device;
//   3. `refine_select`: per output centre, refine::refine_at (IDW over the coarse map, doubled
//      angle or literal eq. 9) then select::select_unchecked (strip of q* vs. Omega).
// Any WindowSet: the window lists, q0(s), e^{j k gamma_s} and the IDW mode come from the host.
// Same point lists and summation order as the CPU, accumulated in f32.

struct Params {
    rows: u32,        // input rows of the band
    cols: u32,        // image columns
    out_c: u32,       // coarse-map columns: cols - 2e
    out_r: u32,       // output rows of the band
    e: u32,           // half extent floor(N / 2)
    n_in: u32,        // rows * cols
    coarse_rows: u32, // coarse-map rows held for this band (output rows + clipped halo)
    off: u32,         // first output row's index inside the coarse buffer
    centre: vec4<u32>, // q0(s) = WindowSet::pre_window(s), s = 0..4
    e2a: vec4<f32>,   // e^{j k gamma_0}, e^{j k gamma_1} as (re, im, re, im); k = 2 doubled, 1 literal
    e2b: vec4<f32>,   // e^{j k gamma_2}, e^{j k gamma_3}
    literal: u32,     // 1: literal eq. 9 (k = 1, closest window, no wrap); 0: doubled angle
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

// Coarse result of one centre (Narrowed).
struct Coarse {
    sector: u32,
    window: u32,   // q0 = centre[sector]
    mag: f32,      // sqrt(max_s h_s^2)
    omni_h2: f32,  // h_Omega^2
};

// Output of one centre: the fields of `Selected`, 16 bytes. `win` packs the four indices, one
// byte each (all < 256): sector | q0 << 8 | selected window (q*, or the omni index m) << 16 | q* << 24.
struct Out {
    win: u32,
    pre_mag: f32,
    omni_h2: f32,
    sel_mag: f32,    // h of the selected window
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> z: array<vec2<f32>>;        // raw z (phasor pass)
@group(0) @binding(2) var<storage, read_write> u: array<vec2<f32>>;  // e^{j psi}
@group(0) @binding(3) var<storage, read> atoms: array<vec2<i32>>;    // union of the windows, grouped by atom
@group(0) @binding(4) var<storage, read> fine: array<vec2<i32>>;     // all m strips, concatenated
@group(0) @binding(5) var<storage, read> fine_start: array<u32>;     // m + 1 prefix offsets into `fine`
@group(0) @binding(6) var<storage, read_write> out: array<Out>;
@group(0) @binding(7) var<storage, read> atom_start: array<u32>;     // 33 starts: atom m = atoms[start[m]..start[m+1]]
@group(0) @binding(8) var<storage, read_write> coarse: array<Coarse>; // coarse map of the band
@group(0) @binding(9) var<storage, read> idw: array<f32>;
@group(0) @binding(10) var<storage, read_write> rmax: array<f32>;     // row maxima of the coarse magnitudes (`max_rows`)            // T_idw[r^2], T_idw[0] = 0

const PHASOR_WG: u32 = 256u;
const PI: f32 = 3.14159265358979323846;

// e^{j psi} = z / |z|. Scaled by max(|Re|, |Im|) first, so |z|^2 cannot overflow or underflow
// in f32 for any finite z; z = 0 gives 1 (psi = arg 0 = 0, like Complex::arg on the CPU).
@compute @workgroup_size(256)
fn phasor(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let p = g.x + g.y * nw.x * PHASOR_WG; // 2-D grid: more than 65535 workgroups
    if (p >= P.n_in) {
        return;
    }
    let v = z[p];
    let a = max(abs(v.x), abs(v.y));
    if (a == 0.0) {
        u[p] = vec2<f32>(1.0, 0.0);
        return;
    }
    let s = v / a;
    u[p] = s / length(s);
}

// Coarse step at coarse-map row `rr` (band coordinates), column `c`.
@compute @workgroup_size(16, 16)
fn coarse_step(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    let rr = g.y;
    if (c >= P.out_c || rr >= P.coarse_rows) {
        return;
    }
    let w = i32(P.cols);
    let base = i32(rr + P.e) * w + i32(c + P.e);

    // Shared points: every atom A_m (points in exactly the windows of mask m: bits 0..3 the
    // sectors, bit 4 Omega) is read once and added to each of its windows, in increasing m.
    // four named accumulators, not arrays indexed by a loop variable: such private arrays can be
    // kept in (slow) memory instead of registers by the shader compiler
    var s0 = vec2<f32>(0.0, 0.0);
    var s1 = vec2<f32>(0.0, 0.0);
    var s2 = vec2<f32>(0.0, 0.0);
    var s3 = vec2<f32>(0.0, 0.0);
    var ao = vec2<f32>(0.0, 0.0);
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
        var acc = vec2<f32>(0.0, 0.0);
        for (var k = a0; k < a1; k = k + 1u) {
            let d = atoms[k];
            acc = acc + u[u32(base + d.y * w + d.x)];
        }
        let n = a1 - a0;
        if ((m & 1u) != 0u) { s0 = s0 + acc; n0 = n0 + n; }
        if ((m & 2u) != 0u) { s1 = s1 + acc; n1 = n1 + n; }
        if ((m & 4u) != 0u) { s2 = s2 + acc; n2 = n2 + n; }
        if ((m & 8u) != 0u) { s3 = s3 + acc; n3 = n3 + n; }
        if ((m & 16u) != 0u) {
            ao = ao + acc;
        }
    }
    // END atoms
    let sec = array<vec2<f32>, 4>(s0, s1, s2, s3);
    let ns = array<u32, 4>(n0, n1, n2, n3);
    // argmax_s |<e^{j psi}>_s|^2, lowest s on ties (strict >, best = -1).
    var best = -1.0;
    var bs = 0u;
    for (var s = 0u; s < 4u; s = s + 1u) {
        let n = f32(ns[s]);
        let h2 = dot(sec[s], sec[s]) / (n * n);
        if (h2 > best) {
            best = h2;
            bs = s;
        }
    }
    var pm = 0.0;
    if (best > 0.0) {
        pm = sqrt(best);
    }
    coarse[rr * P.out_c + c] = Coarse(bs, P.centre[bs], pm, dot(ao, ao) / 625.0);
}

// Sum of e^{j psi} over the strip `fine[start..end]` around the linear index `base`.
fn strip_sum(base: i32, w: i32, start: u32, end: u32) -> vec2<f32> {
    var acc = vec2<f32>(0.0, 0.0);
    for (var k = start; k < end; k = k + 1u) {
        let d = fine[k];
        acc = acc + u[u32(base + d.y * w + d.x)];
    }
    return acc;
}

// Row maxima of the coarse magnitudes over columns c - e ..= c + e (clipped to the map: the
// valid-neighbours rule), per coarse row of the band; `refine_select` takes the max of 2e + 1 of
// them instead of reading (2e + 1)^2 coarse records.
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
    var mx = -1.0;
    for (var x = x0; x <= x1; x = x + 1u) {
        mx = max(mx, coarse[rc * P.out_c + x].mag);
    }
    rmax[rc * P.out_c + c] = mx;
}

// IDW refinement (doubled angle or literal) then the strip-vs-Omega decision, at output row `r`, column `c`.
@compute @workgroup_size(16, 16)
fn refine_select(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    let r = g.y;
    if (c >= P.out_c || r >= P.out_r) {
        return;
    }
    let rc = r + P.off; // row in the coarse buffer
    let cn = coarse[rc * P.out_c + c];
    let e = P.e;
    // Valid neighbours only: the coarse buffer holds exactly the map rows that exist.
    let y0 = select(rc - e, 0u, rc < e);
    let y1 = min(rc + e, P.coarse_rows - 1u);
    let x0 = select(c - e, 0u, c < e);
    let x1 = min(c + e, P.out_c - 1u);

    // Max_c over the neighbourhood, centre included, separably (exact: max does not round, as
    // refine::max_map): the row maxima of `max_rows` over rows y0 ..= y1.
    var mx = -1.0;
    for (var y = y0; y <= y1; y = y + 1u) {
        mx = max(mx, rmax[y * P.out_c + c]);
    }
    // W_s = sum c_ck d_ck per sector; T_idw[0] = 0 removes the centre.
    let thr = 0.3 * mx;
    var ws = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    // BEGIN idw (the host adds an unrolled interior path per window set, `refine_idw`)
    for (var y = y0; y <= y1; y = y + 1u) {
        let dy = i32(y) - i32(rc);
        for (var x = x0; x <= x1; x = x + 1u) {
            let n = coarse[y * P.out_c + x];
            let dx = i32(x) - i32(c);
            let d = select(0.0, n.mag, n.mag > thr);
            ws[n.sector] = ws[n.sector] + idw[u32(dx * dx + dy * dy)] * d;
        }
    }
    // END idw
    let ev = P.e2a.xy * ws[0] + P.e2a.zw * ws[1] + P.e2b.xy * ws[2] + P.e2b.zw * ws[3];
    let m = arrayLength(&fine_start) - 1u;
    var q = cn.window; // no vote: keep q0
    if (dot(ev, ev) != 0.0) {
        var gam = atan2(ev.y, ev.x);
        if (P.literal == 0u) {
            gam = 0.5 * gam;
        }
        if (gam < 0.0) {
            gam = gam + PI;
        }
        // round half away from zero (Rust f64::round) for a non-negative value; doubled wraps
        // mod m, literal takes the closest window on [0, pi) (refine::window_of)
        let t = u32(floor(gam * f32(m) / PI + 0.5));
        if (P.literal == 0u) {
            q = t % m;
        } else {
            q = min(t, m - 1u);
        }
    }

    // Strip of q* vs. Omega (MaskList::select_unchecked); centre input row = rc + e.
    let w = i32(P.cols);
    let base = i32(rc + e) * w + i32(c + e);
    let st = fine_start[q];
    let en = fine_start[q + 1u];
    // generic loop on purpose: a generated switch over q is faster on smooth synthetic fringes but
    // slower on real interferograms, where neighbouring threads pick different q (gpu module docs)
    let aq = strip_sum(base, w, st, en);
    let lq = f32(en - st);
    let hq2 = dot(aq, aq) / (lq * lq);
    var sel = q;
    var h2 = hq2;
    if (cn.omni_h2 > hq2) {
        sel = m;
        h2 = cn.omni_h2;
    }
    out[r * P.out_c + c] = Out(cn.sector | (cn.window << 8u) | (sel << 16u) | (q << 24u), cn.mag, cn.omni_h2, sqrt(h2));
}

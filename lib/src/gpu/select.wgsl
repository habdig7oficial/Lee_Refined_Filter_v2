// Native GPU kernel of the window selection (Lee et al., 2020, Sec. III and Fig. 4).
// Rust side, documentation and the CPU reference: lib/src/gpu/mod.rs.
//
// Two entry points, run one after the other on the same band of rows:
//   1. `phasor`: e^{j psi} = z / |z| for every pixel of the band (z = 0 -> 1, as arg 0 = 0);
//   2. `select`: per interior centre, exactly the CPU kernel
//        PreMask::narrow_down_with  (shared-point atoms -> 4 sectors + Omega, argmax)
//        MaskList::select_unchecked (strip of the initial window vs. Omega)
//      walking the same point lists in the same order, accumulated in f32.

struct Params {
    rows: u32,      // rows of the band (input rows, halo included)
    cols: u32,      // image columns
    out_c: u32,     // interior columns: cols - 2e
    out_r: u32,     // interior rows of the band: rows - 2e
    e: u32,         // half extent floor(N / 2)
    _unused: u32,
    n_in: u32,      // rows * cols
    _pad0: u32,
    centre: vec4<u32>, // sector_center_window(s), s = 0..4
};

// Output of one centre: the fields of `Selected` (Narrowed + chosen window).
struct Out {
    sector: u32,
    window: u32,     // initial window q0 = centre[sector]
    pre_mag: f32,    // sqrt(max_s h_s^2)
    omni_h2: f32,    // h_Omega^2
    sel_window: u32, // q0, or the omni index m
    sel_mag: f32,    // h of sel_window
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> z: array<vec2<f32>>;        // raw z (phasor pass)
@group(0) @binding(2) var<storage, read_write> u: array<vec2<f32>>;  // e^{j psi}
@group(0) @binding(3) var<storage, read> atoms: array<vec2<i32>>;    // union of the windows, grouped by atom
@group(0) @binding(7) var<storage, read> atom_start: array<u32>;     // 33 starts: atom m = atoms[start[m]..start[m+1]]
@group(0) @binding(4) var<storage, read> fine: array<vec2<i32>>;     // all m strips, concatenated
@group(0) @binding(5) var<storage, read> fine_start: array<u32>;     // m + 1 prefix offsets into `fine`
@group(0) @binding(6) var<storage, read_write> out: array<Out>;

const PHASOR_WG: u32 = 256u;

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

// Sum of e^{j psi} over the offsets `list[start..end]` around the linear index `base`.
fn strip_sum(base: i32, w: i32, start: u32, end: u32) -> vec2<f32> {
    var acc = vec2<f32>(0.0, 0.0);
    for (var k = start; k < end; k = k + 1u) {
        let d = fine[k];
        acc = acc + u[u32(base + d.y * w + d.x)];
    }
    return acc;
}

@compute @workgroup_size(16, 16)
fn select(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    let r = g.y;
    if (c >= P.out_c || r >= P.out_r) {
        return;
    }
    let w = i32(P.cols);
    let base = i32(r + P.e) * w + i32(c + P.e); // centre (i, j) = (c + e, r + e)

    // 1 + 2. shared points: every atom A_m (points in exactly the windows of mask m: bits 0..3 the
    // sectors, bit 4 Omega) is read once and added to each of its windows, in increasing m
    // (PreMask::narrow_down_with). n_s = |K_s| and |Omega| = 25 at an interior centre.
    var sec = array<vec2<f32>, 4>(vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0));
    var ao = vec2<f32>(0.0, 0.0);
    var ns = array<u32, 4>(0u, 0u, 0u, 0u);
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
        for (var s = 0u; s < 4u; s = s + 1u) {
            if (((m >> s) & 1u) == 1u) {
                sec[s] = sec[s] + acc;
                ns[s] = ns[s] + (a1 - a0);
            }
        }
        if ((m & 16u) != 0u) {
            ao = ao + acc;
        }
    }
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
    let ho2 = dot(ao, ao) / 625.0;

    // 3. directional strip of the initial window q0 = centre[sector].
    let q = P.centre[bs];
    let st = fine_start[q];
    let en = fine_start[q + 1u];
    let aq = strip_sum(base, w, st, en);
    let lq = f32(en - st);
    let hq2 = dot(aq, aq) / (lq * lq);

    // 4. Omega only if strictly more homogeneous (MaskList::select_unchecked).
    let m = arrayLength(&fine_start) - 1u;
    var sel = q;
    var h2 = hq2;
    if (ho2 > hq2) {
        sel = m;
        h2 = ho2;
    }

    var pm = 0.0;
    if (best > 0.0) {
        pm = sqrt(best);
    }
    out[r * P.out_c + c] = Out(bs, q, pm, ho2, sel, sqrt(h2));
}

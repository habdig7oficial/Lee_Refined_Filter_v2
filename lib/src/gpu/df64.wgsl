// Double-f32 ("df64") arithmetic: a value is an unevaluated sum x = x.x + x.y of two f32 (hi, lo)
// with |lo| <= ulp(hi) / 2, about 48 significant bits. Rust side, derivation and the self-test:
// lib/src/gpu/df64.rs.
//
// The including shader defines `fn df_zero() -> u32`, a uniform that is 0 at run time, and the
// host replaces __FMA__ by `true` (fused multiply-add is exact) or `false` (Dekker's split).
//
// Fast-math guard: Metal compiles with fast math, which lets the compiler reassociate, e.g.
// (a + b) - a -> b, and that destroys the error-free transforms below. Every intermediate of
// two_sum / quick_two_sum / two_prod goes through `opq`, an xor with the run-time zero, so the
// compiler cannot see that it equals the expression it came from.

const DF_FMA: bool = __FMA__;

fn opq(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ df_zero());
}

fn df(x: f32) -> vec2<f32> {
    return vec2<f32>(x, 0.0);
}

// Knuth: s + e = a + b exactly, s = fl(a + b).
fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = opq(a + b);
    let bb = opq(s - a);
    let v = opq(s - bb);
    return vec2<f32>(s, opq(a - v) + opq(b - bb));
}

// Dekker: s + e = a + b exactly when |a| >= |b| (or a = 0).
fn quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = opq(a + b);
    let t = opq(s - a);
    return vec2<f32>(s, b - t);
}

// Veltkamp split: a = hi + lo, each with at most 12 significant bits.
fn df_split(a: f32) -> vec2<f32> {
    let t = opq(4097.0 * a);
    let hi = opq(t - opq(t - a));
    return vec2<f32>(hi, a - hi);
}

// p + e = a b exactly, p = fl(a b): one fma, or Dekker's product of the splits.
fn two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = opq(a * b);
    if (DF_FMA) {
        return vec2<f32>(p, fma(a, b, -p));
    }
    let sa = df_split(a);
    let sb = df_split(b);
    let e = opq(opq(opq(opq(sa.x * sb.x) - p) + opq(sa.x * sb.y)) + opq(sa.y * sb.x)) + sa.y * sb.y;
    return vec2<f32>(p, e);
}

fn df_neg(a: vec2<f32>) -> vec2<f32> {
    return -a;
}

// a + b, relative error about 2^-47 (the accurate "IEEE" addition, also for cancelling terms).
fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = two_sum(a.x, b.x);
    let t = two_sum(a.y, b.y);
    let u = quick_two_sum(s.x, opq(s.y + t.x));
    return quick_two_sum(u.x, opq(u.y + t.y));
}

fn df_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return df_add(a, -b);
}

fn df_add_f(a: vec2<f32>, b: f32) -> vec2<f32> {
    let s = two_sum(a.x, b);
    return quick_two_sum(s.x, opq(s.y + a.y));
}

fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let p = two_prod(a.x, b.x);
    return quick_two_sum(p.x, opq(p.y + opq(opq(a.x * b.y) + opq(a.y * b.x))));
}

fn df_mul_f(a: vec2<f32>, b: f32) -> vec2<f32> {
    let p = two_prod(a.x, b);
    return quick_two_sum(p.x, opq(p.y + opq(a.y * b)));
}

fn df_sqr(a: vec2<f32>) -> vec2<f32> {
    let p = two_prod(a.x, a.x);
    return quick_two_sum(p.x, opq(p.y + opq(2.0 * a.x * a.y)));
}

// a / b: three f32 quotients, each from the exact remainder of the previous ones.
fn df_div(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let q1 = a.x / b.x;
    let r1 = df_sub(a, df_mul_f(b, q1));
    let q2 = r1.x / b.x;
    let r2 = df_sub(r1, df_mul_f(b, q2));
    let q3 = r2.x / b.x;
    return df_add_f(quick_two_sum(q1, q2), q3);
}

fn df_div_f(a: vec2<f32>, b: f32) -> vec2<f32> {
    let q1 = a.x / b;
    let r1 = df_sub(a, two_prod(b, q1));
    let q2 = r1.x / b;
    let r2 = df_sub(r1, two_prod(b, q2));
    let q3 = r2.x / b;
    return df_add_f(quick_two_sum(q1, q2), q3);
}

// sqrt(a) by one Newton step on the f32 root y: y + (a - y^2) / (2y); 0 for a <= 0.
fn df_sqrt(a: vec2<f32>) -> vec2<f32> {
    if (a.x <= 0.0) {
        return vec2<f32>(0.0, 0.0);
    }
    let y = sqrt(a.x);
    let r = df_sub(a, two_prod(y, y));
    return df_add_f(df(y), r.x / (2.0 * y));
}

// Comparisons of normalised values (every result above is normalised: hi = fl(hi + lo)).
fn df_lt(a: vec2<f32>, b: vec2<f32>) -> bool {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}

fn df_le(a: vec2<f32>, b: vec2<f32>) -> bool {
    return a.x < b.x || (a.x == b.x && a.y <= b.y);
}

fn df_gt(a: vec2<f32>, b: vec2<f32>) -> bool {
    return df_lt(b, a);
}

fn df_ge(a: vec2<f32>, b: vec2<f32>) -> bool {
    return df_le(b, a);
}

fn df_max(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return select(a, b, df_lt(a, b));
}

fn df_min(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return select(a, b, df_lt(b, a));
}

fn df_abs(a: vec2<f32>) -> vec2<f32> {
    return select(a, -a, a.x < 0.0);
}

// floor(a) for |a| < 2^24, as an f32 integer.
fn df_floor(a: vec2<f32>) -> f32 {
    let f = floor(a.x);
    if (f == a.x) {
        return f + floor(a.y);
    }
    return f;
}

// Complex df64 numbers as vec4 (re.hi, im.hi, re.lo, im.lo).
fn c_re(z: vec4<f32>) -> vec2<f32> {
    return z.xz;
}

fn c_im(z: vec4<f32>) -> vec2<f32> {
    return z.yw;
}

fn c_make(re: vec2<f32>, im: vec2<f32>) -> vec4<f32> {
    return vec4<f32>(re.x, im.x, re.y, im.y);
}

fn c_add(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return c_make(df_add(c_re(a), c_re(b)), df_add(c_im(a), c_im(b)));
}

// |z|^2
fn c_norm2(z: vec4<f32>) -> vec2<f32> {
    return df_add(df_sqr(c_re(z)), df_sqr(c_im(z)));
}

// a conj(b)
fn c_mul_conj(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    let re = df_add(df_mul(c_re(a), c_re(b)), df_mul(c_im(a), c_im(b)));
    let im = df_sub(df_mul(c_im(a), c_re(b)), df_mul(c_re(a), c_im(b)));
    return c_make(re, im);
}

// The host inserts DF_PI, DF_TAU, DF_PIO2, DF_03 and the Taylor coefficients here, each as the
// f32 pair nearest to the f64 value:
// __CONSTS__

// sin and cos of an f32 angle t (exact input), each as df64: reduction by k pi/2 with the df64
// pi/2, then Taylor polynomials on |r| <= pi/4 (Horner in r^2; the terms below 2^-30 in f32).
fn df_sincos(t: f32) -> vec4<f32> {
    let k = round(t / DF_PIO2.x);
    let r = df_sub(df(t), df_mul_f(DF_PIO2, k));
    let r2 = df_sqr(r);
    // sin r = r (1 + r^2 (s1 + r^2 (s2 + ...))): s5..s8 in f32, s1..s4 in df64
    let x2 = r2.x;
    var ts = DF_S8 * x2 + DF_S7;
    ts = ts * x2 + DF_S6;
    ts = ts * x2 + DF_S5.x;
    var ps = df_add(df_mul_f(r2, ts), DF_S4);
    ps = df_add(df_mul(ps, r2), DF_S3);
    ps = df_add(df_mul(ps, r2), DF_S2);
    ps = df_add(df_mul(ps, r2), DF_S1);
    let s = df_add(r, df_mul(df_mul(ps, r2), r));
    // cos r = 1 + r^2 (c1 + r^2 (c2 + ...)): c6..c8 in f32
    var tc = DF_C8 * x2 + DF_C7;
    tc = tc * x2 + DF_C6.x;
    var pc = df_add(df_mul_f(r2, tc), DF_C5);
    pc = df_add(df_mul(pc, r2), DF_C4);
    pc = df_add(df_mul(pc, r2), DF_C3);
    pc = df_add(df_mul(pc, r2), DF_C2);
    pc = df_add(df_mul(pc, r2), DF_C1);
    let c = df_add_f(df_mul(pc, r2), 1.0);
    // quadrant: (sin, cos) of t = r + k pi/2
    let q = (i32(k) % 4 + 4) % 4;
    if (q == 0) {
        return vec4<f32>(s, c);
    } else if (q == 1) {
        return vec4<f32>(c, -s);
    } else if (q == 2) {
        return vec4<f32>(-s, -c);
    }
    return vec4<f32>(-c, s);
}

// wrap(x) = x - 2 pi round(x / 2 pi) into [-pi, pi], exactly as the f64 CPU wrap (the f32
// quotient can misround within 1e-6 of an odd multiple of pi; the df64 result is then corrected).
fn df_wrap(x: vec2<f32>) -> vec2<f32> {
    let k = round(x.x / DF_TAU.x);
    var r = df_sub(x, df_mul_f(DF_TAU, k));
    if (df_gt(r, DF_PI)) {
        r = df_sub(r, DF_TAU);
    } else if (df_lt(r, -DF_PI)) {
        r = df_add(r, DF_TAU);
    }
    return r;
}

// wrap into (-pi, pi], the phase convention of arg.
fn df_wrap_half_open(x: vec2<f32>) -> vec2<f32> {
    let w = df_wrap(x);
    if (df_le(w, -DF_PI)) {
        return df_add(w, DF_TAU);
    }
    return w;
}

// atan2(y, x) in (-pi, pi]; 0 for (0, 0) (Rust atan2(0, 0) = 0). The f32 atan2 gives t0, then
// one correction: with (s, c) = (sin t0, cos t0) in df64, the rotated point
// (x c + y s, y c - x s) = |v| (cos d, sin d) for d = t - t0, so d = atan(r),
// r = (y c - x s) / (x c + y s), and atan r = r - r^3/3 + r^5/5 (|r| is at most the f32 atan2's
// error, so the r^3 terms are needed only to f32 accuracy).
fn df_atan2(y: vec2<f32>, x: vec2<f32>) -> vec2<f32> {
    if (x.x == 0.0 && y.x == 0.0) {
        return vec2<f32>(0.0, 0.0);
    }
    let t0 = atan2(y.x, x.x);
    let sc = df_sincos(t0);
    let num = df_sub(df_mul(y, sc.zw), df_mul(x, sc.xy));
    let den = df_add(df_mul(x, sc.zw), df_mul(y, sc.xy));
    let r = df_div(num, den);
    let r2 = r.x * r.x;
    let tail = r.x * r2 * (-1.0 / 3.0 + 0.2 * r2);
    var t = df_add_f(df_add(df(t0), r), tail);
    if (df_gt(t, DF_PI)) {
        t = df_sub(t, DF_TAU);
    } else if (df_le(t, -DF_PI)) {
        t = df_add(t, DF_TAU);
    }
    return t;
}

// arg z of a df64 complex number.
fn c_arg(z: vec4<f32>) -> vec2<f32> {
    return df_atan2(c_im(z), c_re(z));
}

// asin(a), 0 <= a < 1.
fn df_asin(a: vec2<f32>) -> vec2<f32> {
    let c = df_sqrt(df_mul(df_add_f(-a, 1.0), df_add_f(a, 1.0)));
    return df_atan2(a, c);
}

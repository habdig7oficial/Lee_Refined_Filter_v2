//! Double-$f\_{32}$ ("df64") arithmetic for the GPU kernels: the precision switch
//! ([`GpuPrecision`]), the WGSL library `df64.wgsl` and its self-test on the device.
//!
//! # Representation
//!
//! A value is the unevaluated sum of two $f\_{32}$,
//!
//! $$x = x\_h + x\_l, \qquad \vert x\_l \vert \le \tfrac12 \operatorname{ulp}(x\_h),$$
//!
//! so it carries $2 \times 24 = 48$ significant bits ($\varepsilon \approx 2^{-48} \approx 3.6 \cdot 10^{-15}$,
//! versus $2^{-24} \approx 6 \cdot 10^{-8}$ for $f\_{32}$ and $2^{-53}$ for $f\_{64}$). The exponent range
//! stays that of $f\_{32}$, which the filter never leaves (unit phasors, angles, coherences).
//! Most GPUs (Metal included) have no $f\_{64}$, so this is the only way to get close to the CPU.
//!
//! # Error-free transforms
//!
//! Everything is built on two exact identities of IEEE arithmetic with round-to-nearest:
//!
//! * **TwoSum** (Knuth): $s = \mathrm{fl}(a + b)$, $b^\prime = \mathrm{fl}(s - a)$,
//!   $e = \mathrm{fl}(\mathrm{fl}(a - \mathrm{fl}(s - b^\prime)) + \mathrm{fl}(b - b^\prime))$ gives
//!   $s + e = a + b$ exactly;
//! * **TwoProd**: $p = \mathrm{fl}(a b)$, $e = \mathrm{fma}(a, b, -p)$ gives $p + e = a b$ exactly
//!   when the fused multiply-add rounds once. Where it does not, Dekker's product of the
//!   Veltkamp splits $a = a\_h + a\_l$ (`4097 a`, 12 bits each) is used instead:
//!   $e = ((a\_h b\_h - p) + a\_h b\_l + a\_l b\_h) + a\_l b\_l$.
//!
//! Addition, multiplication, division (three $f\_{32}$ quotients, each from the exact remainder),
//! square root (one Newton step $y + (a - y^2)/(2y)$ on the $f\_{32}$ root) and the complex
//! operations follow the double-double algorithms of Hida, Li and Bailey (QD library).
//!
//! # Angles
//!
//! * $\sin$ / $\cos$ of an $f\_{32}$ angle $t$: $k = \operatorname{round}(t / \frac{\pi}{2})$,
//!   $r = t - k \frac{\pi}{2}$ with the df64 $\frac{\pi}{2}$, $\vert r \vert \le \frac{\pi}{4}$, then the Taylor
//!   polynomials to $r^{17}$ / $r^{16}$ (truncation $\lt 5 \cdot 10^{-17}$), the terms below $2^{-30}$
//!   in $f\_{32}$.
//! * $\operatorname{atan2}(y, x)$: the $f\_{32}$ `atan2` gives $t\_0$; with $(s, c) = (\sin t\_0, \cos t\_0)$ in
//!   df64, rotating $(x, y)$ by $-t\_0$ gives $\vert v \vert (\cos\delta, \sin\delta)$ with $\delta = t - t\_0$, so
//!
//!   $$t = t\_0 + \arctan r, \qquad r = \frac{y c - x s}{x c + y s}, \qquad \arctan r = r - \frac{r^3}{3} + \frac{r^5}{5} - \dots$$
//!
//!   $\vert r \vert$ is the $f\_{32}$ `atan2`'s error (WGSL allows up to 4096 ulp, $\approx 10^{-3}$ rad),
//!   so $r^3/3$ and $r^5/5$ are needed only to $f\_{32}$ accuracy and $r^7/7 \lt 10^{-21}$ is dropped.
//! * $\operatorname{wrap}(x) = x - 2\pi \operatorname{round}(x / 2\pi)$ with the df64 $2\pi$, then one
//!   correction step into $[-\pi, \pi]$ (the $f\_{32}$ quotient can misround within $10^{-6}$ of an odd
//!   multiple of $\pi$).
//!
//! # Fast math
//!
//! wgpu compiles Metal shaders with the driver's default options, which include **fast math**:
//! the compiler may reassociate, and $(a + b) - a \to b$ turns TwoSum's error term into $0$. Every
//! intermediate of the transforms goes through `opq(x)` $=$ `bitcast<f32>(bitcast<u32>(x) ^ zero)`,
//! where `zero` is a uniform that is $0$ at run time: the compiler cannot prove that `opq(x)` equals
//! `x`, so it cannot rewrite across it. The cost is one integer `xor` per operation.
//!
//! # Self-test
//!
//! Whether this holds on a given device and compiler (Metal, Vulkan, DX12, the browser's WebGPU)
//! is checked once per [`Gpu`](super::Gpu), on first use of a df64 mode ([`Gpu::df64_supported`](super::Gpu::df64_supported)):
//! a small kernel evaluates TwoSum, TwoProd, $+$, $\times$, $\div$, $\sqrt{}$, $\operatorname{atan2}$, wrap and
//! $\sin$ / $\cos$ on fixed hard inputs (cancellations, $\pm\pi$ boundaries, every quadrant), and the host
//! compares them with $f\_{64}$: TwoSum and TwoProd must be exact, the rest within
//! $10^{-13}$ relative. It first tries `fma`, then Dekker's product. If neither passes, df64 is
//! unavailable: the default precision falls back to [`GpuPrecision::F32`] and an explicit df64
//! request is an error ([`GpuError::Df64Unsupported`](super::GpuError::Df64Unsupported)).

use std::fmt::Write;

/// Arithmetic of the GPU kernels. Set per context with [`Gpu::set_precision`](super::Gpu::set_precision).
///
/// | mode | per-point work | per-pixel angles | sums, decisions, result |
/// |---|---|---|---|
/// | [`F32`](Self::F32) | $f\_{32}$ | $f\_{32}$ | $f\_{32}$ |
/// | [`Df64Sums`](Self::Df64Sums) | $f\_{32}$ ($d\_k$, range test, revision, IDW weights, $\hat k$, table index) | df64 ($\psi$, $\varphi\_0$, mean) | df64 |
/// | [`Df64Full`](Self::Df64Full) (default) | df64 | df64 | df64 |
///
/// Timings and the agreement with the CPU of each mode on each backend are in `precision.md`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GpuPrecision {
    /// Plain $f\_{32}$: the fastest; median $\vert\Delta\hat\psi\vert \approx 6 \cdot 10^{-8}$ rad against the CPU.
    F32,
    /// df64 for the phasors $e^{j\psi}$ and phases $\psi$, every sum and decision of the
    /// selection, the noise table, the MMSE sums, the per-pixel angles and the result; the
    /// per-point angles of the sigma range and the revision, the IDW weights, the fringe rate and
    /// the table index in $f\_{32}$.
    Df64Sums,
    /// df64 everywhere (closest to the $f\_{64}$ CPU).
    #[default]
    Df64Full,
}

impl GpuPrecision {
    /// `"f32"`, `"df64-sums"`, `"df64"`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Df64Sums => "df64-sums",
            Self::Df64Full => "df64",
        }
    }

    /// Parses [`name`](Self::name) (also `"df64-full"`).
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "f32" => Some(Self::F32),
            "df64-sums" => Some(Self::Df64Sums),
            "df64" | "df64-full" => Some(Self::Df64Full),
            _ => None,
        }
    }

    /// Whether the mode uses df64 at all.
    pub const fn is_df64(self) -> bool {
        !matches!(self, Self::F32)
    }

    pub(crate) const fn code(self) -> u8 {
        self as u8
    }

    pub(crate) const fn from_code(c: u8) -> Self {
        match c {
            0 => Self::F32,
            1 => Self::Df64Sums,
            _ => Self::Df64Full,
        }
    }
}

/// The df64 pair nearest to `v`: $h = \mathrm{fl}\_{32}(v)$, $l = \mathrm{fl}\_{32}(v - h)$ ($v - h$ is exact in $f\_{64}$).
#[inline]
pub fn split(v: f64) -> [f32; 2] {
    let h = v as f32;
    [h, (v - h as f64) as f32]
}

/// $h + l$ in $f\_{64}$.
#[inline]
pub fn join(h: f32, l: f32) -> f64 {
    h as f64 + l as f64
}

/// WGSL literal of an $f\_{32}$, exact: the shortest round-trip form with the `f` suffix, so it is
/// parsed as $f\_{32}$ directly (no double rounding through an abstract float).
pub(crate) fn lit(x: f32) -> String {
    if x == 0.0 {
        return "0.0f".into();
    }
    format!("{x:e}f") // e.g. 3.1415927e0f
}

/// `const NAME = vec2<f32>(h, l);` for the df64 pair of `v`.
fn df_const(w: &mut String, name: &str, v: f64) {
    let [h, l] = split(v);
    let _ = writeln!(w, "const {name} = vec2<f32>({}, {});", lit(h), lit(l));
}

/// The df64 library with its constants and `__FMA__` = `fma`.
pub(crate) fn library(fma: bool) -> String {
    use std::f64::consts::PI;
    let mut c = String::from("// generated by gpu::df64::library\n");
    df_const(&mut c, "DF_PI", PI);
    df_const(&mut c, "DF_TAU", 2.0 * PI);
    df_const(&mut c, "DF_PIO2", PI / 2.0);
    df_const(&mut c, "DF_03", 0.3);
    // Taylor coefficients of sin ((-1)^j / (2j+1)!) and cos ((-1)^j / (2j)!)
    let fact = |n: u32| (1..=n).map(|k| k as f64).product::<f64>();
    let sign = |j: u32| if j % 2 == 0 { 1.0 } else { -1.0 };
    for j in 1..=8u32 {
        let (s, k) = (sign(j) / fact(2 * j + 1), sign(j) / fact(2 * j));
        if j <= 5 {
            df_const(&mut c, &format!("DF_S{j}"), s);
        } else {
            let _ = writeln!(c, "const DF_S{j}: f32 = {};", lit(s as f32));
        }
        if j <= 6 {
            df_const(&mut c, &format!("DF_C{j}"), k);
        } else {
            let _ = writeln!(c, "const DF_C{j}: f32 = {};", lit(k as f32));
        }
    }
    include_str!("df64.wgsl").replace("__FMA__", if fma { "true" } else { "false" }).replace("// __CONSTS__", &c)
}

/// WGSL of the self-test kernel.
fn check_shader(fma: bool) -> String {
    let mut s = library(fma);
    s.push_str(
        r#"
@group(0) @binding(0) var<uniform> Z: vec4<u32>;
@group(0) @binding(1) var<storage, read> inp: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> res: array<vec4<f32>>;
fn df_zero() -> u32 { return Z.x; }

@compute @workgroup_size(64)
fn df64_check(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= arrayLength(&inp)) {
        return;
    }
    let v = inp[i];
    let a = v.xy;
    let b = v.zw;
    res[5u * i] = vec4<f32>(two_sum(a.x, b.x), two_prod(a.x, b.x));
    res[5u * i + 1u] = vec4<f32>(df_add(a, b), df_mul(a, b));
    res[5u * i + 2u] = vec4<f32>(df_div(a, b), df_sqrt(df_abs(a)));
    res[5u * i + 3u] = vec4<f32>(df_atan2(a, b), df_wrap(df_mul_f(a, 7.0)));
    res[5u * i + 4u] = df_sincos(a.x);
}
"#,
    );
    s
}

/// Test inputs $(a, b)$ in $f\_{64}$: cancellations, mixed scales, the $\pm\pi$ boundaries and
/// every quadrant, then pseudo-random values.
fn cases() -> Vec<(f64, f64)> {
    use std::f64::consts::PI;
    let mut v = vec![
        (1.0 + 2f64.powi(-20), -1.0),
        (1.0 + 1e-9, -(1.0 + 3e-10)),
        (PI, -1.0),
        (-PI + 1e-12, 1e-9),
        (PI - 1e-12, -1e-9),
        (0.3, 0.7),
        (1e-5, 1e5),
        (123.456, -0.001),
        (-2.5, -2.5),
        (2.0 / 3.0, 1.0 / 7.0),
        (0.785, -0.785),
        (2.356, 1.0),
        (-2.356, -1.0),
        (3.9, 0.2),
        (-3.9, -0.2),
        (1e-3, -1.0),
    ];
    let mut s = 0x9e3779b97f4a7c15u64;
    let mut r = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    for _ in 0..240 {
        let (a, b) = (4.0 * r(), 4.0 * r());
        let scale = 10f64.powf(3.0 * r());
        v.push((a * scale, b));
    }
    v
}

/// Checks one result against the $f\_{64}$ reference; `Err` names the first failure.
fn verify(cs: &[(f64, f64)], inp: &[[f32; 4]], out: &[[f32; 4]]) -> Result<(), String> {
    use std::f64::consts::PI;
    let wrap = |x: f64| x - 2.0 * PI * (x / (2.0 * PI)).round();
    for (i, v) in inp.iter().enumerate().take(cs.len()) {
        let (ah, bh) = (v[0] as f64, v[2] as f64);
        let (a, b) = (join(v[0], v[1]), join(v[2], v[3]));
        let o = &out[5 * i..5 * i + 5];
        // exact transforms
        if join(o[0][0], o[0][1]) != ah + bh || o[0][0] != v[0] + v[2] {
            return Err(format!("two_sum({ah}, {bh}) = {:?}", &o[0][..2]));
        }
        if join(o[0][2], o[0][3]) != ah * bh {
            return Err(format!("two_prod({ah}, {bh}) = {:?}", &o[0][2..]));
        }
        let tol = 1e-13;
        let checks = [
            ("add", join(o[1][0], o[1][1]), a + b, (a.abs() + b.abs()) * tol),
            ("mul", join(o[1][2], o[1][3]), a * b, (a * b).abs() * tol),
            ("div", join(o[2][0], o[2][1]), a / b, (a / b).abs() * tol),
            ("sqrt", join(o[2][2], o[2][3]), a.abs().sqrt(), a.abs().sqrt() * tol),
            ("atan2", join(o[3][0], o[3][1]), a.atan2(b), 1e-14),
            ("wrap", join(o[3][2], o[3][3]), wrap(a * 7.0), (a * 7.0).abs().max(1.0) * tol),
            ("sin", join(o[4][0], o[4][1]), ah.sin(), 1e-14 * ah.abs().max(1.0)),
            ("cos", join(o[4][2], o[4][3]), ah.cos(), 1e-14 * ah.abs().max(1.0)),
        ];
        for (name, got, want, tol) in checks {
            // wrap may land on either end at an exact odd multiple of pi
            let ok = (got - want).abs() <= tol || (name == "wrap" && ((got - want).abs() - 2.0 * PI).abs() <= tol);
            if !ok || !got.is_finite() {
                return Err(format!("{name}({a}, {b}) = {got:e}, expected {want:e} (error {:.2e})", got - want));
            }
        }
    }
    Ok(())
}

/// Result of the self-test.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Df64Check {
    /// df64 works; `fma`: TwoProd uses the fused multiply-add (else Dekker's product).
    Ok { fma: bool },
    /// Neither variant passed: the first failure of each.
    Failed(String),
}

/// Runs the self-test kernel on `dev` (blocking natively, awaited on WebGPU).
pub(crate) async fn check(dev: &wgpu::Device, queue: &wgpu::Queue) -> Df64Check {
    use wgpu::util::DeviceExt;
    let cs = cases();
    let inp: Vec<[f32; 4]> = cs
        .iter()
        .map(|&(a, b)| {
            let (sa, sb) = (split(a), split(b));
            [sa[0], sa[1], sb[0], sb[1]]
        })
        .collect();
    let bytes: Vec<u8> = inp.iter().flatten().flat_map(|x| x.to_ne_bytes()).collect();
    let mut why = Vec::new();
    for fma in [true, false] {
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("df64_check"), source: wgpu::ShaderSource::Wgsl(check_shader(fma).into()) });
        let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("df64_check"),
            layout: None,
            module: &module,
            entry_point: Some("df64_check"),
            compilation_options: Default::default(),
            cache: None,
        });
        let z = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &[0u8; 16], usage: wgpu::BufferUsages::UNIFORM });
        let ib = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &bytes, usage: wgpu::BufferUsages::STORAGE });
        let size = (inp.len() * 5 * 16) as u64;
        let ob = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let rb = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: z.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ib.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ob.as_entire_binding() },
            ],
        });
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
            p.set_pipeline(&pipe);
            p.set_bind_group(0, &bg, &[]);
            p.dispatch_workgroups((inp.len() as u32).div_ceil(64), 1, 1);
        }
        enc.copy_buffer_to_buffer(&ob, 0, &rb, 0, size);
        let idx = queue.submit([enc.finish()]);
        super::MapDone::start(dev, &rb, idx).await;
        let out: Vec<[f32; 4]> = rb
            .get_mapped_range(..)
            .unwrap()
            .chunks_exact(16)
            .map(|c| std::array::from_fn(|k| f32::from_ne_bytes(c[4 * k..4 * k + 4].try_into().unwrap())))
            .collect();
        rb.unmap();
        match verify(&cs, &inp, &out) {
            Ok(()) => return Df64Check::Ok { fma },
            Err(e) => why.push(format!("{}: {e}", if fma { "fma" } else { "dekker" })),
        }
    }
    Df64Check::Failed(why.join("; "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_and_join() {
        for v in [std::f64::consts::PI, 0.3, -1e-7, 12345.678901234] {
            let [h, l] = split(v);
            assert!((join(h, l) - v).abs() <= v.abs() * 2f64.powi(-48));
            assert_eq!(h, v as f32);
        }
        for p in [GpuPrecision::F32, GpuPrecision::Df64Sums, GpuPrecision::Df64Full] {
            assert_eq!(GpuPrecision::parse(p.name()), Some(p));
            assert_eq!(GpuPrecision::from_code(p.code()), p);
        }
    }

    #[test]
    fn literals_round_trip() {
        for x in [std::f32::consts::PI, -8.742278e-8, 1.0 / 3.0, 2.5e-15] {
            assert_eq!(lit(x).trim_end_matches('f').parse::<f32>().unwrap(), x);
        }
        assert!(library(true).contains("const DF_PI = vec2<f32>("));
    }
}

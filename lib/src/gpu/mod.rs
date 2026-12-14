//! Native GPU kernel of the window selection (feature `gpu`): the whole of [`sar_filter`](crate::sar_filter)
//! as two WGSL compute passes on [wgpu](https://wgpu.rs) (Metal / Vulkan / DX12).
//!
//! # Why a custom kernel instead of Burn's `conv2d`
//!
//! [`parallel::narrow_select_burn`](crate::parallel::narrow_select_burn) evaluates every window
//! mean as a dense $N \times N$ convolution. For $N = 11$ that is
//! $28 \times 121 \times 2 \approx 6800$ multiply-adds per pixel (25 windows padded to 28
//! channels, real and imaginary part), although the windows are sparse. The CPU kernel only
//! reads the points of each window:
//!
//! $$U + \vert S_1(\theta_{q_0}) \vert = 121 + 33 = 154 \text{ reads per pixel} \quad (N = 11,\ w = 3),$$
//!
//! where $U$ is the union of the 4 sectors and $\Omega$, read once thanks to the shared-point
//! atoms of [`PreMask::narrow_down_with`] (instead of $4 \vert K_s \vert + \vert \Omega \vert = 269$).
//!
//! This kernel does the same as the CPU on the GPU: it walks the **same point lists** (the
//! $D_4$ walks of [`PreMask::iter_win`] and [`MaskList::iter_win`], expanded once on the host)
//! in the **same order**, and only for the one strip $q_0$ that is actually needed instead of
//! all $m$.
//!
//! # Passes
//!
//! For a band of input rows (see [Tiling](#tiling)), with $z$ uploaded once as
//! $(\Re z, \Im z) \in f_{32}^2$:
//!
//! 1. **`phasor`**, one invocation per pixel: $e^{j\psi}$ is computed **on the device**,
//!
//!    $$e^{j\psi} = \frac{z}{\vert z \vert} = \frac{z / a}{\vert z / a \vert},
//!      \quad a = \max(\vert \Re z \vert, \vert \Im z \vert), \qquad e^{j\psi} = 1 \text{ if } z = 0.$$
//!
//!    This equals $\cos\psi + j \sin\psi$ with $\psi = \arg z$ (the CPU's `gen_phase` then
//!    `e_pow_phase`) without any trigonometry, and so without the GPU's approximate
//!    `atan2` / `cos` / `sin`. Scaling by $a$ keeps $\vert z/a \vert^2 \in [1, 2]$, so no finite $z$
//!    overflows or underflows in $f_{32}$. $z = 0$ maps to $1$ because $\arg 0 = 0$ on the CPU.
//! 2. **`select`**, one invocation per interior centre $c = (i, j)$, exactly
//!    [`PreMask::narrow_down_with`] followed by [`MaskList::select_unchecked`]:
//!    * every atom $A_m$ (the points in exactly the windows of mask $m$) is summed once and added
//!      to the sums of its windows, giving $\Sigma_s$ for the 4 sectors and $\Sigma_\Omega$;
//!    * $h_s^2 = \vert \Sigma_s / \vert K_s \vert \vert^2$, $\hat s = \arg\max_s h_s^2$ with the lowest
//!      $s$ winning ties (strict $>$ from $-1$), and $h_\Omega^2 = \vert \Sigma_\Omega / 25 \vert^2$;
//!    * $q_0 = $ [`PreMask::sector_center_window`]$(\hat s)$ and $h_{q_0}^2$ over $S_1(\theta_{q_0})$;
//!    * $\hat q = q_\Omega$ if $h_\Omega^2 > h_{q_0}^2$, else $q_0$.
//!
//! The 6 output fields of a centre (24 bytes) are read back and widened to [`Selected`].
//!
//! # Precision
//!
//! The GPU computes in $f_{32}$ (most GPUs, Metal included, have no $f_{64}$); the CPU paths
//! stay in $f_{64}$. The algorithm and the summation order are the same, so the only
//! difference is rounding:
//!
//! * the phasor differs by $\lesssim 10^{-7}$ per component;
//! * a sum of $n \le 61$ unit phasors has an absolute error $\lesssim n\,\varepsilon_{32}$, so
//!   $h$ and $h^2$ agree with the CPU to $\approx 10^{-6}$;
//! * a decision (sector, $\Omega$ vs. strip) can differ only where the two competing $h^2$
//!   are that close on the CPU too. The tests check this: every disagreement must be such a
//!   near-tie.
//!
//! # Tiling
//!
//! Storage buffers have a size limit ([`wgpu::Limits::max_storage_buffer_binding_size`]).
//! The image is processed in bands of $h$ output rows, each reading its $h + 2e$ input rows,
//! with $h$ as large as the limits allow (usually one band). Every centre runs the same
//! kernel whatever the banding, so the result does not depend on it (checked by the tests).
//!
//! # Performance notes (what did **not** help)
//!
//! * **Shared-point atoms had no measurable effect here.** Switching this kernel from
//!   $4 \vert K_s \vert + \vert \Omega \vert = 269$ reads to the $U = 121$ atom reads (see
//!   [`PreMask::narrow_down_with`]) left the end-to-end time unchanged: 55.9 ms before and after
//!   (2048², $N = 11$, Criterion, within noise), while the same change made the CPU paths
//!   about 30 % faster. The run is bound by host $\leftrightarrow$ device transfers
//!   (32 MB of $z$ up, $24$ B $\times$ 4.15 M centres $\approx$ 100 MB of results down), not by
//!   the kernel's reads. The atoms were kept because they are not slower and keep the GPU
//!   summation order identical to the CPU's. Next lever: a smaller output record and
//!   overlapped bands, not fewer reads.
//! * Raw Vulkan instead of wgpu was considered and rejected: wgpu already runs on native
//!   Metal / Vulkan / DX12, and a different API cannot reduce transfer time.

use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};

use ndarray::Array2;
use num_complex::Complex;
use num_traits::Float;
use rayon::prelude::*;
use wgpu::util::DeviceExt;

use crate::Cancelled;
use crate::model::vieira::{MaskList, Narrowed, PreMask, Selected, ATOM_MASKS};

/// WGSL source of both passes.
const SHADER: &str = include_str!("select.wgsl");

/// Workgroup sizes, matching `@workgroup_size` in the shader.
const PHASOR_WG: u32 = 256;
const SELECT_WG: u32 = 16;
/// Largest workgroup count per dispatch dimension guaranteed by WebGPU.
const MAX_GROUPS: u32 = 65535;
/// Bytes of one output record (`Out` in the shader): 6 × 4.
const OUT_BYTES: u64 = 24;

/// Error creating the GPU context.
#[derive(Debug)]
pub enum GpuError {
    /// No adapter (GPU) is available.
    NoAdapter(String),
    /// The adapter refused to create a device.
    NoDevice(String),
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GpuError::NoAdapter(e) => write!(f, "no GPU adapter: {e}"),
            GpuError::NoDevice(e) => write!(f, "GPU device request failed: {e}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// Runs a future to completion on this thread. wgpu's native futures resolve without an
/// executor once the device is polled, so a spinning poll loop is enough (no extra dependency).
fn block_on<F: Future>(f: F) -> F::Output {
    let mut f = std::pin::pin!(f);
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    loop {
        if let std::task::Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

/// GPU context: device, queue and the two compiled pipelines. Create it once and reuse it
/// (shader compilation and device creation cost tens of milliseconds).
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    phasor: wgpu::ComputePipeline,
    select: wgpu::ComputePipeline,
    /// Largest storage buffer, bytes (min of the binding and buffer size limits).
    max_buffer: u64,
    adapter: String,
}

impl std::fmt::Debug for Gpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gpu").field("adapter", &self.adapter).field("max_buffer", &self.max_buffer).finish()
    }
}

impl Gpu {
    /// Picks the high-performance adapter (backends from `WGPU_BACKEND`, all by default) and
    /// compiles the shader. The device gets the adapter's own limits, so large images need few
    /// bands.
    pub fn new() -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| GpuError::NoAdapter(e.to_string()))?;
        let limits = adapter.limits();
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sar_filter"),
            required_limits: limits.clone(),
            ..Default::default()
        }))
        .map_err(|e| GpuError::NoDevice(e.to_string()))?;

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("select.wgsl"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None, // derived from the bindings each entry point uses
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let (phasor, select) = (pipeline("phasor"), pipeline("select"));
        let max_buffer = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        Ok(Self { device, queue, phasor, select, max_buffer, adapter: adapter.get_info().name })
    }

    /// Adapter name, e.g. `"Apple M2"`.
    pub fn adapter(&self) -> &str {
        &self.adapter
    }

    /// Output rows per band so that every buffer of the band fits [`Self::max_buffer`]:
    /// $8 (h + 2e)\,C \le L$ (input and phasor) and $24\, h\, (C - 2e) \le L$ (output).
    fn band_rows(&self, cols: usize, out_c: usize, e: usize) -> usize {
        let l = self.max_buffer as usize;
        let by_in = (l / (8 * cols.max(1))).saturating_sub(2 * e);
        let by_out = l / (OUT_BYTES as usize * out_c.max(1));
        by_in.min(by_out).max(1)
    }
}

/// Offset lists of one window set, expanded on the host in the CPU's order.
struct Lists {
    atoms: Vec<i32>,      // the union of sectors and Omega as pairs (dx, dy), grouped by atom
    atom_start: Vec<u32>, // ATOM_MASKS + 1 starts (in pairs)
    fine: Vec<i32>,       // all m strips, pairs
    fine_start: Vec<u32>, // m + 1 prefix offsets (in pairs)
    centre: [u32; 4],
}

impl Lists {
    fn new<const N: usize, const PP: usize>(mask: &MaskList<N, PP>) -> Self {
        let (mut atoms, mut atom_start) = (Vec::new(), vec![0u32, 0]);
        for m in 1..ATOM_MASKS {
            mask.pre.iter_atom(m, |dx, dy| atoms.extend([dx, dy]));
            atom_start.push((atoms.len() / 2) as u32);
        }
        let (mut fine, mut fine_start) = (Vec::new(), vec![0u32]);
        for q in 0..mask.num_windows() {
            mask.iter_win(q, |dx, dy| fine.extend([dx, dy]));
            fine_start.push((fine.len() / 2) as u32);
        }
        let centre = std::array::from_fn(|s| mask.pre.sector_center_window(s) as u32);
        Self { atoms, atom_start, fine, fine_start, centre }
    }
}

/// $z$ as interleaved $f_{32}$ pairs. `Complex<f32>` is `#[repr(C)]` `{re, im}`, so it is
/// reinterpreted without a copy; other `T` are converted in parallel.
fn as_f32_pairs<T: Float + Send + Sync + 'static>(arr: &[Complex<T>]) -> std::borrow::Cow<'_, [u8]> {
    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
        // SAFETY: T = f32 and `Complex<f32>` is `#[repr(C)]` with two f32 fields.
        let bytes = unsafe { std::slice::from_raw_parts(arr.as_ptr() as *const u8, std::mem::size_of_val(arr)) };
        return std::borrow::Cow::Borrowed(bytes);
    }
    let v: Vec<u8> = arr
        .par_iter()
        .flat_map_iter(|z| {
            let (re, im) = (z.re.to_f32().unwrap_or(f32::NAN), z.im.to_f32().unwrap_or(f32::NAN));
            re.to_ne_bytes().into_iter().chain(im.to_ne_bytes())
        })
        .collect();
    std::borrow::Cow::Owned(v)
}

/// [`sar_filter`](crate::sar_filter) on the GPU with the native kernel: same input, output
/// layout and algorithm, computed in $f_{32}$ (see the [module docs](self)).
pub fn sar_filter_gpu<T, const N: usize, const PP: usize>(
    window: &MaskList<N, PP>,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    gpu: &Gpu,
) -> Array2<Selected>
where
    T: Float + Send + Sync + 'static,
{
    sar_filter_gpu_cancellable(window, arr, rows, cols, gpu, &AtomicBool::new(false)).unwrap()
}

/// [`sar_filter_gpu`] that stops with [`Cancelled`] once `cancel` is set (checked between bands;
/// a running band finishes).
pub fn sar_filter_gpu_cancellable<T, const N: usize, const PP: usize>(
    window: &MaskList<N, PP>,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    gpu: &Gpu,
    cancel: &AtomicBool,
) -> Result<Array2<Selected>, Cancelled>
where
    T: Float + Send + Sync + 'static,
{
    let band = gpu.band_rows(cols, PreMask::<N, PP>::interior(rows, cols).1, N / 2);
    run(window, arr, rows, cols, gpu, band, cancel)
}

/// The kernel with an explicit band height (`band` output rows per dispatch).
fn run<T, const N: usize, const PP: usize>(
    window: &MaskList<N, PP>,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    gpu: &Gpu,
    band: usize,
    cancel: &AtomicBool,
) -> Result<Array2<Selected>, Cancelled>
where
    T: Float + Send + Sync + 'static,
{
    assert_eq!(arr.len(), rows * cols, "Array dimensions do not match input lenght");
    let e = N / 2;
    let (out_r, out_c) = PreMask::<N, PP>::interior(rows, cols);
    if out_r * out_c == 0 {
        return Ok(Array2::default((out_r, out_c)));
    }
    let (dev, lists) = (&gpu.device, Lists::new(window));
    let z = as_f32_pairs(arr);
    let storage = |label, data: &[u8]| {
        dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: data, usage: wgpu::BufferUsages::STORAGE })
    };
    let words = |v: &[i32]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>();
    let atoms = storage("atoms", &words(&lists.atoms));
    let atom_start = storage("atom_start", &lists.atom_start.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>());
    let fine = storage("fine", &words(&lists.fine));
    let fine_start = storage("fine_start", &lists.fine_start.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>());

    let mut out = Vec::with_capacity(out_r * out_c);
    for r0 in (0..out_r).step_by(band.max(1)) {
        if cancel.load(Ordering::Relaxed) {
            return Err(Cancelled);
        }
        let h = band.min(out_r - r0); // output rows of this band
        let in_rows = h + 2 * e; // input rows r0 .. r0 + h + 2e
        let n_in = in_rows * cols;
        let z_band = &z[8 * r0 * cols..8 * (r0 * cols + n_in)];

        let params: [u32; 12] = [
            in_rows as u32, cols as u32, out_c as u32, h as u32,
            e as u32, 0, n_in as u32, 0,
            lists.centre[0], lists.centre[1], lists.centre[2], lists.centre[3],
        ];
        let params = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: &params.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>(),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let zb = storage("z", z_band);
        let u = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("u"), size: 8 * n_in as u64, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false,
        });
        let out_size = OUT_BYTES * (h * out_c) as u64;
        let ob = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out"), size: out_size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        });
        let staging = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"), size: out_size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });

        let bind = |p: &wgpu::ComputePipeline, entries: &[(u32, &wgpu::Buffer)]| {
            let entries: Vec<_> = entries.iter().map(|(b, buf)| wgpu::BindGroupEntry { binding: *b, resource: buf.as_entire_binding() }).collect();
            dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &p.get_bind_group_layout(0), entries: &entries })
        };
        let bg_phasor = bind(&gpu.phasor, &[(0, &params), (1, &zb), (2, &u)]);
        let bg_select = bind(&gpu.select, &[(0, &params), (2, &u), (3, &atoms), (4, &fine), (5, &fine_start), (6, &ob), (7, &atom_start)]);

        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("phasor"), timestamp_writes: None });
            pass.set_pipeline(&gpu.phasor);
            pass.set_bind_group(0, &bg_phasor, &[]);
            let groups = (n_in as u32).div_ceil(PHASOR_WG);
            let gx = groups.min(MAX_GROUPS);
            pass.dispatch_workgroups(gx, groups.div_ceil(gx), 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("select"), timestamp_writes: None });
            pass.set_pipeline(&gpu.select);
            pass.set_bind_group(0, &bg_select, &[]);
            pass.dispatch_workgroups((out_c as u32).div_ceil(SELECT_WG), (h as u32).div_ceil(SELECT_WG), 1);
        }
        enc.copy_buffer_to_buffer(&ob, 0, &staging, 0, out_size);
        gpu.queue.submit([enc.finish()]);

        staging.map_async(wgpu::MapMode::Read, .., |r| r.expect("GPU readback failed"));
        dev.poll(wgpu::PollType::wait_indefinitely()).expect("GPU poll failed");
        {
            let view = staging.get_mapped_range(..).expect("GPU readback not mapped");
            out.extend(view.chunks_exact(OUT_BYTES as usize).map(|b| {
                let w = |k: usize| u32::from_ne_bytes(b[4 * k..4 * k + 4].try_into().unwrap());
                let f = |k: usize| f32::from_bits(w(k)) as f64;
                Selected {
                    coarse: Narrowed { sector: w(0) as usize, window: w(1) as usize, magnitude: f(2), omni_h2: f(3) },
                    window: w(4) as usize,
                    magnitude: f(5),
                }
            }));
        }
        staging.unmap();
    }
    Ok(Array2::from_shape_vec((out_r, out_c), out).unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::vieira::{PRE_WINDOWS, WINDOW11X11, WINDOW9X9};
    use num_complex::Complex64;
    use std::sync::OnceLock;

    /// Shared context; `None` (tests skipped with a message) on machines without a GPU.
    fn gpu() -> Option<&'static Gpu> {
        static G: OnceLock<Option<Gpu>> = OnceLock::new();
        G.get_or_init(|| Gpu::new().map_err(|e| eprintln!("GPU tests skipped: {e}")).ok()).as_ref()
    }

    /// Deterministic pseudo-random sequence in $[-1, 1)$.
    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    /// $z = A\, e^{j\psi}$ with random amplitude $A > 0$ and $\psi = f(x, y)$.
    fn image(rows: usize, cols: usize, seed: u64, f: impl Fn(f64, f64) -> f64) -> Vec<Complex<f32>> {
        let mut s = seed;
        (0..rows * cols)
            .map(|k| {
                let (x, y) = ((k % cols) as f64, (k / cols) as f64);
                let a = 0.1 + 10.0 * (lcg(&mut s) + 1.0);
                let z = Complex64::from_polar(a, f(x, y));
                Complex::new(z.re as f32, z.im as f32)
            })
            .collect()
    }

    /// $e^{j\psi}$ as the CPU computes it (from the same $f_{32}$ input), in $f_{64}$.
    fn cpu_phasor(z: &[Complex<f32>], rows: usize, cols: usize) -> Array2<Complex64> {
        let psi = crate::interferogram::gen_phase(z, rows, cols);
        crate::e_pow_phase(&psi).mapv(|v| Complex64::new(v.re as f64, v.im as f64))
    }

    /// $h_w^2$ of every candidate at centre $(i, j)$ on the CPU: 4 sectors, $\Omega$, all strips.
    fn cpu_h2<const N: usize, const PP: usize>(m: &MaskList<N, PP>, u: &Array2<Complex64>, i: usize, j: usize) -> (Vec<f64>, f64, Vec<f64>) {
        let h2 = |it: &dyn Fn(&mut dyn FnMut(i32, i32))| {
            let (mut s, mut n) = (Complex64::new(0.0, 0.0), 0.0);
            it(&mut |dx, dy| { s += u[((j as i32 + dy) as usize, (i as i32 + dx) as usize)]; n += 1.0; });
            s.norm_sqr() / (n * n)
        };
        let pre = (0..PRE_WINDOWS).map(|s| h2(&|f| m.pre.iter_win(s, f))).collect();
        let omni = h2(&|f| m.iter_win(m.omni(), f));
        let fine = (0..m.num_windows()).map(|q| h2(&|f| m.iter_win(q, f))).collect();
        (pre, omni, fine)
    }

    /// Tolerance of $f_{32}$ vs $f_{64}$ on $h$ and $h^2$ (sums of $\le 61$ unit phasors).
    const TOL: f64 = 1e-5;

    /// Core check: every field equals the $f_{64}$ CPU result up to [`TOL`], and every
    /// **decision** that differs is a near-tie on the CPU (the two competing $h^2$ within
    /// [`TOL`]), i.e. explained by rounding alone.
    fn matches_cpu<const N: usize, const PP: usize>(m: &MaskList<N, PP>, z: &[Complex<f32>], rows: usize, cols: usize, g: &Gpu) -> (usize, usize) {
        let e = N / 2;
        let gpu = sar_filter_gpu(m, z, rows, cols, g);
        let cpu = crate::sar_filter(m, z, rows, cols);
        assert_eq!(gpu.dim(), cpu.dim());
        let u = cpu_phasor(z, rows, cols);
        let (mut sector_ties, mut window_ties) = (0, 0);
        for (((r, c), a), b) in cpu.indexed_iter().zip(gpu.iter()) {
            let (pre, omni, fine) = cpu_h2(m, &u, c + e, r + e);
            assert!((a.coarse.magnitude - b.coarse.magnitude).abs() < TOL, "({r},{c}) {a:?} vs {b:?}");
            assert!((a.coarse.omni_h2 - b.coarse.omni_h2).abs() < TOL, "({r},{c}) {a:?} vs {b:?}");
            if a.coarse.sector != b.coarse.sector {
                // the GPU's sector must be (almost) as good as the CPU's
                assert!(pre[a.coarse.sector] - pre[b.coarse.sector] < TOL, "({r},{c}) sector: {pre:?}");
                sector_ties += 1;
                continue;
            }
            assert_eq!(a.coarse.window, b.coarse.window);
            if a.window != b.window {
                let hq = fine[a.coarse.window];
                assert!((omni - hq).abs() < TOL, "({r},{c}) window: omni {omni} vs strip {hq}");
                window_ties += 1;
                continue;
            }
            assert!((a.magnitude - b.magnitude).abs() < TOL, "({r},{c}) {a:?} vs {b:?}");
        }
        (sector_ties, window_ties)
    }

    /// Pass 1 alone: $\vert e^{j\psi} \vert = 1$, equal to $\cos\psi + j\sin\psi$, robust for
    /// tiny / huge $\vert z \vert$, and $z = 0 \mapsto 1$. Checked through $\Omega$ on a single
    /// centre: with all 25 samples equal to $v$, $h_\Omega = 1$ iff $\vert v \vert = 1$.
    #[test]
    fn phasor_is_unit_and_robust() {
        let Some(g) = gpu() else { return };
        let m = &*WINDOW11X11;
        for v in [Complex::new(3.0f32, -4.0), Complex::new(1e-30, 1e-30), Complex::new(-1e30, 2e30), Complex::new(0.0, 0.0), Complex::new(0.0, -7.0)] {
            let z = vec![v; 11 * 11];
            let s = sar_filter_gpu(m, &z, 11, 11, g)[(0, 0)];
            assert!((s.coarse.omni_h2 - 1.0).abs() < 1e-6, "{v}: {s:?}");
            assert!((s.coarse.magnitude - 1.0).abs() < 1e-6);
            assert!((s.magnitude - 1.0).abs() < 1e-6);
        }
    }

    /// $e^{j\psi}$ ignores the amplitude: scaling every pixel by its own $A > 0$ only changes
    /// rounding, so values agree to $10^{-6}$ and a decision may flip only at a near-tie
    /// (equal premask magnitudes, or $h_\Omega \approx h_{q_0}$).
    #[test]
    fn amplitude_invariant() {
        let Some(g) = gpu() else { return };
        let m = &*WINDOW11X11;
        let (rows, cols) = (40, 37);
        let f = |x: f64, y: f64| 0.7 * x - 0.4 * y + 0.02 * x * y;
        let a = sar_filter_gpu(m, &image(rows, cols, 1, f), rows, cols, g);
        let b = sar_filter_gpu(m, &image(rows, cols, 2, f), rows, cols, g);
        for (a, b) in a.iter().zip(b.iter()) {
            assert!((a.coarse.magnitude - b.coarse.magnitude).abs() < 1e-6, "{a:?} vs {b:?}");
            assert!((a.coarse.omni_h2 - b.coarse.omni_h2).abs() < 1e-6, "{a:?} vs {b:?}");
            if a.coarse.sector != b.coarse.sector {
                continue; // tie between sectors: the magnitudes above already agree
            }
            if a.window != b.window {
                assert!((a.coarse.omni_h2 - a.magnitude.min(b.magnitude).powi(2)).abs() < 1e-5, "{a:?} vs {b:?}");
                continue;
            }
            assert!((a.magnitude - b.magnitude).abs() < 1e-6, "{a:?} vs {b:?}");
        }
    }

    /// Theory: with fringes along $\theta_0$, $\psi = k(x \sin\theta_0 - y \cos\theta_0)$, the
    /// phase is constant along lines of direction $\theta_0$ and changes by $k d$ at distance
    /// $d$ across them. With a low fringe rate ($k = 0.25$ rad/px, so a premask wedge stays within
    /// one fringe):
    /// * the sector containing $\theta_0$ (sector $s$ covers $[\frac{s\pi}{4}, \frac{(s+1)\pi}{4}]$)
    ///   is the most homogeneous, so it wins;
    /// * its centre strip $q_0$ (angle $\theta_0$, $\vert d \vert \le \frac{w}{2}$) has
    ///   $h_{q_0} \approx 1 - \frac{k^2 \langle d^2 \rangle}{2} > 0.95$, while $\Omega$ reaches
    ///   $\vert d \vert$ up to $2\sqrt{2}$ and is less homogeneous, so the strip is kept.
    ///
    /// The $f_{64}$ CPU backend must reach the same decisions.
    #[test]
    fn picks_the_fringe_direction() {
        let Some(g) = gpu() else { return };
        let m = &*WINDOW11X11;
        for s in 0..PRE_WINDOWS {
            let q0 = m.pre.sector_center_window(s);
            let t = m.angle(q0);
            let (rows, cols) = (21, 21);
            let z = image(rows, cols, 3, |x, y| 0.25 * (x * t.sin() - y * t.cos()));
            let cpu = crate::sar_filter(m, &z, rows, cols);
            for (sel, c) in sar_filter_gpu(m, &z, rows, cols, g).iter().zip(cpu.iter()) {
                for x in [sel, c] {
                    assert_eq!(x.coarse.sector, s, "theta = {t}: {x:?}");
                    assert_eq!(x.window, q0, "theta = {t}: {x:?}");
                    assert!(x.magnitude > 0.95 && x.magnitude * x.magnitude > x.coarse.omni_h2, "{x:?}");
                }
            }
        }
    }

    /// Theory: a constant phase makes every window fully coherent, $h = 1$.
    #[test]
    fn constant_phase_is_coherent() {
        let Some(g) = gpu() else { return };
        let z = image(30, 30, 4, |_, _| 2.0);
        for s in sar_filter_gpu(&*WINDOW9X9, &z, 30, 30, g) {
            assert!((s.coarse.magnitude - 1.0).abs() < 1e-5 && (s.magnitude - 1.0).abs() < 1e-5);
            assert!((s.coarse.omni_h2 - 1.0).abs() < 1e-5);
        }
    }

    /// Matches the $f_{64}$ CPU backend (and hence `cpu` / `single`, which are bit-identical)
    /// on noisy fringes, 11×11 and 9×9, $f_{32}$ and $f_{64}$ input; disagreements only on
    /// near-ties, and those are rare.
    #[test]
    fn matches_cpu_backends() {
        let Some(g) = gpu() else { return };
        for (rows, cols, seed) in [(64, 64, 5), (97, 130, 6), (11, 11, 7), (12, 200, 8)] {
            let mut s = seed;
            let noise: Vec<f64> = (0..rows * cols).map(|_| lcg(&mut s)).collect();
            let z = image(rows, cols, seed, |x, y| 0.6 * x - 0.25 * y + 0.01 * x * y + 0.9 * noise[y as usize * cols + x as usize]);
            for (st, wt, n) in [
                { let (a, b) = matches_cpu(&*WINDOW11X11, &z, rows, cols, g); (a, b, (rows - 10) * (cols - 10)) },
                { let (a, b) = matches_cpu(&*WINDOW9X9, &z, rows, cols, g); (a, b, (rows - 8) * (cols - 8)) },
            ] {
                assert!((st + wt) * 100 <= n.max(100), "{st} sector + {wt} window near-ties of {n}");
            }
            // f64 input gives the same GPU result (it is uploaded as f32 either way)
            let z64: Vec<Complex<f64>> = z.iter().map(|v| Complex::new(v.re as f64, v.im as f64)).collect();
            assert_eq!(sar_filter_gpu(&*WINDOW11X11, &z64, rows, cols, g), sar_filter_gpu(&*WINDOW11X11, &z, rows, cols, g));
        }
    }

    /// Also agrees with the Burn backend (both $f_{32}$, different summation order).
    #[test]
    fn matches_burn_backend() {
        let Some(g) = gpu() else { return };
        let (rows, cols) = (60, 70);
        let mut s = 11;
        let noise: Vec<f64> = (0..rows * cols).map(|_| lcg(&mut s)).collect();
        let z = image(rows, cols, 9, |x, y| 0.5 * x + 0.3 * y + 0.8 * noise[y as usize * cols + x as usize]);
        let a = sar_filter_gpu(&*WINDOW11X11, &z, rows, cols, g);
        let b = crate::sar_filter_burn(&*WINDOW11X11, &z, rows, cols, &crate::parallel::Device::wgpu(Default::default()));
        let same = a.iter().zip(b.iter()).filter(|(a, b)| a.window == b.window && a.coarse.sector == b.coarse.sector).count();
        assert!(same * 100 >= 98 * a.len());
        for (a, b) in a.iter().zip(b.iter()).filter(|(a, b)| a.window == b.window && a.coarse.sector == b.coarse.sector) {
            assert!((a.magnitude - b.magnitude).abs() < TOL && (a.coarse.magnitude - b.coarse.magnitude).abs() < TOL);
        }
    }

    /// Banding does not change the result (bit for bit), for band heights that do and do not
    /// divide the number of output rows.
    #[test]
    fn bands_are_seamless() {
        let Some(g) = gpu() else { return };
        let (rows, cols) = (53, 41);
        let z = image(rows, cols, 10, |x, y| 0.9 * x - 0.2 * y + (0.3 * x * y).sin());
        let stop = AtomicBool::new(false);
        let whole = run(&*WINDOW11X11, &z, rows, cols, g, usize::MAX, &stop).unwrap();
        for band in [1, 2, 7, 43] {
            assert_eq!(run(&*WINDOW11X11, &z, rows, cols, g, band, &stop).unwrap(), whole, "band {band}");
        }
    }

    #[test]
    fn empty_and_cancel() {
        let Some(g) = gpu() else { return };
        let z = image(10, 40, 1, |x, _| x);
        assert_eq!(sar_filter_gpu(&*WINDOW11X11, &z, 10, 40, g).dim(), (0, 30));
        assert_eq!(sar_filter_gpu::<f32, 11, _>(&*WINDOW11X11, &[], 0, 0, g).dim(), (0, 0));
        let z = image(30, 30, 1, |x, _| x);
        assert_eq!(sar_filter_gpu_cancellable(&*WINDOW11X11, &z, 30, 30, g, &AtomicBool::new(true)), Err(Cancelled));
    }
}

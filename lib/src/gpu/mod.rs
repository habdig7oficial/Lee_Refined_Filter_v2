//! Native GPU kernels (feature `gpu`) on [wgpu](https://wgpu.rs) (Metal / Vulkan / DX12): the window
//! selection ([`sar_filter_gpu`], the whole of [`sar_filter`](crate::sar_filter)) and the full filter
//! ([`lee2020_filter_gpu`], the whole of [`lee2020_filter`](crate::lee2020_filter): selection, centre
//! revision, sigma range and MMSE), as WGSL compute passes with the data on the device from $z$ to
//! the result.
//!
//! # Why a custom kernel instead of Burn's `conv2d`
//!
//! [`parallel::sar_filter_burn_core`](crate::parallel::sar_filter_burn_core) evaluates every window
//! mean as a dense $N \times N$ convolution. For $N = 11$ that is
//! $28 \times 121 \times 2 \approx 6800$ multiply-adds per pixel (25 windows padded to 28
//! channels, real and imaginary part), although the windows are sparse. The CPU kernel only
//! reads the points of each window:
//!
//! $$U + \vert S\_1(\theta\_{q\_0}) \vert = 121 + 33 = 154 \text{ reads per pixel} \quad (N = 11,\ w = 3),$$
//!
//! where $U$ is the union of the 4 sectors and $\Omega$, read once thanks to the shared-point
//! atoms of the coarse step ([`coarse`](crate::model::coarse)) (instead of $4 \vert K\_s \vert + \vert \Omega \vert = 269$).
//!
//! This kernel does the same as the CPU on the GPU: it walks the **same point lists** (the
//! atoms and [`WindowSet::iter_win`] lists of the window set, expanded once on the host) in the
//! **same order**, and only for the one strip $q^\*$ that is actually needed instead of all $m$.
//!
//! **Any window set:** the lists, $q\_0(s)$ ([`WindowSet::pre_window`]), $e^{jk\gamma\_s}$ and the
//! IDW mode ([`WindowSet::idw_angle`], a uniform flag: $k = 2$ and $\bmod m$, or $k = 1$ and the
//! closest window without wrap) come from the host, so vieira's windows and the paper's
//! ([`LEE2020`](crate::model::lee::LEE2020)) run on the same shader.
//!
//! # Passes
//!
//! For a band of input rows (see [Tiling](#tiling)), with $z$ uploaded once as
//! $(\Re z, \Im z) \in f\_{32}^2$:
//!
//! 1. **`phasor`**, one invocation per pixel: $e^{j\psi}$ is computed **on the device**,
//!
//!    $$e^{j\psi} = \frac{z}{\vert z \vert} = \frac{z / a}{\vert z / a \vert},
//!      \quad a = \max(\vert \Re z \vert, \vert \Im z \vert), \qquad e^{j\psi} = 1 \text{ if } z = 0.$$
//!
//!    This equals $\cos\psi + j \sin\psi$ with $\psi = \arg z$ (the CPU's `gen_phase` then
//!    `e_pow_phase`) without any trigonometry, and so without the GPU's approximate
//!    `atan2` / `cos` / `sin`. Scaling by $a$ keeps $\vert z/a \vert^2 \in [1, 2]$, so no finite $z$
//!    overflows or underflows in $f\_{32}$. $z = 0$ maps to $1$ because $\arg 0 = 0$ on the CPU.
//! 2. **`select`**, one invocation per interior centre $c = (i, j)$, exactly
//!    the coarse kernel ([`coarse::narrow_down_with`](crate::model::coarse::narrow_down_with)) followed by
//!    [`select::select_unchecked`](crate::model::select::select_unchecked):
//!    * every atom $A\_m$ (the points in exactly the windows of mask $m$) is summed once and added
//!      to the sums of its windows, giving $\Sigma\_s$ for the 4 sectors and $\Sigma\_\Omega$;
//!    * $h\_s^2 = \vert \Sigma\_s / \vert K\_s \vert \vert^2$, $\hat s = \arg\max\_s h\_s^2$ with the lowest
//!      $s$ winning ties (strict $>$ from $-1$), and $h\_\Omega^2 = \vert \Sigma\_\Omega / 25 \vert^2$;
//!    * $q\_0 = $ [`WindowSet::pre_window`]$(\hat s)$ and $h\_{q\_0}^2$ over $S\_1(\theta\_{q\_0})$;
//!    * $\hat q = q\_\Omega$ if $h\_\Omega^2 > h\_{q\_0}^2$, else $q\_0$.
//!
//! The 7 output fields of a centre (28 bytes) are read back and widened to [`Selected`]; the full
//! filter instead runs one more pass on them and reads back only its result:
//!
//! 3. **`mmse`** (`mmse.wgsl`), one invocation per centre, see [The MMSE pass](#the-mmse-pass).
//!
//! # The MMSE pass
//!
//! [`lee2020_filter_gpu`] adds a fourth pass that reads the selection record of its centre (the
//! window $\hat q$ and $h\_{\hat q}$), the phasors $u\_k = e^{j\psi\_k}$ already on the device and the
//! noise table, and writes $(\hat\psi\_x, b, \vert\rho\vert, n)$ as 16 bytes, widened to
//! [`Filtered`]. Per centre $c$ (the CPU's [`mmse`](crate::model::mmse) step by step):
//!
//! 1. **Noise statistics.** $\rho$ = the coherence raster at $c$ (uploaded in $f\_{32}$, sliced
//!    per band like $z$) or $h\_{\hat q}$; $(\psi\_\xi, \sigma\_v^2)$ from the table of
//!    [`NoiseTable`](crate::noise::NoiseTable), uploaded once as 4 arrays (values and slopes of
//!    $\psi\_\xi$ and $\sigma\_v^2$), with the CPU's index map and monotone cubic Hermite formula:
//!
//!    $$t = \frac{n \arcsin(\min(\vert\rho\vert, \rho\_{max}))}{\arcsin\rho\_{max}} + 2, \quad
//!      i = \lfloor t \rfloor,\ s = t - i, \quad
//!      f(t) = h\_{00}(s) y\_i + h\_{10}(s) d\_i + h\_{01}(s) y\_{i+1} + h\_{11}(s) d\_{i+1}.$$
//!
//!    A [`NoiseStats`] without a table (direct integration) is tabulated once for the GPU.
//! 2. **Anchor.** $A = e^{j\varphi\_0}$, $\varphi\_0 = \arg \sum\_{3 \times 3} u\_k$ ($0$ for a zero sum,
//!    as `atan2(0, 0)` on the CPU).
//! 3. **No absolute phase.** Every angle is taken relative to a phasor,
//!    $\arg(u\_k \bar A) = \operatorname{wrap}(\psi\_k - \varphi\_0)$, which is the CPU's wrapped
//!    $f\_{64}$ difference; the result is $\varphi\_0$ + a relative value, wrapped to $(-\pi, \pi]$.
//! 4. **Revision** (Sec. II-B, when the options use it; $K$ is compiled into the pipeline, one
//!    per $K \in \\{0, 3, 5, 7, 9, 11\\}$, built on first use): $d\_k = \arg(u\_k \bar u\_c)$ over the
//!    $K \times K$ window with $d\_c = 0$ exactly. The centre is singular iff
//!    $\\#\\{d\_k \le 0\\} \le t$ or $\\#\\{d\_k \ge 0\\} \le t$ (that is $\psi\_c \lt \tilde\psi\_{(t+1)}$ or
//!    $\psi\_c > \tilde\psi\_{(n-t)}$), and then $\tilde\psi\_c = \psi\_c + \frac{1}{n - 2t}\sum\_{t \le \mathrm{rank}\_k \lt n - t} d\_k$.
//!    The ranks are counted ($\mathrm{rank}\_k = \\#\\{l : d\_l \lt d\_k \text{ or } (d\_l = d\_k, l \lt k)\\}$,
//!    $O(n^2)$, 81 comparisons for $3 \times 3$) instead of sorting: no data-dependent swaps.
//! 5. **Sigma range and MMSE** (eqs. 3–7) as on the CPU, in the anchor's frame: anchor offset
//!    $\alpha$ and range centre $\delta$ from the [`MmseVariant`], $d\_k = \operatorname{wrap}(\arg(u\_k \bar A) - \alpha)$
//!    kept iff $\delta - \psi\_\xi \lt d\_k \le \delta + \psi\_\xi$, then $n$, $\sum d$, $\sum d^2$ (and
//!    $\sum u\_k$ for the complex mean), $b = \max(0, (\mathrm{var} - \sigma\_v^2)/\mathrm{var})$ and
//!    $\hat\psi\_x = \operatorname{wrap}(\varphi\_0 + m + b \operatorname{wrap}(\psi\_c - m))$.
//!
//! **Agreement with the CPU** (tests: 4 variants × 2 centre values × 3 window sets, near-uniform
//! noise, every revision side, coherence raster): median $\vert\Delta\hat\psi\vert \approx 6 \times 10^{-8}$
//! rad and **no** centre off by more than $10^{-3}$ rad on the test images; on a 2048² image
//! 16 of 4.2 M centres (selection or range-boundary near-ties) were.
//!
//! **Pitfall found on the way:** $\arg(u\_c \bar u\_c)$ is not exactly $0$ on the GPU: the
//! compiler fuses $y x - x y$ into an `fma`, leaving a $\pm 10^{-8}$ residual that moved the
//! centre out of $\\#\\{d \ge 0\\}$ and flipped the rank test at 11 % of the centres. The centre's
//! $d\_c$ is therefore set to $0$ explicitly.
//!
//! **Cost:** the pass is hidden by the transfer: at 2048² the full filter (vieira 9×9, 67 ms)
//! is no slower than the selection alone (71 ms), because it reads back 16 instead of 28 bytes
//! per centre; 5.5× the rayon CPU filter (373 ms, same session).
//!
//! # Precision
//!
//! The GPU computes in $f\_{32}$ (most GPUs, Metal included, have no $f\_{64}$); the CPU paths
//! stay in $f\_{64}$. The algorithm and the summation order are the same, so the only
//! difference is rounding:
//!
//! * the phasor differs by $\lesssim 10^{-7}$ per component;
//! * a sum of $n \le 61$ unit phasors has an absolute error $\lesssim n\\,\varepsilon\_{32}$, so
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
//!   $4 \vert K\_s \vert + \vert \Omega \vert = 269$ reads to the $U = 121$ atom reads (see
//!   the coarse step) left the end-to-end time unchanged: 55.9 ms before and after
//!   (2048², $N = 11$, Criterion, within noise), while the same change made the CPU paths
//!   about 30 % faster. The run is bound by host $\leftrightarrow$ device transfers
//!   (32 MB of $z$ up, $24$ B $\times$ 4.15 M centres $\approx$ 100 MB of results down), not by
//!   the kernel's reads. The atoms were kept because they are not slower and keep the GPU
//!   summation order identical to the CPU's. Next lever: a smaller output record and
//!   overlapped bands, not fewer reads.
//! * **The IDW refinement costs about 19 ms** at 2048² (56 → 75 ms end to end): the
//!   `refine_select` pass reads the 16-byte coarse records of all 121 neighbours twice, once
//!   for $\mathrm{Max}\_c$ and once for the weights. Candidates: a separate max-map pass and a
//!   tile of the coarse map in workgroup memory (see `optimizations.md`, "Open").
//! * Raw Vulkan instead of wgpu was considered and rejected: wgpu already runs on native
//!   Metal / Vulkan / DX12, and a different API cannot reduce transfer time.

use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};

use ndarray::Array2;
use num_complex::Complex;
use num_traits::Float;
use rayon::prelude::*;
use wgpu::util::DeviceExt;

use crate::model::coarse::Narrowed;
use crate::model::lee::revise::{REVISE_SIZES, default_trim};
use crate::model::mmse::{CentreValue, Filtered, MmseVariant};
use crate::noise::NoiseStats;
use crate::{Cancelled, FilterOptions};
use crate::model::select::Selected;
use crate::model::vieira::ATOM_MASKS;
use crate::model::windows::{IdwAngle, WindowSet};

/// WGSL source of the selection passes.
const SHADER: &str = include_str!("select.wgsl");
/// WGSL source of the MMSE pass, with placeholders `__KREV__` / `__NREV__` for the revision side.
const MMSE_SHADER: &str = include_str!("mmse.wgsl");
/// Revision sides with a compiled MMSE pipeline: 0 (none) and [`REVISE_SIZES`].
const KREVS: [usize; 6] = [0, 3, 5, 7, 9, 11];

/// Workgroup sizes, matching `@workgroup_size` in the shader.
const PHASOR_WG: u32 = 256;
const SELECT_WG: u32 = 16;
/// Largest workgroup count per dispatch dimension guaranteed by WebGPU.
const MAX_GROUPS: u32 = 65535;
/// Bytes of one output record (`Out` in the shader): 7 × 4.
const OUT_BYTES: u64 = 28;
/// Bytes of one MMSE result (`FOut` in `mmse.wgsl`): phase, $b$, $\vert\rho\vert$, count.
const FOUT_BYTES: u64 = 16;
/// Bytes of one coarse-map record (`Coarse` in the shader), kept on the device: 4 × 4.
const COARSE_BYTES: u64 = 16;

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
    coarse: wgpu::ComputePipeline,
    select: wgpu::ComputePipeline,
    /// MMSE pipelines per revision side ([`KREVS`]), compiled on first use.
    mmse: [std::sync::OnceLock<wgpu::ComputePipeline>; 6],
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
        let (phasor, coarse, select) = (pipeline("phasor"), pipeline("coarse_step"), pipeline("refine_select"));
        let max_buffer = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        Ok(Self { device, queue, phasor, coarse, select, mmse: Default::default(), max_buffer, adapter: adapter.get_info().name })
    }

    /// Adapter name, e.g. `"Apple M2"`.
    pub fn adapter(&self) -> &str {
        &self.adapter
    }

    /// The MMSE pipeline for revision side `k` (0: none), compiled with `__KREV__` $= K$ on
    /// first use.
    fn mmse_pipeline(&self, k: usize) -> &wgpu::ComputePipeline {
        let i = KREVS.iter().position(|&x| x == k).expect("unsupported revision side");
        self.mmse[i].get_or_init(|| {
            let src = MMSE_SHADER.replace("__KREV__", &k.to_string()).replace("__NREV__", &(k * k).max(1).to_string());
            let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("mmse.wgsl"), source: wgpu::ShaderSource::Wgsl(src.into()) });
            self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("mmse"),
                layout: None,
                module: &module,
                entry_point: Some("mmse"),
                compilation_options: Default::default(),
                cache: None,
            })
        })
    }

    /// Output rows per band so that every buffer of the band fits [`Self::max_buffer`]:
    /// $8 (h + 4e)\\,C \le L$ (input and phasor), $16 (h + 2e)(C - 2e) \le L$ (coarse map) and
    /// $28\\, h\\, (C - 2e) \le L$ (output).
    fn band_rows(&self, cols: usize, out_c: usize, e: usize) -> usize {
        let l = self.max_buffer as usize;
        let by_in = (l / (8 * cols.max(1))).saturating_sub(4 * e);
        let by_coarse = (l / (COARSE_BYTES as usize * out_c.max(1))).saturating_sub(2 * e);
        let by_out = l / (OUT_BYTES as usize * out_c.max(1));
        by_in.min(by_coarse).min(by_out).max(1)
    }
}

/// Offset lists of one window set, expanded on the host in the CPU's order.
struct Lists {
    atoms: Vec<i32>,      // the union of sectors and Omega as pairs (dx, dy), grouped by atom
    atom_start: Vec<u32>, // ATOM_MASKS + 1 starts (in pairs)
    fine: Vec<i32>,       // all m strips, pairs
    fine_start: Vec<u32>, // m + 1 prefix offsets (in pairs)
    centre: [u32; 4],     // q0(s)
    idw: Vec<f32>,        // T_idw[r^2], T_idw[0] = 0
    e2: [f32; 8],         // e^{j k gamma_s}, s = 0..4, as (re, im) pairs (k = 1 literal, 2 doubled)
    literal: u32,         // 1: literal eq. 9, 0: doubled angle
}

impl Lists {
    fn new<W: WindowSet>(mask: &W) -> Self {
        let (mut atoms, mut atom_start) = (Vec::new(), vec![0u32, 0]);
        let at = mask.atoms();
        for m in 1..ATOM_MASKS {
            at.iter_atom(m, |dx, dy| atoms.extend([dx, dy]));
            atom_start.push((atoms.len() / 2) as u32);
        }
        let (mut fine, mut fine_start) = (Vec::new(), vec![0u32]);
        for q in 0..mask.num_windows() {
            mask.iter_win(q, |dx, dy| fine.extend([dx, dy]));
            fine_start.push((fine.len() / 2) as u32);
        }
        let centre = std::array::from_fn(|s| mask.pre_window(s) as u32);
        let idw = mask.idw_table().iter().map(|&v| v as f32).collect();
        let mode = mask.idw_angle();
        let p = mask.sector_phasors(mode);
        let e2 = std::array::from_fn(|k| if k % 2 == 0 { p[k / 2].re as f32 } else { p[k / 2].im as f32 });
        Self { atoms, atom_start, fine, fine_start, centre, idw, e2, literal: (mode == IdwAngle::Literal) as u32 }
    }
}

/// $z$ as interleaved $f\_{32}$ pairs. `Complex<f32>` is `#[repr(C)]` `{re, im}`, so it is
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
/// layout and algorithm, computed in $f\_{32}$ (see the [module docs](self)).
pub fn sar_filter_gpu<T, W: WindowSet>(
    window: &W,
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
pub fn sar_filter_gpu_cancellable<T, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    gpu: &Gpu,
    cancel: &AtomicBool,
) -> Result<Array2<Selected>, Cancelled>
where
    T: Float + Send + Sync + 'static,
{
    let band = gpu.band_rows(cols, W::interior(rows, cols).1, W::SIDE / 2);
    run(window, arr, rows, cols, gpu, band, cancel)
}

/// The kernel with an explicit band height (`band` output rows per dispatch).
fn run<T, W: WindowSet>(
    window: &W,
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
    let (out_r, out_c) = W::interior(rows, cols);
    let mut out = Vec::with_capacity(out_r * out_c);
    bands(window, arr, rows, cols, gpu, band, None, cancel, |view| {
        out.extend(view.chunks_exact(OUT_BYTES as usize).map(|b| {
            let w = |k: usize| u32::from_ne_bytes(b[4 * k..4 * k + 4].try_into().unwrap());
            let f = |k: usize| f32::from_bits(w(k)) as f64;
            Selected {
                coarse: Narrowed { sector: w(0) as usize, window: w(1) as usize, magnitude: f(2), omni_h2: f(3) },
                window: w(4) as usize,
                magnitude: f(5),
                refined: w(6) as usize,
            }
        }))
    })?;
    Ok(Array2::from_shape_vec((out_r, out_c), out).unwrap())
}

/// Host data of the MMSE pass ([`lee2020_filter_gpu`]).
struct MmseHost<'a> {
    pipeline: &'a wgpu::ComputePipeline,
    mparams: Vec<u8>,
    /// $\Omega$'s points, then every candidate strip (pairs).
    mlist: Vec<i32>,
    /// Starts of the strips in `mlist` (in pairs), $n\_w m + 1$ entries.
    mstart: Vec<u32>,
    /// Noise table, then the strip rule (edges and cells as $f\_{32}$).
    table: Vec<f32>,
    /// $\vert\rho\vert$ raster in $f\_{32}$, $R \times C$.
    coherence: Option<Vec<f32>>,
}

/// The band loop shared by [`run`] and [`run_filter`]: uploads, the passes `phasor`,
/// `coarse_step`, `refine_select` (and `mmse` when `mmse` is given) per band, and one readback
/// per band of the last pass's records, handed to `sink` in row-major order.
#[allow(clippy::too_many_arguments)]
fn bands<T, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    rows: usize,
    cols: usize,
    gpu: &Gpu,
    band: usize,
    mmse: Option<&MmseHost>,
    cancel: &AtomicBool,
    mut sink: impl FnMut(&[u8]),
) -> Result<(), Cancelled>
where
    T: Float + Send + Sync + 'static,
{
    assert_eq!(arr.len(), rows * cols, "Array dimensions do not match input lenght");
    let e = W::SIDE / 2;
    let (out_r, out_c) = W::interior(rows, cols);
    if out_r * out_c == 0 {
        return Ok(());
    }
    let (dev, lists) = (&gpu.device, Lists::new(window));
    let z = as_f32_pairs(arr);
    let storage = |label, data: &[u8]| {
        dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: data, usage: wgpu::BufferUsages::STORAGE })
    };
    let bytes = |v: &[u32]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>();
    let words = |v: &[i32]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>();
    let floats = |v: &[f32]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>();
    let atoms = storage("atoms", &words(&lists.atoms));
    let atom_start = storage("atom_start", &bytes(&lists.atom_start));
    let fine = storage("fine", &words(&lists.fine));
    let fine_start = storage("fine_start", &bytes(&lists.fine_start));
    let idw = storage("idw", &floats(&lists.idw));
    // MMSE: settings, Omega's list and the noise table, uploaded once
    let mm = mmse.map(|m| {
        let mp = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("mparams"), contents: &m.mparams, usage: wgpu::BufferUsages::UNIFORM });
        (mp, storage("mlist", &words(&m.mlist)), storage("table", &floats(&m.table)), storage("mstart", &bytes(&m.mstart)))
    });
    let rec = if mmse.is_some() { FOUT_BYTES } else { OUT_BYTES };

    for r0 in (0..out_r).step_by(band.max(1)) {
        if cancel.load(Ordering::Relaxed) {
            return Err(Cancelled);
        }
        // Output rows [r0, r0 + h) need the coarse map rows [cr0, cr1) (halo e, clipped to the
        // map: the valid-neighbours rule), which need the input rows [cr0, cr1 + 2e).
        let h = band.min(out_r - r0);
        let (cr0, cr1) = (r0.saturating_sub(e), (r0 + h + e).min(out_r));
        let coarse_rows = cr1 - cr0;
        let in_rows = coarse_rows + 2 * e;
        let n_in = in_rows * cols;
        let z_band = &z[8 * cr0 * cols..8 * (cr0 * cols + n_in)];

        let mut params = bytes(&[
            in_rows as u32, cols as u32, out_c as u32, h as u32,
            e as u32, n_in as u32, coarse_rows as u32, (r0 - cr0) as u32,
            lists.centre[0], lists.centre[1], lists.centre[2], lists.centre[3],
        ]);
        params.extend(floats(&lists.e2));
        // literal flag + padding: a uniform struct is a multiple of 16 bytes
        params.extend(bytes(&[lists.literal, 0, 0, 0]));
        let params = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: &params,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let zb = storage("z", z_band);
        let scratch = |label, size: u64, extra: wgpu::BufferUsages| {
            dev.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: wgpu::BufferUsages::STORAGE | extra, mapped_at_creation: false })
        };
        let u = scratch("u", 8 * n_in as u64, wgpu::BufferUsages::empty());
        let cb = scratch("coarse", COARSE_BYTES * (coarse_rows * out_c) as u64, wgpu::BufferUsages::empty());
        let ob = scratch("out", OUT_BYTES * (h * out_c) as u64, wgpu::BufferUsages::COPY_SRC);
        let out_size = rec * (h * out_c) as u64;
        let staging = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"), size: out_size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });

        let bind = |p: &wgpu::ComputePipeline, entries: &[(u32, &wgpu::Buffer)]| {
            let entries: Vec<_> = entries.iter().map(|(b, buf)| wgpu::BindGroupEntry { binding: *b, resource: buf.as_entire_binding() }).collect();
            dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &p.get_bind_group_layout(0), entries: &entries })
        };
        let bg_phasor = bind(&gpu.phasor, &[(0, &params), (1, &zb), (2, &u)]);
        let bg_coarse = bind(&gpu.coarse, &[(0, &params), (2, &u), (3, &atoms), (7, &atom_start), (8, &cb)]);
        let bg_select = bind(&gpu.select, &[(0, &params), (2, &u), (4, &fine), (5, &fine_start), (6, &ob), (8, &cb), (9, &idw)]);
        // the MMSE pass: coherence rows of the band (4-byte dummy without a raster) and the output
        let mmse_pass = mmse.zip(mm.as_ref()).map(|(m, (mp, mlist, table, mstart))| {
            let coh = match &m.coherence {
                Some(c) => storage("coherence", &floats(&c[cr0 * cols..cr0 * cols + n_in])),
                None => storage("coherence", &[0; 4]),
            };
            let fb = scratch("fout", out_size, wgpu::BufferUsages::COPY_SRC);
            let bg = bind(m.pipeline, &[(0, &params), (2, &u), (6, &ob), (10, mp), (11, mlist), (12, &coh), (13, table), (14, &fb), (15, mstart)]);
            (m.pipeline, bg, fb)
        });

        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let mut pass = |label, p: &wgpu::ComputePipeline, bg: &wgpu::BindGroup, groups: (u32, u32)| {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: None });
            pass.set_pipeline(p);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
        };
        let groups = (n_in as u32).div_ceil(PHASOR_WG);
        let gx = groups.min(MAX_GROUPS);
        let centres = ((out_c as u32).div_ceil(SELECT_WG), (h as u32).div_ceil(SELECT_WG));
        pass("phasor", &gpu.phasor, &bg_phasor, (gx, groups.div_ceil(gx)));
        pass("coarse", &gpu.coarse, &bg_coarse, ((out_c as u32).div_ceil(SELECT_WG), (coarse_rows as u32).div_ceil(SELECT_WG)));
        pass("refine_select", &gpu.select, &bg_select, centres);
        if let Some((p, bg, _)) = &mmse_pass {
            pass("mmse", p, bg, centres);
        }
        let last = mmse_pass.as_ref().map_or(&ob, |(_, _, fb)| fb);
        enc.copy_buffer_to_buffer(last, 0, &staging, 0, out_size);
        gpu.queue.submit([enc.finish()]);

        staging.map_async(wgpu::MapMode::Read, .., |r| r.expect("GPU readback failed"));
        dev.poll(wgpu::PollType::wait_indefinitely()).expect("GPU poll failed");
        sink(&staging.get_mapped_range(..).expect("GPU readback not mapped"));
        staging.unmap();
    }
    Ok(())
}

/// The full filter ([`lee2020_filter`](crate::lee2020_filter)) on the GPU with the native kernel:
/// the passes of [`sar_filter_gpu`] followed by the `mmse` pass, from $z$ to $\hat\psi\_x$ on the
/// device and one readback of the 16-byte result per centre, in $f\_{32}$ (see the
/// [module docs](self#the-mmse-pass)).
///
/// # Panics
///
/// As [`lee2020_filter`](crate::lee2020_filter): `coherence` of the wrong length, an unsupported
/// revision side or one larger than $N$, or a trim leaving no value.
#[allow(clippy::too_many_arguments)]
pub fn lee2020_filter_gpu<T, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    coherence: Option<&[f64]>,
    rows: usize,
    cols: usize,
    noise: &NoiseStats,
    opts: &FilterOptions,
    gpu: &Gpu,
) -> Array2<Filtered>
where
    T: Float + Send + Sync + 'static,
{
    lee2020_filter_gpu_cancellable(window, arr, coherence, rows, cols, noise, opts, gpu, &AtomicBool::new(false)).unwrap()
}

/// [`lee2020_filter_gpu`] that stops with [`Cancelled`] once `cancel` is set (checked between
/// bands; a running band finishes).
#[allow(clippy::too_many_arguments)]
pub fn lee2020_filter_gpu_cancellable<T, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    coherence: Option<&[f64]>,
    rows: usize,
    cols: usize,
    noise: &NoiseStats,
    opts: &FilterOptions,
    gpu: &Gpu,
    cancel: &AtomicBool,
) -> Result<Array2<Filtered>, Cancelled>
where
    T: Float + Send + Sync + 'static,
{
    let band = gpu.band_rows(cols, W::interior(rows, cols).1, W::SIDE / 2);
    run_filter(window, arr, coherence, rows, cols, noise, opts, gpu, band, cancel)
}

/// [`lee2020_filter_gpu_cancellable`] with an explicit band height.
#[allow(clippy::too_many_arguments)]
fn run_filter<T, W: WindowSet>(
    window: &W,
    arr: &[Complex<T>],
    coherence: Option<&[f64]>,
    rows: usize,
    cols: usize,
    noise: &NoiseStats,
    opts: &FilterOptions,
    gpu: &Gpu,
    band: usize,
    cancel: &AtomicBool,
) -> Result<Array2<Filtered>, Cancelled>
where
    T: Float + Send + Sync + 'static,
{
    if let Some(c) = coherence {
        assert_eq!(c.len(), rows * cols, "coherence raster must have rows * cols elements");
    }
    // the revision only where it is used, as on the CPU
    let needs_revision = opts.variant.uses_revised_centre() || opts.centre == CentreValue::Revised;
    let (k, trim) = match opts.revise {
        Some(k) => {
            assert!(REVISE_SIZES.contains(&k), "revision window side must be one of {REVISE_SIZES:?}, got {k}");
            assert!(k <= W::SIDE, "revision side {k} exceeds the window side {}", W::SIDE);
            let t = opts.trim.unwrap_or(default_trim(k * k));
            assert!(2 * t < k * k, "trim {t} leaves no value of {}", k * k);
            (if needs_revision { k } else { 0 }, t)
        }
        None => (0, 0),
    };
    let table = noise.table();
    let (rho_max, scale, extra, mut data) = table.gpu_data();
    let nodes = (data.len() / 4) as u32;
    let variant = match opts.variant {
        MmseVariant::Centre => 0u32,
        MmseVariant::Literal => 1,
        MmseVariant::Anchor => 2,
        MmseVariant::Complex => 3,
    };
    // the MMSE's strips: Omega, then strip q of every candidate width (one set without a rule)
    let m = window.num_windows();
    let mut mlist = Vec::new();
    window.iter_win(m, |dx, dy| mlist.extend([dx, dy]));
    let omega_len = (mlist.len() / 2) as u32;
    let rule = window.strip_rule();
    let n_w = rule.map_or(1, |r| r.widths.len());
    let mut mstart = vec![omega_len];
    for wi in 0..n_w {
        for q in 0..m {
            match rule {
                Some(_) => window.iter_strip(wi, q, |dx, dy| mlist.extend([dx, dy])),
                None => window.iter_win(q, |dx, dy| mlist.extend([dx, dy])),
            }
            mstart.push((mlist.len() / 2) as u32);
        }
    }
    let rule_off = data.len() as u32;
    let (n_psi, n_k) = rule.map_or((0, 0), |r| (r.psi_edges.len() as u32, r.k_edges.len() as u32));
    if let Some(r) = rule {
        data.extend(r.psi_edges.iter().chain(r.k_edges).map(|&v| v as f32));
        data.extend(r.table.iter().map(|&i| i as f32));
    }
    let mut mparams: Vec<u8> = [rho_max, scale, extra].iter().flat_map(|x| x.to_ne_bytes()).collect();
    let flags = [
        nodes, variant, (opts.centre == CentreValue::Revised) as u32, trim as u32, coherence.is_some() as u32,
        omega_len, m as u32, rule.is_some() as u32, n_psi, n_k, rule_off, 0, 0,
    ];
    mparams.extend(flags.iter().flat_map(|x| x.to_ne_bytes()));
    let host = MmseHost {
        pipeline: gpu.mmse_pipeline(k),
        mparams,
        mlist,
        mstart,
        table: data,
        coherence: coherence.map(|c| c.par_iter().map(|&v| v as f32).collect()),
    };
    let widths: Vec<f64> = rule.map_or(Vec::new(), |r| r.widths.to_vec());

    let (out_r, out_c) = W::interior(rows, cols);
    let mut out = Vec::with_capacity(out_r * out_c);
    bands(window, arr, rows, cols, gpu, band, Some(&host), cancel, |view| {
        out.extend(view.chunks_exact(FOUT_BYTES as usize).map(|b| {
            let w = |k: usize| u32::from_ne_bytes(b[4 * k..4 * k + 4].try_into().unwrap());
            let f = |k: usize| f32::from_bits(w(k)) as f64;
            let (n, wi) = (w(3) & 0xffff, (w(3) >> 16) as usize);
            Filtered { phase: f(0), b: f(1), rho: f(2), count: n, width: widths.get(wi).copied().unwrap_or(0.0) }
        }))
    })?;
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

    /// $z = A\\, e^{j\psi}$ with random amplitude $A > 0$ and $\psi = f(x, y)$.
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

    /// Tolerance of $f\_{32}$ vs $f\_{64}$ on $h$ and $h^2$ (sums of $\le 61$ unit phasors).
    const TOL: f64 = 1e-5;

    /// Pass 1 alone: $\vert e^{j\psi} \vert = 1$, equal to $\cos\psi + j\sin\psi$, robust for
    /// tiny / huge $\vert z \vert$, and $z = 0 \mapsto 1$. Checked through $\Omega$ on a single
    /// centre: with all 25 samples equal to $v$, $h\_\Omega = 1$ iff $\vert v \vert = 1$.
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
    /// (equal premask magnitudes, or $h\_\Omega \approx h\_{q\_0}$).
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
            if a.coarse.sector != b.coarse.sector || a.refined != b.refined {
                continue; // sector tie, or an IDW near-tie fed by one: the magnitudes above agree
            }
            if a.window != b.window {
                assert!((a.coarse.omni_h2 - a.magnitude.min(b.magnitude).powi(2)).abs() < 1e-5, "{a:?} vs {b:?}");
                continue;
            }
            assert!((a.magnitude - b.magnitude).abs() < 1e-6, "{a:?} vs {b:?}");
        }
    }

    /// Theory: with fringes along $\theta\_0$, $\psi = k(x \sin\theta\_0 - y \cos\theta\_0)$, the
    /// phase is constant along lines of direction $\theta\_0$ and changes by $k d$ at distance
    /// $d$ across them. With a low fringe rate ($k = 0.25$ rad/px, so a premask wedge stays within
    /// one fringe):
    /// * the sector containing $\theta\_0$ (sector $s$ covers $[\frac{s\pi}{4}, \frac{(s+1)\pi}{4}]$)
    ///   is the most homogeneous, so it wins;
    /// * its centre strip $q\_0$ (angle $\theta\_0$, $\vert d \vert \le \frac{w}{2}$) has
    ///   $h\_{q\_0} \approx 1 - \frac{k^2 \langle d^2 \rangle}{2} > 0.95$, while $\Omega$ reaches
    ///   $\vert d \vert$ up to $2\sqrt{2}$ and is less homogeneous, so the strip is kept.
    ///
    /// The $f\_{64}$ CPU backend must reach the same decisions.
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
                    // every neighbour votes for sector s, so the IDW keeps q0
                    assert_eq!(x.refined, q0, "theta = {t}: {x:?}");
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

    /// Matches the $f\_{64}$ CPU backend (and hence `cpu` / `single`, which are bit-identical)
    /// on noisy fringes, vieira 11×11 and 9×9 and the paper's windows (both IDW modes), $f\_{32}$
    /// and $f\_{64}$ input: values within rounding,
    /// and every differing decision (sector, IDW $q^\*$, $\Omega$) justified by a near-tie on the
    /// CPU, at most 2 % of the centres (`testutil::assert_matches_cpu`).
    #[test]
    fn matches_cpu_backends() {
        let Some(g) = gpu() else { return };
        for (rows, cols, seed) in [(64, 64, 5), (97, 130, 6), (11, 11, 7), (12, 200, 8), (25, 25, 9)] {
            let z = crate::testutil::noisy_fringes(rows, cols, seed);
            crate::testutil::assert_matches_cpu(&*WINDOW11X11, &z, rows, cols, &sar_filter_gpu(&*WINDOW11X11, &z, rows, cols, g), TOL);
            crate::testutil::assert_matches_cpu(&*WINDOW9X9, &z, rows, cols, &sar_filter_gpu(&*WINDOW9X9, &z, rows, cols, g), TOL);
            // the paper's windows: literal IDW (default) and doubled; vieira with literal
            use crate::model::{lee::LEE2020, windows::{IdwAngle, WithIdw}};
            crate::testutil::assert_matches_cpu(&LEE2020, &z, rows, cols, &sar_filter_gpu(&LEE2020, &z, rows, cols, g), TOL);
            let dbl = WithIdw::new(&LEE2020, IdwAngle::Doubled);
            crate::testutil::assert_matches_cpu(&dbl, &z, rows, cols, &sar_filter_gpu(&dbl, &z, rows, cols, g), TOL);
            let lit = WithIdw::new(&*WINDOW11X11, IdwAngle::Literal);
            crate::testutil::assert_matches_cpu(&lit, &z, rows, cols, &sar_filter_gpu(&lit, &z, rows, cols, g), TOL);
            // f64 input gives the same GPU result (it is uploaded as f32 either way)
            let z64: Vec<Complex<f64>> = z.iter().map(|v| Complex::new(v.re as f64, v.im as f64)).collect();
            assert_eq!(sar_filter_gpu(&*WINDOW11X11, &z64, rows, cols, g), sar_filter_gpu(&*WINDOW11X11, &z, rows, cols, g));
        }
    }

    /// Also agrees with the Burn backend (both $f\_{32}$, different summation order).
    #[test]
    fn matches_burn_backend() {
        let Some(g) = gpu() else { return };
        let (rows, cols) = (60, 70);
        let mut s = 11;
        let noise: Vec<f64> = (0..rows * cols).map(|_| lcg(&mut s)).collect();
        let z = image(rows, cols, 9, |x, y| 0.5 * x + 0.3 * y + 0.8 * noise[y as usize * cols + x as usize]);
        let a = sar_filter_gpu(&*WINDOW11X11, &z, rows, cols, g);
        let b = crate::sar_filter_burn(&*WINDOW11X11, &z, rows, cols, &crate::parallel::Device::wgpu(Default::default()));
        let agree = |a: &&Selected, b: &&Selected| a.window == b.window && a.refined == b.refined && a.coarse.sector == b.coarse.sector;
        let same = a.iter().zip(b.iter()).filter(|(a, b)| agree(a, b)).count();
        assert!(same * 100 >= 98 * a.len(), "{same} of {}", a.len());
        for (a, b) in a.iter().zip(b.iter()).filter(|(a, b)| agree(a, b)) {
            assert!((a.magnitude - b.magnitude).abs() < TOL && (a.coarse.magnitude - b.coarse.magnitude).abs() < TOL);
        }
    }

    /// Banding does not change the result (bit for bit), for band heights that do and do not
    /// divide the number of output rows: the coarse halo of $e$ rows (clipped to the map) gives
    /// every band's IDW exactly the neighbours of the whole-image run.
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
        assert_eq!(sar_filter_gpu::<f32, _>(&*WINDOW11X11, &[], 0, 0, g).dim(), (0, 0));
        let z = image(30, 30, 1, |x, _| x);
        assert_eq!(sar_filter_gpu_cancellable(&*WINDOW11X11, &z, 30, 30, g, &AtomicBool::new(true)), Err(Cancelled));
    }

    /// Compares [`lee2020_filter_gpu`] with the $f\_{64}$ CPU filter: returns the share of centres
    /// whose phase differs by more than $10^{-3}$ rad (wrapped), whose count differs, and the
    /// median phase difference.
    fn filter_diff<W: WindowSet>(w: &W, z: &[Complex<f32>], coh: Option<&[f64]>, rows: usize, cols: usize, opts: &FilterOptions, g: &Gpu) -> (f64, f64, f64) {
        let noise = crate::noise::NoiseConfig::new(4.0).build();
        let a = lee2020_filter_gpu(w, z, coh, rows, cols, &noise, opts, g);
        let b = crate::lee2020_filter_par(w, z, coh, rows, cols, &noise, opts);
        assert_eq!(a.dim(), b.dim());
        let n = a.len().max(1) as f64;
        let mut d: Vec<f64> = a.iter().zip(b.iter()).map(|(a, b)| {
            let x = a.phase - b.phase;
            (x - std::f64::consts::TAU * (x / std::f64::consts::TAU).round()).abs()
        }).collect();
        let phase = d.iter().filter(|&&x| x > 1e-3).count() as f64 / n;
        let count = a.iter().zip(b.iter()).filter(|(a, b)| a.count != b.count).count() as f64 / n;
        for (a, b) in a.iter().zip(b.iter()) {
            assert!(a.phase > -std::f64::consts::PI - 1e-6 && a.phase <= std::f64::consts::PI + 1e-6, "{a:?}");
            assert!((a.rho - b.rho).abs() < 1e-5, "{a:?} vs {b:?}");
        }
        d.sort_by(f64::total_cmp);
        (phase, count, d.get(d.len() / 2).copied().unwrap_or(0.0))
    }

    /// Every option against the CPU (`lee2020_filter_par`): 4 variants $\times$ 2 centre values
    /// $\times$ 3 window sets, on noisy fringes and on near-uniform noise ($\vert\rho\vert$ small:
    /// many pixels sit near a sigma-range boundary). The values agree to $f\_{32}$ rounding
    /// (median $\vert\Delta\hat\psi\vert < 10^{-6}$); a centre may differ only where a selection
    /// near-tie, a pixel on a range boundary or a rank tie of the revision flips on $f\_{32}$ vs
    /// $f\_{64}$: at most 0.5 % of the centres.
    #[test]
    fn filter_matches_cpu() {
        let Some(g) = gpu() else { return };
        use crate::model::lee::LEE2020;
        let mut s = 31;
        let (rows, cols) = (73, 91);
        let noise: Vec<f64> = (0..rows * cols).map(|_| lcg(&mut s)).collect();
        let data = [
            (97, 130, crate::testutil::noisy_fringes(97, 130, 21)),
            (rows, cols, image(rows, cols, 32, |x, y| 0.3 * x + 3.0 * noise[y as usize * cols + x as usize])),
        ];
        for (rows, cols, z) in &data {
            for variant in [MmseVariant::Centre, MmseVariant::Literal, MmseVariant::Anchor, MmseVariant::Complex] {
                for centre in [CentreValue::Observed, CentreValue::Revised] {
                    let o = FilterOptions { variant, centre, ..Default::default() };
                    for (name, (phase, count, median)) in [
                        ("vieira9", filter_diff(&*WINDOW9X9, z, None, *rows, *cols, &o, g)),
                        ("vieira11", filter_diff(&*WINDOW11X11, z, None, *rows, *cols, &o, g)),
                        ("lee", filter_diff(&LEE2020, z, None, *rows, *cols, &o, g)),
                    ] {
                        assert!(phase <= 5e-3 && count <= 5e-3 && median < 1e-6, "{name} {o:?}: {phase} {count} {median}");
                    }
                }
            }
        }
    }

    /// The coherence raster replaces $h\_{\hat q}$ as $\vert\rho\vert$ (read at the centre of every
    /// band), and every revision side, or none, matches the CPU.
    #[test]
    fn filter_options_match_cpu() {
        let Some(g) = gpu() else { return };
        let (rows, cols) = (64, 80);
        let z = crate::testutil::noisy_fringes(rows, cols, 41);
        let mut s = 42;
        let coh: Vec<f64> = (0..rows * cols).map(|_| 0.5 + 0.49 * lcg(&mut s)).collect();
        for revise in [None, Some(3), Some(5), Some(7), Some(9), Some(11)] {
            for trim in [None, Some(1)] {
                let o = FilterOptions { revise, trim, ..Default::default() };
                for c in [None, Some(&coh[..])] {
                    let (phase, count, median) = filter_diff(&*WINDOW11X11, &z, c, rows, cols, &o, g);
                    assert!(phase <= 5e-3 && count <= 5e-3 && median < 1e-6, "{o:?} coherence {}: {phase} {count} {median}", c.is_some());
                }
            }
        }
    }

    /// The adaptive strip width ([`ADAPTIVE9`](crate::model::vieira::ADAPTIVE9), 11×11) and fixed
    /// MMSE widths agree with the CPU: phase as in [`filter_matches_cpu`], and the width chosen per
    /// pixel the same except where $\hat k$ or $\psi\_\xi$ ($f\_{32}$ vs $f\_{64}$) sits on a bin edge:
    /// at most 0.5 % of the centres.
    #[test]
    fn adaptive_width_matches_cpu() {
        let Some(g) = gpu() else { return };
        use crate::model::vieira::{ADAPTIVE11, ADAPTIVE9, FIXED9};
        let noise = crate::noise::NoiseConfig::new(4.0).build();
        let mut s = 61;
        let (rows, cols) = (80, 96);
        let noise_px: Vec<f64> = (0..rows * cols).map(|_| lcg(&mut s)).collect();
        let coh: Vec<f64> = (0..rows * cols).map(|k| 0.3 + 0.65 * ((k * 7 % 101) as f64 / 101.0)).collect();
        let data = [
            crate::testutil::noisy_fringes(rows, cols, 62),
            image(rows, cols, 63, |x, y| 0.6 * x + 0.02 * y * y + 1.5 * noise_px[y as usize * cols + x as usize]),
        ];
        for z in &data {
            for c in [None, Some(&coh[..])] {
                let o = FilterOptions::default();
                macro_rules! cmp {
                    ($w:expr) => {{
                        let (phase, count, median) = filter_diff($w, z, c, rows, cols, &o, g);
                        assert!(phase <= 5e-3 && count <= 5e-3 && median < 1e-6, "{phase} {count} {median}");
                        let a = lee2020_filter_gpu($w, z, c, rows, cols, &noise, &o, g);
                        let b = crate::lee2020_filter_par($w, z, c, rows, cols, &noise, &o);
                        let differ = a.iter().zip(b.iter()).filter(|(a, b)| a.width != b.width).count();
                        assert!(differ as f64 <= 5e-3 * a.len() as f64, "width differs at {differ} of {}", a.len());
                    }};
                }
                cmp!(&ADAPTIVE9);
                cmp!(&ADAPTIVE11);
                cmp!(&FIXED9[0]);
                cmp!(&FIXED9[10]);
            }
        }
    }

    /// Theory: a constant phase $\psi\_0$ keeps every pixel in range with $\mathrm{var} = 0$, so
    /// $b = 0$ and $\hat\psi = \psi\_0$, with the full window counted.
    #[test]
    fn filter_constant_phase() {
        let Some(g) = gpu() else { return };
        let noise = crate::noise::NoiseConfig::new(4.0).build();
        let z = image(30, 30, 4, |_, _| -2.5);
        for x in lee2020_filter_gpu(&*WINDOW9X9, &z, None, 30, 30, &noise, &FilterOptions::default(), g) {
            assert!((x.phase + 2.5).abs() < 1e-6 && x.b == 0.0 && x.count > 0 && (x.rho - 1.0).abs() < 1e-5, "{x:?}");
        }
    }

    /// Banding does not change the full filter's result (bit for bit), with a coherence raster
    /// (sliced per band) and the 3×3 revision.
    #[test]
    fn filter_bands_are_seamless() {
        let Some(g) = gpu() else { return };
        let (rows, cols) = (47, 39);
        let z = crate::testutil::noisy_fringes(rows, cols, 51);
        let coh: Vec<f64> = (0..rows * cols).map(|k| 0.3 + 0.6 * ((k % 17) as f64 / 17.0)).collect();
        let noise = crate::noise::NoiseConfig::new(2.0).build();
        let (o, stop) = (FilterOptions::default(), AtomicBool::new(false));
        let whole = run_filter(&*WINDOW9X9, &z, Some(&coh), rows, cols, &noise, &o, g, usize::MAX, &stop).unwrap();
        for band in [1, 3, 10, 38] {
            assert_eq!(run_filter(&*WINDOW9X9, &z, Some(&coh), rows, cols, &noise, &o, g, band, &stop).unwrap(), whole, "band {band}");
        }
    }

    #[test]
    fn filter_empty_cancel_and_checks() {
        let Some(g) = gpu() else { return };
        let (noise, o) = (crate::noise::NoiseConfig::new(4.0).build(), FilterOptions::default());
        let z = image(8, 40, 1, |x, _| x);
        assert_eq!(lee2020_filter_gpu(&*WINDOW9X9, &z, None, 8, 40, &noise, &o, g).dim(), (0, 32));
        let z = image(30, 30, 1, |x, _| x);
        assert_eq!(lee2020_filter_gpu_cancellable(&*WINDOW9X9, &z, None, 30, 30, &noise, &o, g, &AtomicBool::new(true)), Err(Cancelled));
        let big = FilterOptions { revise: Some(11), ..o };
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| lee2020_filter_gpu(&*WINDOW9X9, &z, None, 30, 30, &noise, &big, g))).is_err());
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| lee2020_filter_gpu(&*WINDOW9X9, &z, Some(&[0.5; 3]), 30, 30, &noise, &o, g))).is_err());
    }
}

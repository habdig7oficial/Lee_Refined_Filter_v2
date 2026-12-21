//! WebAssembly bindings of the refined Lee filter (Lee et al., 2020), detached from the native
//! crates: the same [`lib`] code compiled for `wasm32-unknown-unknown`, with
//!
//! * **CPU**: the $f\_{64}$ CPU filter, single-threaded by default; with the `threads` feature,
//!   rayon runs on Web Workers ([`init_thread_pool`], needs a cross-origin-isolated page);
//! * **GPU**: the native WGSL kernels through wgpu's WebGPU backend ($f\_{32}$, the same shaders
//!   as on Metal / Vulkan / DX12), driven by the async entry points
//!   [`lib::gpu::lee2020_filter_gpu_async`], because a browser never lets a page block on the GPU.
//!
//! The filter returns, per interior centre ($(R - 2e) \times (C - 2e)$, $e = \lfloor N/2 \rfloor$),
//! the filtered phase $\hat\psi\_x$, the MMSE weight $b$, the coherence $\vert\rho\vert$ used, the
//! number $n$ of pixels in the sigma range and the MMSE strip width $w$ ($0$ for $\Omega$).
//!
//! ```js
//! import init, { initGpu, lee2020Filter, FilterOptions } from "./pkg/lee_filter.js";
//! await init();
//! const gpu = await initGpu();               // false without WebGPU: use device "cpu"
//! const o = new FilterOptions(); o.looks = 4; o.device = gpu ? "gpu" : "cpu";
//! const r = await lee2020Filter(z, rows, cols, o); // z: Float32Array (re, im) pairs
//! r.phase; r.rows; r.cols; r.device;
//! ```

use std::{cell::RefCell, rc::Rc, sync::atomic::AtomicBool};

use js_sys::{Float32Array, Uint32Array};
use lib::{
    FilterOptions as LibOptions,
    gpu::{FilteredPlanes, Gpu, Outputs},
    model::{
        lee::LEE2020,
        mmse::{CentreValue, Filtered, MmseVariant},
        vieira::{ADAPTIVE9, ADAPTIVE11, FIXED9, FIXED11, STRIP_WIDTHS},
        windows::WindowSet,
    },
    noise::NoiseConfig,
};
use ndarray::Array2;
use num_complex::Complex;
use wasm_bindgen::prelude::*;

#[cfg(feature = "threads")]
pub use wasm_bindgen_rayon::init_thread_pool;

thread_local! {
    /// The WebGPU context, created once by [`init_gpu`] (WebGPU objects live on one thread).
    static GPU: RefCell<Option<Rc<Gpu>>> = const { RefCell::new(None) };
}

/// Installs a panic hook that prints Rust panics to the browser console.
#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
}

/// Requests a WebGPU adapter and compiles the shaders. Resolves to `true` when the GPU is
/// usable, `false` when the browser has no WebGPU (then use `device = "cpu"`).
#[wasm_bindgen(js_name = initGpu)]
pub async fn init_gpu() -> bool {
    if GPU.with(|g| g.borrow().is_some()) {
        return true;
    }
    match Gpu::new_async().await {
        Ok(g) => {
            GPU.with(|c| *c.borrow_mut() = Some(Rc::new(g)));
            true
        }
        Err(e) => {
            web_log(&format!("lee_filter: WebGPU unavailable ({e}); use device \"cpu\""));
            false
        }
    }
}

/// Name of the WebGPU adapter, or `undefined` before a successful [`init_gpu`].
#[wasm_bindgen(js_name = gpuAdapter)]
pub fn gpu_adapter() -> Option<String> {
    GPU.with(|g| g.borrow().as_ref().map(|g| g.adapter().to_owned()))
}

/// Whether this build runs the CPU filter on several threads (feature `threads`).
#[wasm_bindgen(js_name = hasThreads)]
pub fn has_threads() -> bool {
    cfg!(feature = "threads")
}

/// Supported MMSE strip widths of vieira's windows (`FilterOptions.width`).
#[wasm_bindgen(js_name = supportedWidths)]
pub fn supported_widths() -> Vec<f64> {
    STRIP_WIDTHS.to_vec()
}

/// Settings of [`lee2020_filter`]; the defaults are the library's (vieira 9×9, adaptive MMSE
/// strip width, MMSE variant `"complex"`, revised centre, 3×3 revision, Lee noise model,
/// $\xi = 0.9$).
#[wasm_bindgen]
#[derive(Clone, Debug)]
pub struct FilterOptions {
    /// `"gpu"` (WebGPU, $f\_{32}$) or `"cpu"` ($f\_{64}$). Default `"gpu"`, falling back to the
    /// CPU with a console warning when WebGPU is unavailable.
    #[wasm_bindgen(getter_with_clone)]
    pub device: String,
    /// Number of looks $L$ of the interferogram (noise model). Default 1.
    pub looks: f64,
    /// Window side $N$: 9 or 11 for `"vieira"`, 11 for `"lee"`. Default 9.
    pub size: usize,
    /// `"vieira"` (default) or `"lee"` (the paper's windows, literal eq. 9).
    #[wasm_bindgen(getter_with_clone)]
    pub model: String,
    /// MMSE strip width $w$ of vieira's windows; `undefined` (default) picks it per pixel
    /// (adaptive), a value from [`supported_widths`] fixes it.
    pub width: Option<f64>,
    /// Side $K$ of the centre revision (3, 5, 7, 9, 11), 0 for none. Default 3.
    pub revise: usize,
    /// `"complex"` (default), `"anchor"`, `"literal"` or `"centre"`.
    #[wasm_bindgen(getter_with_clone)]
    pub variant: String,
    /// `"revised"` (default) or `"observed"`: the centre value eq. 6 filters.
    #[wasm_bindgen(getter_with_clone)]
    pub centre: String,
    /// Optional coherence raster $\vert\rho\vert$ ($R \times C$, row-major); without it the local
    /// estimate of the selected window is used.
    #[wasm_bindgen(getter_with_clone)]
    pub coherence: Option<Vec<f32>>,
}

#[wasm_bindgen]
impl FilterOptions {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            device: "gpu".into(),
            looks: 1.0,
            size: 9,
            model: "vieira".into(),
            width: None,
            revise: 3,
            variant: "complex".into(),
            centre: "revised".into(),
            coherence: None,
        }
    }
}

impl Default for FilterOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// Result of [`lee2020_filter`]: row-major arrays of the $(R - 2e) \times (C - 2e)$ centres.
#[wasm_bindgen]
pub struct FilterResult {
    rows: usize,
    cols: usize,
    device: String,
    phase: Vec<f32>,
    b: Vec<f32>,
    rho: Vec<f32>,
    count: Vec<u32>,
    width: Vec<f32>,
}

impl FilterResult {
    fn new(p: FilteredPlanes, device: &str) -> Self {
        Self { rows: p.rows, cols: p.cols, device: device.into(), phase: p.phase, b: p.b, rho: p.rho, count: p.count, width: p.width }
    }
}

#[wasm_bindgen]
impl FilterResult {
    /// Output rows $R - 2e$.
    #[wasm_bindgen(getter)]
    pub fn rows(&self) -> usize {
        self.rows
    }
    /// Output columns $C - 2e$.
    #[wasm_bindgen(getter)]
    pub fn cols(&self) -> usize {
        self.cols
    }
    /// Device that produced the result (`"gpu"` or `"cpu"`).
    #[wasm_bindgen(getter)]
    pub fn device(&self) -> String {
        self.device.clone()
    }
    /// Filtered phase $\hat\psi\_x \in (-\pi, \pi]$.
    #[wasm_bindgen(getter)]
    pub fn phase(&self) -> Float32Array {
        Float32Array::from(&self.phase[..])
    }
    /// MMSE weight $b \in [0, 1]$.
    #[wasm_bindgen(getter)]
    pub fn b(&self) -> Float32Array {
        Float32Array::from(&self.b[..])
    }
    /// Coherence $\vert\rho\vert$ used for the noise statistics.
    #[wasm_bindgen(getter)]
    pub fn rho(&self) -> Float32Array {
        Float32Array::from(&self.rho[..])
    }
    /// Pixels inside the sigma range.
    #[wasm_bindgen(getter)]
    pub fn count(&self) -> Uint32Array {
        Uint32Array::from(&self.count[..])
    }
    /// MMSE strip width $w$ (0 where $\Omega$ was selected).
    #[wasm_bindgen(getter)]
    pub fn width(&self) -> Float32Array {
        Float32Array::from(&self.width[..])
    }
}

fn web_log(msg: &str) {
    web_sys_console(msg);
}

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console, js_name = warn)]
    fn web_sys_console(s: &str);
}

/// The refined Lee filter of the interferogram `z` ($R \times C$, row-major, interleaved
/// $(\Re z, \Im z)$ `Float32Array` of length $2RC$).
///
/// Throws on invalid arguments (shape, size, width, variant, ...).
#[wasm_bindgen(js_name = lee2020Filter)]
pub async fn lee2020_filter(z: Vec<f32>, rows: usize, cols: usize, options: Option<FilterOptions>) -> Result<FilterResult, JsError> {
    let o = options.unwrap_or_default();
    if z.len() != 2 * rows * cols {
        return Err(JsError::new(&format!("z must hold 2 * rows * cols = {} floats, got {}", 2 * rows * cols, z.len())));
    }
    if let Some(c) = &o.coherence
        && c.len() != rows * cols
    {
        return Err(JsError::new("coherence must hold rows * cols values"));
    }
    if !(o.looks > 0.0 && o.looks.is_finite()) {
        return Err(JsError::new("looks must be > 0"));
    }
    let opts = LibOptions {
        revise: (o.revise != 0).then_some(o.revise),
        variant: match o.variant.as_str() {
            "complex" => MmseVariant::Complex,
            "anchor" => MmseVariant::Anchor,
            "literal" => MmseVariant::Literal,
            "centre" => MmseVariant::Centre,
            v => return Err(JsError::new(&format!("variant must be complex / anchor / literal / centre, got {v:?}"))),
        },
        centre: match o.centre.as_str() {
            "revised" => CentreValue::Revised,
            "observed" => CentreValue::Observed,
            v => return Err(JsError::new(&format!("centre must be revised / observed, got {v:?}"))),
        },
        ..Default::default()
    };
    if let Some(k) = opts.revise
        && (![3, 5, 7, 9, 11].contains(&k) || k > o.size)
    {
        return Err(JsError::new(&format!("revise must be 0 or one of 3, 5, 7, 9, 11 (at most size), got {k}")));
    }
    let width = match o.width {
        None => None,
        Some(w) => match STRIP_WIDTHS.iter().position(|&v| v == w) {
            Some(i) => Some(i),
            None => return Err(JsError::new(&format!("width must be one of {STRIP_WIDTHS:?}, got {w}"))),
        },
    };
    let device = match o.device.as_str() {
        "gpu" | "cpu" => o.device.clone(),
        d => return Err(JsError::new(&format!("device must be gpu / cpu, got {d:?}"))),
    };
    let z: Vec<Complex<f32>> = z.chunks_exact(2).map(|p| Complex::new(p[0], p[1])).collect();
    let coh: Option<Vec<f64>> = o.coherence.as_ref().map(|c| c.iter().map(|&v| v as f64).collect());
    let noise = NoiseConfig::new(o.looks).build();
    let job = Job { z: &z, coh: coh.as_deref(), rows, cols, noise: &noise, opts: &opts, device };
    match (o.model.as_str(), o.size, width) {
        ("vieira", 9, None) => job.run(&ADAPTIVE9).await,
        ("vieira", 11, None) => job.run(&ADAPTIVE11).await,
        ("vieira", 9, Some(i)) => job.run(&FIXED9[i]).await,
        ("vieira", 11, Some(i)) => job.run(&FIXED11[i]).await,
        ("lee", 11, None) => job.run(&LEE2020).await,
        ("lee", _, Some(_)) => Err(JsError::new("width applies to vieira's windows only")),
        (m, s, _) => Err(JsError::new(&format!("unsupported model / size: {m:?} {s} (vieira 9 or 11, lee 11)"))),
    }
}

/// One call's inputs, so the window-set dispatch stays one generic function.
struct Job<'a> {
    z: &'a [Complex<f32>],
    coh: Option<&'a [f64]>,
    rows: usize,
    cols: usize,
    noise: &'a lib::noise::NoiseStats,
    opts: &'a LibOptions,
    device: String,
}

impl Job<'_> {
    async fn run<W: WindowSet>(self, w: &W) -> Result<FilterResult, JsError> {
        let (r, c) = W::interior(self.rows, self.cols);
        let gpu = if self.device == "gpu" {
            let g = GPU.with(|g| g.borrow().clone());
            if g.is_none() {
                web_log("lee_filter: device \"gpu\" requested but initGpu() did not succeed; running on the CPU");
            }
            g
        } else {
            None
        };
        let p = match gpu {
            Some(g) => lib::gpu::lee2020_filter_gpu_async(w, self.z, self.coh, self.rows, self.cols, self.noise, self.opts, &g, Outputs::All).await,
            None => {
                let out: Array2<Filtered> = lib::lee2020_filter_cancellable(
                    w, self.z, self.coh, self.rows, self.cols, self.noise, self.opts, cfg!(feature = "threads"), &AtomicBool::new(false),
                )
                .map_err(|_| JsError::new("cancelled"))?;
                let col = |f: fn(&Filtered) -> f32| out.iter().map(f).collect::<Vec<f32>>();
                let p = FilteredPlanes {
                    rows: r,
                    cols: c,
                    phase: col(|f| f.phase as f32),
                    b: col(|f| f.b as f32),
                    rho: col(|f| f.rho as f32),
                    count: out.iter().map(|f| f.count).collect(),
                    width: col(|f| f.width as f32),
                };
                return Ok(FilterResult::new(p, "cpu"));
            }
        };
        Ok(FilterResult::new(p, "gpu"))
    }
}

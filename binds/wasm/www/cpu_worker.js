// The demo's multi-threaded CPU filter (pkg-threads/). It runs in a worker because a browser's
// main thread may not block (Atomics.wait is not allowed there), and the caller of a rayon job
// waits for it; wasm-bindgen-rayon requires calls from a worker for that reason.
// Messages: {z, rows, cols, options} -> {rows, cols, device, phase} | {error}.
const mod = await import("../pkg-threads/insar_phase_filter.js");
await mod.default();
const threads = navigator.hardwareConcurrency || 4;
await mod.initThreadPool(threads);
postMessage({ ready: true, threads });

onmessage = async ({ data: { z, rows, cols, options } }) => {
  try {
    const o = new mod.FilterOptions();
    Object.assign(o, options);
    o.device = "cpu";
    const r = mod.lee2020FilterSync(z, rows, cols, o);   // CPU only: no promise needed
    const phase = r.phase;
    postMessage({ rows: r.rows, cols: r.cols, device: `cpu (${threads} threads)`, phase }, [phase.buffer]);
  } catch (e) {
    postMessage({ error: String(e) });
  }
};

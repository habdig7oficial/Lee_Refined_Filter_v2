// WebGPU check of the browser package outside a browser: Deno implements WebGPU (on wgpu, over
// Metal / Vulkan / DX12), so it runs the same `pkg/` the page loads. For several configurations
// it compares the WebGPU result with the wasm CPU result (share of centres off by > 1e-3 rad,
// the tolerance of the native GPU tests: at most 0.5 %) and times both.
//
// Usage: deno run --allow-read deno_check.js [size]   (default 512; exits 1 on a failure)
import init, { initGpu, gpuAdapter, lee2020Filter, FilterOptions } from "./pkg/insar_phase_filter.js";

await init({ module_or_path: await Deno.readFile(new URL("./pkg/insar_phase_filter_bg.wasm", import.meta.url)) });
const n = Number(Deno.args[0] ?? 512);
const gpu = await initGpu();
console.log(`WebGPU: ${gpu ? gpuAdapter() : "unavailable"}; image ${n}x${n}`);

// noisy fringes (deterministic) and a coherence raster in [0.2, 0.95]
let s = 7;
const rnd = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
const z = new Float32Array(2 * n * n), coh = new Float32Array(n * n);
for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
  const a = 0.5 + rnd(), p = 0.05 * x * x / n - 0.3 * y + 1.2 * (rnd() - 0.5);
  z[2 * (y * n + x)] = a * Math.cos(p); z[2 * (y * n + x) + 1] = a * Math.sin(p);
  coh[y * n + x] = 0.2 + 0.75 * (x / n + y / n) / 2;
}

const configs = [
  ["default (vieira 9, adaptive)", {}],
  ["vieira 11", { size: 11 }],
  ["fixed w = 3", { width: 3 }],
  ["lee", { model: "lee", size: 11 }],
  ["coherence raster", { coherence: coh }],
  ["phase only", { outputs: "phase" }],
];
const run = async (device, set, reps) => {
  const o = new FilterOptions(); o.device = device; o.looks = 4;
  for (const [k, v] of Object.entries(set)) o[k] = v;
  let best = Infinity, r;
  for (let i = 0; i < reps; i++) {
    const t = performance.now(); r = await lee2020Filter(z, n, n, o); best = Math.min(best, performance.now() - t);
  }
  return [r, best];
};

// the options object is borrowed: reusing it for a second call keeps its values
{
  const o = new FilterOptions(); o.device = "cpu"; o.size = 11; o.outputs = "phase";
  const m = 64, zz = z.subarray(0, 2 * m * m);
  const [a, b] = [await lee2020Filter(zz, m, m, o), await lee2020Filter(zz, m, m, o)];
  if (a.rows !== m - 10 || b.rows !== m - 10 || b.b.length !== 0) { console.error("FAIL: options not reusable"); Deno.exit(1); }
}

let failed = false;
for (const [name, set] of configs) {
  const [c, tc] = await run("cpu", set, 2);
  let line = `${name.padEnd(30)} cpu (1 thread) ${tc.toFixed(0).padStart(6)} ms`;
  if (gpu) {
    const [g, tg] = await run("gpu", set, 5);
    const pg = g.phase, pc = c.phase;
    let off = 0;
    for (let i = 0; i < pg.length; i++) {
      const d = Math.abs(((pg[i] - pc[i] + 3 * Math.PI) % (2 * Math.PI)) - Math.PI);
      if (d > 1e-3) off++;
    }
    const ok = g.device === "gpu" && off * 200 <= pg.length && (set.outputs !== "phase" || g.b.length === 0);
    failed ||= !ok;
    line += `   gpu ${tg.toFixed(1).padStart(6)} ms   ${off} of ${pg.length} centres > 1e-3 rad (${(100 * off / pg.length).toFixed(3)} %) ${ok ? "ok" : "FAIL"}`;
  }
  console.log(line);
}
if (failed) { console.error("FAIL"); Deno.exit(1); }
console.log("ok");

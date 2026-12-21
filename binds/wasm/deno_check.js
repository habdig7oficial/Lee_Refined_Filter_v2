// WebGPU check of the browser package outside a browser: Deno implements WebGPU (on wgpu), so it
// runs the same `pkg/` the page loads. Compares the WebGPU result with the wasm CPU result and
// times both. Usage: deno run --allow-read deno_check.js [size]
import init, { initGpu, gpuAdapter, lee2020Filter, FilterOptions } from "./pkg/lee_filter.js";

await init({ module_or_path: await Deno.readFile(new URL("./pkg/lee_filter_bg.wasm", import.meta.url)) });
const n = Number(Deno.args[0] ?? 512);
const gpu = await initGpu();
console.log(`WebGPU: ${gpu ? gpuAdapter() : "unavailable"}`);

// noisy fringes (deterministic)
let s = 7;
const rnd = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
const z = new Float32Array(2 * n * n);
for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
  const a = 0.5 + rnd(), p = 0.05 * x * x / n - 0.3 * y + 1.2 * (rnd() - 0.5);
  z[2 * (y * n + x)] = a * Math.cos(p); z[2 * (y * n + x) + 1] = a * Math.sin(p);
}
const run = async (device) => {
  const o = new FilterOptions(); o.device = device; o.looks = 4;
  let best = Infinity, r;
  for (let i = 0; i < 4; i++) {
    const t = performance.now(); r = await lee2020Filter(z, n, n, o); best = Math.min(best, performance.now() - t);
  }
  return [r, best];
};
const [c, tc] = await run("cpu");
console.log(`cpu (1 thread): ${tc.toFixed(0)} ms for ${n}x${n}`);
if (gpu) {
  const [g, tg] = await run("gpu");
  const pg = g.phase, pc = c.phase;
  let off = 0;
  for (let i = 0; i < pg.length; i++) {
    const d = Math.abs(((pg[i] - pc[i] + 3 * Math.PI) % (2 * Math.PI)) - Math.PI);
    if (d > 1e-3) off++;
  }
  console.log(`gpu (${g.device}): ${tg.toFixed(0)} ms; ${off} of ${pg.length} centres differ from the cpu by > 1e-3 rad (${(100 * off / pg.length).toFixed(3)} %)`);
  if (g.device !== "gpu" || off * 200 > pg.length) { console.error("FAIL"); Deno.exit(1); }
}
console.log("ok");

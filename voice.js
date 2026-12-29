// Bengali text to speech in the browser: Indic Tiny TTS (sulabhkatiyar/indic-tiny-tts-bengali).
// The model's own Python code reads the text (through Pyodide), ONNX Runtime runs the three networks.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";
import { loadPyodide } from "https://cdn.jsdelivr.net/npm/pyodide@314.0.8/pyodide.mjs";
const SRC = "https://huggingface.co/sulabhkatiyar/indic-tiny-tts-bengali/resolve/7e1ca2947179f676e964de3dc9ff484c6948f71a/onnx/";
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.wasm.numThreads = 1;
let py, net, got = 0;

async function file(name) {
  const store = await caches.open("bangla-voice").catch(() => null), url = SRC + name, hit = store && await store.match(url);
  if (hit) { const b = await hit.arrayBuffer(); got += b.byteLength; postMessage({ type: "progress", bytes: got }); return b; }
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(`Could not download the voice (${r.status})`);
  const rd = r.body.getReader(), parts = [];
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); got += value.length; postMessage({ type: "progress", bytes: got }); }
  const blob = new Blob(parts);
  if (store) await store.put(url, new Response(blob)).catch(() => {});
  return blob.arrayBuffer();
}
async function start() {
  if (!net) {
    got = 0; const n = {};
    for (const g of ["text_encoder", "flow_decoder", "vocoder"]) n[g] = await ort.InferenceSession.create(new Uint8Array(await file(g + ".onnx")), { executionProviders: ["wasm"] });
    net = n;
  }
  if (!py) {
    const p = await loadPyodide(), z = await fetch("voice/reader.zip?v=1");
    if (!z.ok) throw new Error("Could not load the text reader");
    p.unpackArchive(await z.arrayBuffer(), "zip", { extractDir: "/reader" });
    p.runPython("import sys; sys.path.insert(0, '/reader'); import front");
    py = p.globals.get("front").ids;
  }
}
const f32 = (d, s) => new ort.Tensor("float32", d, s), i64 = (a, s) => new ort.Tensor("int64", BigInt64Array.from(a, BigInt), s);
const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());

// In-place inverse FFT without scaling, length a power of two.
function ifft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) { let b = n >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b; if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; } }
  for (let len = 2; len <= n; len <<= 1) for (let k = 0, h = len >> 1; k < h; k++) {
    const c = Math.cos(2 * Math.PI * k / len), s = Math.sin(2 * Math.PI * k / len);
    for (let i = k; i < n; i += len) { const q = i + h, a = re[q] * c - im[q] * s, b = re[q] * s + im[q] * c; re[q] = re[i] - a; im[q] = im[i] - b; re[i] += a; im[i] += b; }
  }
}
function istft(real, imag, T) {
  const N = 1024, hop = 256, F = 513, total = N + hop * (T - 1), y = new Float64Array(total), env = new Float64Array(total), re = new Float64Array(N), im = new Float64Array(N);
  const win = Float64Array.from({ length: N }, (_, i) => .5 - .5 * Math.cos(2 * Math.PI * i / N));
  for (let t = 0; t < T; t++) {
    for (let k = 0; k < F; k++) { re[k] = real[k * T + t]; im[k] = k && k < N / 2 ? imag[k * T + t] : 0; if (k && k < N / 2) { re[N - k] = re[k]; im[N - k] = -im[k]; } }
    ifft(re, im);
    for (let i = 0; i < N; i++) { y[t * hop + i] += re[i] / N * win[i]; env[t * hop + i] += win[i] * win[i]; }
  }
  return Float32Array.from({ length: total - N }, (_, i) => Math.max(-1, Math.min(1, y[i + N / 2] / env[i + N / 2])));
}
async function speak(ids, voice, speed) {
  const L = ids.length, male = voice === "male";
  const e = await net.text_encoder.run({ tokens: i64(ids, [1, L]), token_lengths: i64([L], [1]), language: i64([3], [1]), speaker: i64([male ? 7 : 6], [1]), style: i64([0], [1]) });
  const scale = (male ? 1.0033 : 1.0047) / speed, mu = e.mu_x.data, C = 100, ends = []; let sum = 0;
  for (let i = 0; i < L; i++) ends.push(sum += Math.ceil(Math.exp(e.logw.data[i])) * scale);
  const len = Math.max(1, Math.trunc(sum)), T = len + len % 2, m = new Float32Array(C * T), mask = new Float32Array(T);
  for (let j = 0, i = 0; j < len; j++) { while (i < L && ends[i] <= j) i++; if (i >= L) break; mask[j] = 1; for (let c = 0; c < C; c++) m[c * T + j] = mu[c * L + i]; }
  const x = Float32Array.from({ length: C * T }, () => gauss() * .667);
  for (let s = 0; s < 4; s++) {
    const { v } = await net.flow_decoder.run({ x: f32(x, [1, C, T]), mask: f32(mask, [1, 1, T]), mu: f32(m, [1, C, T]), t: f32(new Float32Array([s / 4]), [1]), cond: e.cond });
    for (let i = 0; i < x.length; i++) x[i] += v.data[i] / 4;
  }
  if (len < 2) return null;
  const mel = new Float32Array(C * len);
  for (let c = 0; c < C; c++) for (let j = 0; j < len; j++) mel[c * len + j] = x[c * T + j] * 2.2335198300533565 - 2.747226415510868;
  const o = await net.vocoder.run({ mel: f32(mel, [1, C, len]) });
  return istft(o.real.data, o.imag.data, len);
}
onmessage = async ({ data: { text, voice, speed } }) => {
  try {
    await start();
    if (text == null) return postMessage({ type: "ready" });
    postMessage({ type: "running" });
    const t = performance.now(), parts = [];
    for (const ids of JSON.parse(py(text))) { const w = ids.length ? await speak(ids, voice, speed || 1) : null; if (w) { if (parts.length) parts.push(new Float32Array(3600)); parts.push(w); } }
    const pcm = new Float32Array(parts.reduce((a, p) => a + p.length, 0)); let at = 0;
    for (const p of parts) { pcm.set(p, at); at += p.length; }
    postMessage({ type: "done", pcm, ms: performance.now() - t }, [pcm.buffer]);
  } catch (e) { postMessage({ type: "error", text: String(e.message || e).split("\n").filter(Boolean).pop() }); }
};

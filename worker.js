// Runs TinyASR (WebAssembly) off the page's main thread. Audio never leaves this browser.
const PACKS = { en: "en-ru-uk", ru: "en-ru-uk", uk: "en-ru-uk", bn: "bn", hi: "hi-mr-ur", mr: "hi-mr-ur", ur: "hi-mr-ur" };
let x, vad, para, lid = 0, model = 0, loaded = "";
const mem = () => new Uint8Array(x.memory.buffer);
const str = p => { const m = mem(); let e = p; while (m[e]) e++; return new TextDecoder().decode(m.slice(p, e)); };
const put = b => { const p = x.tinyasr_alloc(b.length); mem().set(b, p); return p; };
const bytesOf = a => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
const withBytes = (b, f) => { const p = put(b); try { return f(p, b.length); } finally { x.tinyasr_dealloc(p, b.length); } };
const withErr = f => { const p = x.tinyasr_alloc(512); try { mem()[p] = 0; const r = f(p, 512); if (!r) throw new Error(str(p) || "The engine refused the input"); return r; } finally { x.tinyasr_dealloc(p, 512); } };
const status = (text, part) => postMessage({ type: "status", text, part });

// Language packs are kept in a cache that the page's Remove button can clear.
async function get(url, label) {
  const store = url.endsWith(".tzf.gz") ? await caches.open("tinyasr-packs").catch(() => null) : null;
  const hit = store && await store.match(url);
  if (hit) return new Uint8Array(await hit.arrayBuffer());
  const r = await fetch(url, store ? { cache: "no-store" } : {});
  if (!r.ok) throw new Error(`Could not load ${url} (${r.status})`);
  if (!label) return new Uint8Array(await r.arrayBuffer());
  const total = +r.headers.get("content-length") || 0, rd = r.body.getReader(), parts = [];
  let n = 0;
  for (;;) {
    const { done, value } = await rd.read();
    if (done) break;
    parts.push(value); n += value.length;
    status(`${label}: ${(n / 1e6).toFixed(0)} MB`, total ? n / total : undefined);
  }
  const blob = new Blob(parts);
  if (store) await store.put(url, new Response(blob)).catch(() => {});
  return new Uint8Array(await blob.arrayBuffer());
}
const gunzip = async b => new Uint8Array(await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());

async function start() {
  if (x) return;
  status("Starting the engine");
  let w = await get("tinyasr-relaxed.wasm");
  if (!WebAssembly.validate(w)) w = await get("tinyasr.wasm");
  const e = (await WebAssembly.instantiate(w, { env: { now: () => performance.now() / 1000 } })).instance.exports;
  vad = await gunzip(await get("models/silero_vad.onnx.gz"));
  para = await gunzip(await get("models/tinypar.tpar.gz"));
  x = e;
}
async function detect(pcm) {
  if (!lid) {
    const b = await gunzip(await get("models/tinylid.bin.gz", "Language detector"));
    lid = withBytes(b, (p, n) => x.tinylid_load(p, n));
    if (!lid) throw new Error("The language detector did not load");
    withBytes(vad, (p, n) => x.tinylid_set_vad(lid, p, n));
  }
  status("Detecting the language");
  const head = pcm.subarray(0, 960000), out = x.tinyasr_alloc(64);
  try {
    const ok = withBytes(bytesOf(head), p => withBytes(new TextEncoder().encode(Object.keys(PACKS).join() + "\0"), c => x.tinylid_detect(lid, p, head.length, c, out, 32, out + 32)));
    if (ok !== 1) throw new Error("No speech was found in this audio");
    return { lang: str(out), p: new DataView(x.memory.buffer).getFloat32(out + 32, true) };
  } finally { x.tinyasr_dealloc(out, 64); }
}
async function loadPack(name) {
  if (loaded === name) return;
  const b = await gunzip(await get(`models/${name}.tzf.gz`, "Language pack"));
  status("Preparing the language pack");
  if (model) { x.tinyasr_free(model); model = 0; loaded = ""; }
  model = withErr((e, n) => withBytes(b, (p, l) => withBytes(vad, (v, vl) => x.tinyasr_load(p, l, v, vl, e, n))));
  withErr((e, n) => withBytes(para, (p, l) => x.tinyasr_set_para(model, p, l, e, n)));
  loaded = name;
}
function transcribe(pcm, lang) {
  const f = withErr((e, n) => withBytes(new TextEncoder().encode(lang + "\0"), l => x.tinyasr_file_new(model, l, 0, e, n)));
  const words = [], total = pcm.length / 16000;
  const drain = () => { for (let r; (r = x.tinyasr_file_next(f));) { words.push(...JSON.parse(str(r))); status("Transcribing", Math.min(1, x.tinyasr_file_position(f) / total)); } };
  try {
    for (let i = 0; i < pcm.length; i += 16000) { const c = pcm.subarray(i, i + 16000); withBytes(bytesOf(c), p => x.tinyasr_file_push(f, p, c.length)); drain(); }
    x.tinyasr_file_finish(f); drain();
  } finally { x.tinyasr_file_free(f); }
  return words;
}
onmessage = async ({ data: { pcm, lang, pack } }) => {
  try {
    if (pack) { await get(`models/${pack}.tzf.gz`, "Language pack"); return postMessage({ type: "packed" }); }
    await start();
    let p = null;
    if (lang === "auto") ({ lang, p } = await detect(pcm));
    await loadPack(PACKS[lang]);
    status("Transcribing", 0);
    const t = performance.now(), words = transcribe(pcm, lang);
    postMessage({ type: "done", words, lang, p, ms: performance.now() - t, sec: pcm.length / 16000 });
  } catch (e) { postMessage({ type: "error", text: e.message || String(e) }); }
};

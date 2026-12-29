// Runs Whisper in the browser through Transformers.js. The page ends this worker to cancel or to free its memory.
import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";
env.allowLocalModels = false;
env.useBrowserCache = true;
// Keep one copy only, in the cache that the Remove button clears, not a second one in the browser's own cache.
env.fetch = (u, o) => fetch(u, { ...o, cache: "no-store" });
let asr = null;
onmessage = async ({ data: m }) => {
  try {
    if (!asr) {
      const seen = {};
      asr = await pipeline("automatic-speech-recognition", m.model.repo, { device: m.model.device, dtype: m.model.dtype, progress_callback: p => {
        if (p.status !== "progress" || !p.loaded) return;
        seen[p.file] = p.loaded;
        postMessage({ type: "progress", bytes: Object.values(seen).reduce((a, b) => a + b, 0) });
      } });
    }
    if (!m.pcm) return postMessage({ type: "ready" });
    postMessage({ type: "running" });
    const t = performance.now();
    const r = await asr(m.pcm, { language: m.language, task: "transcribe", chunk_length_s: 30, stride_length_s: 5 });
    postMessage({ type: "done", text: r.text.trim(), ms: performance.now() - t, sec: m.pcm.length / 16000 });
  } catch (e) { postMessage({ type: "error", text: e.message || String(e) }); }
};

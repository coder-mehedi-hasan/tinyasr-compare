# TinyASR compare

Speech to text inside the browser with [TinyASR](https://github.com/dkaraush/tinyasr), plus a page that compares it with other speech models.

Live: https://coder-mehedi-hasan.github.io/tinyasr-compare/

Run locally: `python3 -m http.server 8765`, then open http://localhost:8765

## Credits

- Engine (`*.wasm`), models (`models/`) and benchmark figures: [TinyASR](https://github.com/dkaraush/tinyasr), Apache 2.0, see [LICENSE](LICENSE). Unmodified copies.
- `models/silero_vad.onnx.gz`: [Silero VAD](https://github.com/snakers4/silero-vad), MIT.
- Whisper (optional download from Hugging Face, by [onnx-community](https://huggingface.co/onnx-community)): OpenAI, run with [Transformers.js](https://github.com/huggingface/transformers.js).
- Bangla voice: [Indic Tiny TTS Bengali](https://huggingface.co/sulabhkatiyar/indic-tiny-tts-bengali) by Sulabh Katiyar, model CC BY 4.0, downloaded from Hugging Face. `voice/reader.zip` holds its text reader (MIT) with third-party word tables, some CC BY-SA 4.0: see [voice/LICENSE.md](voice/LICENSE.md) and the notices inside the zip. Only unused files were left out and a small `front.py` was added.
- Audio samples: [FLEURS](https://huggingface.co/datasets/google/fleurs) by Google, CC BY 4.0, converted to 16-bit WAV.

This is an independent demo, not made by the TinyASR project or Telegram.

/* SnipBG — on-device background remover
 * Model: ISNet (DIS) general-use, Apache-2.0 — quantized ONNX running in onnxruntime-web.
 * Images never leave the browser: decode → preprocess → local inference → alpha matte → PNG.
 */

const ORT_VERSION = '1.31.1';
const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
const ORT_URL = ORT_BASE + 'ort.all.min.mjs';

const MODEL = {
  name: 'ISNet (DIS) general-use',
  license: 'Apache-2.0',
  inputSize: 1024,
  // fp16 ONNX from Ko033/isnet-general-use-onnx (Apache-2.0), pinned to revision 5349b61.
  // Weight-only fp16 keeps the exact fp32 mask quality while halving the download.
  weights: {
    url: 'https://huggingface.co/Ko033/isnet-general-use-onnx/resolve/5349b617911fd60c619b52f32e2b593517b78df3/onnx/model_fp16.onnx',
    bytes: 88141111,
    sha256: '0857167263ad816d67c26852b99c2861e46a86c9a889527061a5eb2a6f90d32c',
    label: '88 MB',
  },
};

const CACHE_NAME = 'snipbg-model-v1';
const MAX_FILE_MB = 50;
const MAX_DIM = 8192;
const STEP_TIMEOUT_MS = 1000 * 60 * 5;

const $ = (id) => document.getElementById(id);
const els = {
  navToggle: $('navToggle'), siteNav: $('siteNav'),
  panelIdle: $('panelIdle'), panelProcessing: $('panelProcessing'), panelResult: $('panelResult'), panelError: $('panelError'),
  dropzone: $('dropzone'), fileInput: $('fileInput'), btnChoose: $('btnChoose'), btnPaste: $('btnPaste'),
  procTitle: $('procTitle'), procFile: $('procFile'), procThumb: $('procThumb'), btnCancel: $('btnCancel'),
  stepModel: $('stepModel'), stepModelMeta: $('stepModelMeta'), modelFill: $('modelFill'),
  stepEngine: $('stepEngine'), stepEngineMeta: $('stepEngineMeta'),
  stepCut: $('stepCut'), stepCutMeta: $('stepCutMeta'),
  resultMeta: $('resultMeta'), stage: $('stage'), stageTag: $('stageTag'), resultImg: $('resultImg'), originalImg: $('originalImg'), resultStats: $('resultStats'),
  btnDownload: $('btnDownload'), btnCopy: $('btnCopy'), btnNew: $('btnNew'),
  errorMsg: $('errorMsg'), btnRetry: $('btnRetry'), btnErrorNew: $('btnErrorNew'),
  engineDot: $('engineDot'), engineText: $('engineText'), toast: $('toast'),
};

/* ---------- runtime state ---------- */
let ort = null;                 // onnxruntime-web module
let engine = null;              // { session, backend: 'wasm'|'webgpu', dtype: 'fp16' }
let engineLoadPromise = null;   // in-flight engine load
let forceWasm = false;          // set if WebGPU failed at runtime
let current = null;             // { file, name, outW, outH, srcW, srcH, scaled, originalCanvas, originalUrl, resultBlob, resultUrl, seconds, backend }
let abortCtl = null;
let runId = 0;
let busy = false;
let toastTimer = null;

/* ---------- small helpers ---------- */
const fmtMB = (bytes) => (bytes / 1e6).toFixed(1);
const fmtBytes = (bytes) => bytes >= 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1000))} KB`;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function toast(msg) {
  els.toast.textContent = msg;
  els.toast.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => els.toast.classList.remove('show'), 3200);
}

function showPanel(which) {
  for (const [name, el] of Object.entries({ idle: els.panelIdle, processing: els.panelProcessing, result: els.panelResult, error: els.panelError })) {
    el.classList.toggle('active', name === which);
  }
}

function setStep(name, state, meta) {
  const el = name === 'model' ? els.stepModel : name === 'engine' ? els.stepEngine : els.stepCut;
  el.classList.remove('active', 'done', 'error');
  if (state) el.classList.add(state);
  const ico = el.querySelector('.step-ico');
  if (state === 'done') ico.textContent = '✓';
  else if (state === 'error') ico.textContent = '!';
  else ico.textContent = name === 'model' ? '1' : name === 'engine' ? '2' : '3';
  if (meta !== undefined) {
    const m = name === 'model' ? els.stepModelMeta : name === 'engine' ? els.stepEngineMeta : els.stepCutMeta;
    m.textContent = meta;
  }
  if (name === 'model') {
    els.modelFill.classList.toggle('indeterminate', state === 'active' && els.modelFill.dataset.indeterminate === '1');
  }
}

function setEngineLine(text, cls) {
  els.engineDot.className = 'dot' + (cls ? ' ' + cls : '');
  els.engineText.textContent = text;
}

function resetSteps(modelLabel = MODEL.weights.label) {
  setStep('model', null, modelLabel);
  els.modelFill.style.width = '0%';
  els.modelFill.classList.remove('indeterminate');
  els.modelFill.dataset.indeterminate = '0';
  setStep('engine', null, '');
  setStep('cut', null, '');
  els.stepCut.querySelector('.progress-track').style.display = 'none';
}

/* ---------- ORT bootstrap ---------- */
async function loadOrt() {
  if (ort) return ort;
  const mod = await import(ORT_URL);
  const o = mod.default && mod.default.env ? mod.default : mod;
  if (o.env?.wasm) {
    o.env.wasm.wasmPaths = ORT_BASE;
    o.env.wasm.numThreads = 1; // GitHub Pages cannot send COOP/COEP, so no SharedArrayBuffer workers
    o.env.wasm.proxy = false;
  }
  if (o.env) o.env.logLevel = 'error';
  ort = o;
  return o;
}

async function hasHardwareWebGpu() {
  if (forceWasm) return false;
  if (typeof navigator === 'undefined' || !navigator.gpu) return false;
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return false;
    if (adapter.isFallbackAdapter) return false;
    const info = adapter.info || {};
    const desc = `${info.vendor || ''} ${info.architecture || ''} ${info.description || ''} ${info.device || ''}`.toLowerCase();
    if (/swiftshader|llvmpipe|software|basic render/.test(desc)) return false;
    return true;
  } catch {
    return false;
  }
}

/* ---------- model download (with progress + Cache Storage) ---------- */
async function sha256Hex(buffer) {
  if (!crypto?.subtle) return null;
  const digest = await crypto.subtle.digest('SHA-256', buffer);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

async function fetchModelBytes(file, onProgress) {
  let cache = null;
  if ('caches' in window) {
    try { cache = await caches.open(CACHE_NAME); } catch { cache = null; }
  }
  if (cache) {
    try {
      const hit = await cache.match(file.url);
      if (hit) {
        const buf = await hit.arrayBuffer();
        if (buf.byteLength === file.bytes) {
          onProgress(file.bytes, file.bytes, true);
          return buf;
        }
        await cache.delete(file.url).catch(() => {});
      }
    } catch { /* cache unavailable — fall through to network */ }
  }

  let res;
  try {
    res = await fetch(file.url, { mode: 'cors', credentials: 'omit' });
  } catch (e) {
    const err = new Error('model-network');
    err.cause = e;
    throw err;
  }
  if (!res.ok) throw new Error(`model-http-${res.status}`);

  const total = Number(res.headers.get('content-length')) || file.bytes;
  if (!res.body || typeof res.body.getReader !== 'function') {
    const buf = await res.arrayBuffer();
    onProgress(buf.byteLength, buf.byteLength, false);
    return buf;
  }

  const reader = res.body.getReader();
  const chunks = [];
  let received = 0;
  let lastTick = 0;
  onProgress(0, total, false);
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    const now = performance.now();
    if (now - lastTick > 60) {
      lastTick = now;
      onProgress(received, total, false);
    }
  }
  onProgress(received, total, false);

  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length; }
  const buffer = bytes.buffer;

  if (cache) {
    try {
      const copy = buffer.slice(0);
      await cache.put(file.url, new Response(copy, { headers: { 'Content-Type': 'application/octet-stream' } }));
    } catch { /* storage quota or private mode — skip caching */ }
  }
  return buffer;
}

/* ---------- engine ---------- */
function describeEngine(e) {
  return e.backend === 'webgpu'
    ? `WebGPU acceleration (${MODEL.name} · ${MODEL.license})`
    : `WebAssembly on your CPU (${MODEL.name} · ${MODEL.license})`;
}

async function createEngine() {
  setEngineLine('Loading the local AI engine…', 'busy');
  resetSteps();

  const useGpu = await hasHardwareWebGpu();
  const list = useGpu ? [['webgpu', MODEL.weights], ['wasm', MODEL.weights]] : [['wasm', MODEL.weights]];
  let lastErr = null;

  for (const [backend, file] of list) {
    const run = runId;
    setStep('model', 'active', `0.0 / ${fmtMB(file.bytes)} MB`);
    els.modelFill.classList.remove('indeterminate');
    els.modelFill.style.width = '0%';
    els.procTitle.textContent = `Loading the AI model (${file.label})…`;
    let lastBuf = null;
    let lastHash = null;
    try {
      const buffer = await fetchModelBytes(file, (received, total, cached) => {
        if (run !== runId) return;
        const pct = Math.max(0, Math.min(100, Math.round((received / total) * 100)));
        els.modelFill.style.width = pct + '%';
        els.stepModelMeta.textContent = cached
          ? `Loaded from cache · ${fmtMB(file.bytes)} MB`
          : `${fmtMB(received)} / ${fmtMB(total)} MB · ${pct}%`;
        if (cached && lastHash !== 'cached') {
          lastHash = 'cached';
          els.procTitle.textContent = 'Loading the AI model from cache…';
        }
      });
      if (run !== runId) throw new DOMException('Aborted', 'AbortError');
      lastBuf = buffer;

      // integrity check against the pinned revision (skipped if SubtleCrypto is unavailable)
      if (file.sha256) {
        try {
          const hex = await sha256Hex(buffer);
          if (hex && hex !== file.sha256) throw new Error('model-integrity');
        } catch (e) {
          if (e && e.message === 'model-integrity') throw e;
        }
      }

      setStep('model', 'done', `Ready · ${fmtMB(file.bytes)} MB`);
      els.modelFill.style.width = '100%';
      setStep('engine', 'active', backend === 'webgpu' ? 'Starting WebGPU…' : 'Starting WebAssembly…');
      els.procTitle.textContent = 'Starting the local AI engine…';
      await sleep(30); // let the browser paint the progress state

      const mod = await loadOrt();
      const opts = backend === 'webgpu'
        ? { executionProviders: ['webgpu'], graphOptimizationLevel: 'all', logSeverityLevel: 3 }
        : { executionProviders: ['wasm'], graphOptimizationLevel: 'all', logSeverityLevel: 3 };
      const session = await mod.InferenceSession.create(buffer, opts);
      if (run !== runId) { try { await session.release?.(); } catch {} throw new DOMException('Aborted', 'AbortError'); }

      setStep('engine', 'done', backend === 'webgpu' ? 'WebGPU ready' : 'WASM ready');
      engine = { session, backend, dtype: 'fp16' };
      const stateText = `AI engine ready — ${describeEngine(engine)}${backend === 'wasm' ? ' · model cached' : ''}`;
      setEngineLine(stateText, 'ready');
      return engine;
    } catch (e) {
      if (e && (e.name === 'AbortError' || e.message === 'AbortError')) throw e;
      lastErr = e;
      if (backend === 'webgpu') {
        // hardware WebGPU failed — quietly fall back to the CPU path
        forceWasm = true;
        engine = null;
        try { await caches.open(CACHE_NAME).then((c) => c.delete(file.url)); } catch {}
        continue;
      }
      throw e;
    }
  }
  throw lastErr || new Error('engine');
}

async function ensureEngine() {
  if (engine) return engine;
  if (!engineLoadPromise) {
    engineLoadPromise = createEngine().finally(() => { engineLoadPromise = null; });
  }
  return engineLoadPromise;
}

/* ---------- inference ---------- */
let scratchCanvas = null;
function getScratch(w, h) {
  if (!scratchCanvas) scratchCanvas = document.createElement('canvas');
  if (scratchCanvas.width !== w) scratchCanvas.width = w;
  if (scratchCanvas.height !== h) scratchCanvas.height = h;
  return scratchCanvas;
}

function makeInputTensor(sourceCanvas) {
  const S = MODEL.inputSize;
  const c = getScratch(S, S);
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.clearRect(0, 0, S, S);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(sourceCanvas, 0, 0, S, S);
  const px = ctx.getImageData(0, 0, S, S).data;
  const n = S * S;
  const data = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    const j = i * 4;
    data[i] = px[j] / 255 - 0.5;
    data[n + i] = px[j + 1] / 255 - 0.5;
    data[2 * n + i] = px[j + 2] / 255 - 0.5;
  }
  const T = ort.Tensor || ort.default?.Tensor;
  return new T('float32', data, [1, 3, S, S]);
}

async function runInference(e, sourceCanvas, outW, outH) {
  const S = MODEL.inputSize;
  const inputName = (e.session.inputNames && e.session.inputNames[0]) || 'input_image';
  const outputName = (e.session.outputNames && e.session.outputNames[0]) || 'output_image';

  const input = makeInputTensor(sourceCanvas);
  const outputs = await e.session.run({ [inputName]: input });
  const out = outputs[outputName] || outputs[Object.keys(outputs)[0]];
  if (!out || !out.data) throw new Error('empty-output');

  // min-max normalise the sigmoid probability map (same convention as rembg)
  const raw = out.data;
  let min = Infinity, max = -Infinity;
  for (let i = 0; i < raw.length; i++) { const v = raw[i]; if (v < min) min = v; if (v > max) max = v; }
  if (!(max - min > 1e-4)) throw new Error('no-subject');
  const range = max - min;

  // 1024×1024 grayscale mask
  const maskCanvas = document.createElement('canvas');
  maskCanvas.width = S; maskCanvas.height = S;
  const mctx = maskCanvas.getContext('2d');
  const mimg = mctx.createImageData(S, S);
  for (let i = 0; i < S * S; i++) {
    const v = Math.max(0, Math.min(255, Math.round(((raw[i] - min) / range) * 255)));
    const j = i * 4;
    mimg.data[j] = v; mimg.data[j + 1] = v; mimg.data[j + 2] = v; mimg.data[j + 3] = 255;
  }
  mctx.putImageData(mimg, 0, 0);

  // upscale the matte to the original resolution and apply it as alpha
  const srcCtx = sourceCanvas.getContext('2d', { willReadFrequently: true });
  const src = srcCtx.getImageData(0, 0, outW, outH);
  const scaled = getScratch(outW, outH);
  const sctx = scaled.getContext('2d', { willReadFrequently: true });
  sctx.imageSmoothingEnabled = true;
  sctx.imageSmoothingQuality = 'high';
  sctx.clearRect(0, 0, outW, outH);
  sctx.drawImage(maskCanvas, 0, 0, outW, outH);
  const maskPx = sctx.getImageData(0, 0, outW, outH).data;

  const result = document.createElement('canvas');
  result.width = outW; result.height = outH;
  const rctx = result.getContext('2d');
  const outImg = rctx.createImageData(outW, outH);
  const sd = src.data, od = outImg.data, mp = maskPx;
  let visible = 0;
  for (let i = 0, n = outW * outH; i < n; i++) {
    const j = i * 4;
    od[j] = sd[j]; od[j + 1] = sd[j + 1]; od[j + 2] = sd[j + 2];
    const a = mp[j];
    od[j + 3] = a;
    if (a > 128) visible++;
  }
  if (visible < 4) throw new Error('no-subject');
  rctx.putImageData(outImg, 0, 0);
  return result;
}

function canvasToBlob(canvas, type) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('encode-failed'))), type, 0.95);
  });
}

/* ---------- file → image ---------- */
function validateFile(file) {
  if (!file) return 'No image was found.';
  const isImage = file.type ? file.type.startsWith('image/') : /\.(png|jpe?g|webp|gif|avif|bmp)$/i.test(file.name || '');
  if (!isImage) return 'That file isn’t an image. Please choose a PNG, JPG, WebP or GIF.';
  if (file.size > MAX_FILE_MB * 1048576) return `That image is too large (${fmtBytes(file.size)}). The limit is ${MAX_FILE_MB} MB.`;
  return null;
}

function baseName(name, fallback = 'image') {
  if (!name) return fallback;
  const clean = name.replace(/\.[^.]+$/, '').replace(/[\\/:*?"<>|]+/g, '-').trim();
  return clean || fallback;
}

function errorMessage(err) {
  const m = String((err && (err.message || err)) || err || '');
  if (m.startsWith('model-network') || (err && err.cause)) {
    return 'Couldn’t download the AI model (88 MB). Check your internet connection and try again. After the first successful load, the model is cached and SnipBG works offline.';
  }
  if (m.startsWith('model-http-')) return 'The AI model download failed (' + m.replace('model-http-', 'HTTP ') + '). Please try again in a moment.';
  if (m === 'model-integrity') return 'The downloaded AI model didn’t pass its integrity check. Please try again.';
  if (m === 'no-subject') return 'The AI couldn’t find a clear subject in this image. Try a photo with one main person or object against a distinct background.';
  if (m === 'decode' || m === 'image-decode') return 'We couldn’t read this image. Try a PNG, JPG or WebP file.';
  if (m === 'encode-failed') return 'Your browser couldn’t create the PNG file (it may be out of memory for an image this large). Try a smaller image.';
  if (/memory|alloc|out of bounds|RuntimeError/i.test(m)) {
    return 'Your browser ran out of memory while processing this image. Try a smaller image or close some other tabs and retry.';
  }
  if (m.toLowerCase().includes('abort')) return 'Processing was cancelled.';
  return 'Unexpected error: ' + (m.slice(0, 180) || 'unknown');
}

async function loadBitmap(file) {
  try {
    return await createImageBitmap(file);
  } catch {
    // fallback through <img> (older browsers / less common formats)
    const url = URL.createObjectURL(file);
    try {
      const img = new Image();
      img.src = url;
      await img.decode();
      return await createImageBitmap(img);
    } catch {
      throw new Error('image-decode');
    } finally {
      URL.revokeObjectURL(url);
    }
  }
}

function drawToCanvas(bitmap, w, h) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const ctx = c.getContext('2d');
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(bitmap, 0, 0, w, h);
  return c;
}

function revokeCurrent() {
  if (!current) return;
  if (current.resultUrl) URL.revokeObjectURL(current.resultUrl);
  if (current.originalUrl) URL.revokeObjectURL(current.originalUrl);
}

/* ---------- main flow ---------- */
async function processFile(file) {
  if (busy) { toast('Hang on — still working on the previous image.'); return; }
  const invalid = validateFile(file);
  if (invalid) { showError(invalid); return; }

  busy = true;
  const myRun = ++runId;
  abortCtl = new AbortController();
  revokeCurrent();
  current = null;

  const originalUrl = URL.createObjectURL(file);
  showPanel('processing');
  resetSteps();
  els.procFile.textContent = `${file.name || 'pasted image'} · ${fmtBytes(file.size)}`;
  els.procThumb.src = originalUrl;
  els.stepCut.querySelector('.progress-track').style.display = 'none';
  setStep('model', 'active', MODEL.weights.label);
  setStep('engine', null);
  setStep('cut', null);
  els.procTitle.textContent = 'Preparing your image…';
  els.btnCancel.disabled = false;

  try {
    const bitmap = await loadBitmap(file);
    if (myRun !== runId) throw new DOMException('Aborted', 'AbortError');
    const srcW = bitmap.width, srcH = bitmap.height;
    const longest = Math.max(srcW, srcH);
    const ratio = longest > MAX_DIM ? MAX_DIM / longest : 1;
    const outW = Math.max(1, Math.round(srcW * ratio));
    const outH = Math.max(1, Math.round(srcH * ratio));
    const originalCanvas = drawToCanvas(bitmap, outW, outH);
    try { bitmap.close && bitmap.close(); } catch {}

    // engine (downloads the model on first use)
    const e = await ensureEngine();
    if (myRun !== runId) throw new DOMException('Aborted', 'AbortError');

    // inference
    setStep('model', 'done', `Ready · ${fmtMB(MODEL.weights.bytes)} MB`);
    els.modelFill.style.width = '100%';
    setStep('engine', 'done', e.backend === 'webgpu' ? 'WebGPU ready' : 'WASM ready');
    setStep('cut', 'active', 'Running…');
    els.stepCut.querySelector('.progress-track').style.display = '';
    els.procTitle.textContent = 'Removing the background on your device…';
    setEngineLine('Removing background on your device…', 'busy');
    await sleep(30);

    let resultCanvas;
    const t0 = performance.now();
    try {
      resultCanvas = await runInference(e, originalCanvas, outW, outH);
    } catch (err) {
      if (e.backend === 'webgpu' && myRun === runId) {
        // GPU runtime failure → disable WebGPU and retry once on WASM
        forceWasm = true;
        try { await engine.session.release?.(); } catch {}
        engine = null;
        const e2 = await ensureEngine();
        if (myRun !== runId) throw new DOMException('Aborted', 'AbortError');
        resultCanvas = await runInference(e2, originalCanvas, outW, outH);
        e.backend = e2.backend; e.dtype = e2.dtype;
      } else {
        throw err;
      }
    }
    const seconds = (performance.now() - t0) / 1000;
    if (myRun !== runId) throw new DOMException('Aborted', 'AbortError');

    els.procTitle.textContent = 'Encoding the transparent PNG…';
    const blob = await canvasToBlob(resultCanvas, 'image/png');
    if (myRun !== runId) throw new DOMException('Aborted', 'AbortError');

    const resultUrl = URL.createObjectURL(blob);
    current = {
      file, name: file.name || 'pasted-image', srcW, srcH, outW, outH, scaled: ratio !== 1,
      originalUrl, resultUrl, resultBlob: blob, seconds, backend: e.backend,
    };
    busy = false;
    els.btnCancel.disabled = true;
    setStep('cut', 'done', `Done in ${seconds.toFixed(1)}s`);
    setEngineLine(`AI engine ready — ${describeEngine(e)}${e.backend === 'wasm' ? ' · model cached' : ''}`, 'ready');
    showResult();
  } catch (err) {
    const aborted = err && (err.name === 'AbortError' || err.message === 'AbortError');
    if (myRun !== runId) { if (aborted) return; return; } // superseded by cancel/new run
    busy = false;
    els.btnCancel.disabled = true;
    URL.revokeObjectURL(originalUrl);
    if (aborted) {
      engineLoadPromise = null;
      runId++;
      showPanel('idle');
      setEngineLine(engine ? `AI engine ready — ${describeEngine(engine)}` : 'AI engine idle — loads on your first image (88 MB, cached after)', engine ? 'ready' : '');
      toast('Cancelled.');
      return;
    }
    console.warn('[SnipBG] processing failed:', err);
    if (els.stepModel.classList.contains('active') || els.stepEngine.classList.contains('active')) {
      if (els.stepModel.classList.contains('active')) setStep('model', 'error', 'Failed');
      else setStep('engine', 'error', 'Failed');
    } else {
      setStep('cut', 'error', 'Failed');
    }
    setEngineLine(engine ? `AI engine ready — ${describeEngine(engine)}` : 'AI engine idle', engine ? 'ready' : '');
    showError(errorMessage(err), file);
  }
}

function showError(message, file) {
  els.errorMsg.textContent = message;
  els.btnRetry.hidden = !file;
  els.btnRetry.onclick = file ? () => { showPanel('idle'); processFile(file); } : null;
  showPanel('error');
}

function resetDownloads() {
  els.btnDownload.onclick = null;
  els.btnCopy.onclick = null;
}

function showResult() {
  const c = current;
  if (!c) return;
  resetDownloads();
  els.resultImg.src = c.resultUrl;
  els.originalImg.src = c.originalUrl;
  els.resultImg.hidden = false;
  els.originalImg.hidden = true;
  setView('cutout');
  setBg('checker');

  const nm = baseName(c.name, 'pasted-image');
  const downloadName = `${nm}-nobg.png`;
  els.resultMeta.textContent = `${c.name} · ${c.outW}×${c.outH} px${c.scaled ? ` (downscaled from ${c.srcW}×${c.srcH})` : ''} · ${fmtBytes(c.resultBlob.size)}`;

  els.resultStats.innerHTML = '';
  const addStat = (label, value) => {
    const s = document.createElement('span');
    s.append(label + ' ');
    const b = document.createElement('strong');
    b.textContent = value;
    s.append(b);
    els.resultStats.append(s);
  };
  addStat('Output', `${c.outW}×${c.outH} px transparent PNG`);
  addStat('File size', fmtBytes(c.resultBlob.size));
  addStat('Processing', `${c.seconds.toFixed(1)} s`);
  addStat('Engine', c.backend === 'webgpu' ? 'WebGPU (on-device)' : 'WASM (on-device)');

  els.btnDownload.onclick = () => {
    const a = document.createElement('a');
    a.href = c.resultUrl;
    a.download = downloadName;
    document.body.append(a);
    a.click();
    a.remove();
    toast(`Saved ${downloadName}`);
  };

  els.btnCopy.onclick = async () => {
    try {
      if (!navigator.clipboard || !window.ClipboardItem) throw new Error('unsupported');
      await navigator.clipboard.write([new ClipboardItem({ 'image/png': c.resultBlob })]);
      toast('Transparent PNG copied to the clipboard.');
    } catch {
      toast('Clipboard copy isn’t supported in this browser — use Download instead.');
    }
  };

  // keep the original URL alive for the Original preview
  if (c.originalUrl) els.originalImg.src = c.originalUrl;
  showPanel('result');
}

function setBg(bg) {
  els.stage.classList.remove('bg-checker', 'bg-white', 'bg-black');
  els.stage.classList.add('bg-' + bg);
  document.querySelectorAll('[data-bg]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.bg === bg)));
  updateStageTag();
}

const BG_LABEL = { checker: 'Transparent', white: 'White', black: 'Black' };
let currentBg = 'checker';
let currentView = 'cutout';

function updateStageTag() {
  let bg = 'checker';
  for (const k of ['checker', 'white', 'black']) if (els.stage.classList.contains('bg-' + k)) bg = k;
  currentBg = bg;
  els.stageTag.textContent = currentView === 'original' ? 'Original image' : `Cutout · ${BG_LABEL[bg]}`;
}

function setView(view) {
  currentView = view;
  document.querySelectorAll('[data-view]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.view === view)));
  if (current) {
    els.resultImg.hidden = view !== 'cutout';
    els.originalImg.hidden = view !== 'original';
  }
  updateStageTag();
}

function resetToIdle() {
  runId++;
  busy = false;
  abortCtl?.abort?.();
  abortCtl = null;
  els.btnCancel.disabled = true;
  els.procThumb.removeAttribute('src');
  revokeCurrent();
  current = null;
  els.resultImg.removeAttribute('src');
  els.originalImg.removeAttribute('src');
  showPanel('idle');
}

/* ---------- UI wiring ---------- */
function openPicker() { els.fileInput.value = ''; els.fileInput.click(); }

els.btnChoose.addEventListener('click', (e) => { e.stopPropagation(); openPicker(); });
els.btnPaste.addEventListener('click', async (e) => {
  e.stopPropagation();
  try {
    if (navigator.clipboard?.read) {
      const items = await navigator.clipboard.read();
      for (const item of items) {
        const type = item.types.find((t) => t.startsWith('image/'));
        if (type) { const blob = await item.getType(type); processFile(new File([blob], 'pasted-image.png', { type })); return; }
      }
      toast('No image found in your clipboard.');
    } else {
      toast('Press Ctrl+V (⌘+V on Mac) to paste an image.');
    }
  } catch {
    toast('Press Ctrl+V (⌘+V on Mac) to paste an image.');
  }
});

els.dropzone.addEventListener('click', (e) => { if (!e.target.closest('button')) openPicker(); });
els.dropzone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openPicker(); }
});
els.fileInput.addEventListener('change', () => {
  const f = els.fileInput.files && els.fileInput.files[0];
  if (f) processFile(f);
});

let dragDepth = 0;
const hasFiles = (e) => e.dataTransfer && [...(e.dataTransfer.types || [])].includes('Files');
els.dropzone.addEventListener('dragenter', (e) => { if (hasFiles(e)) { e.preventDefault(); dragDepth++; els.dropzone.classList.add('dragover'); } });
els.dropzone.addEventListener('dragover', (e) => { if (hasFiles(e)) { e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; } });
els.dropzone.addEventListener('dragleave', () => { dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) els.dropzone.classList.remove('dragover'); });
els.dropzone.addEventListener('drop', (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  dragDepth = 0;
  els.dropzone.classList.remove('dragover');
  const f = e.dataTransfer.files && e.dataTransfer.files[0];
  if (f) processFile(f);
});
// don't let a dropped file navigate the tab when it lands outside the dropzone
window.addEventListener('dragover', (e) => { if (hasFiles(e)) e.preventDefault(); });
window.addEventListener('drop', (e) => { if (hasFiles(e)) e.preventDefault(); });

window.addEventListener('paste', (e) => {
  const items = e.clipboardData?.items ? [...e.clipboardData.items] : [];
  const img = items.find((it) => it.kind === 'file' && (it.type || '').startsWith('image/'));
  if (img) {
    const f = img.getAsFile();
    if (f) {
      e.preventDefault();
      if (busy) { toast('Hang on — still working on the previous image.'); return; }
      processFile(f);
    }
  }
});

els.btnCancel.addEventListener('click', () => {
  if (!busy) return;
  const msg = els.procThumb.getAttribute('src');
  abortCtl?.abort?.();
  engineLoadPromise = null;
  resetToIdle(); // bumps runId so the in-flight run's result is ignored
  if (msg) URL.revokeObjectURL(msg);
  setEngineLine(engine ? `AI engine ready — ${describeEngine(engine)}` : 'AI engine idle — loads on your first image (88 MB, cached after)', engine ? 'ready' : '');
  toast('Cancelled.');
});

els.btnNew.addEventListener('click', resetToIdle);
els.btnErrorNew.addEventListener('click', () => { resetToIdle(); });

document.querySelectorAll('[data-bg]').forEach((b) => b.addEventListener('click', () => setBg(b.dataset.bg)));
document.querySelectorAll('[data-view]').forEach((b) => b.addEventListener('click', () => setView(b.dataset.view)));

if (els.navToggle) {
  els.navToggle.addEventListener('click', () => {
    const open = els.siteNav.classList.toggle('open');
    els.navToggle.setAttribute('aria-expanded', String(open));
  });
  els.siteNav.querySelectorAll('a').forEach((a) => a.addEventListener('click', () => {
    els.siteNav.classList.remove('open');
    els.navToggle.setAttribute('aria-expanded', 'false');
  }));
}

// expose a tiny hook for automated tests / curious users
window.SnipBG = {
  get state() {
    return {
      panel: document.querySelector('.panel.active')?.id || null,
      engine: engine ? { backend: engine.backend, dtype: engine.dtype } : null,
      current: current ? { outW: current.outW, outH: current.outH, srcW: current.srcW, srcH: current.srcH, seconds: current.seconds, backend: current.backend, bytes: current.resultBlob?.size } : null,
      model: MODEL,
    };
  },
  get resultBlob() { return current?.resultBlob || null; },
};

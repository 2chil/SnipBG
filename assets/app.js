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

/* ---------- SnipBG Pro (Gumroad lifetime license) ---------- */
const GUMROAD_PRODUCT_ID = 'm3ZDNpkjfKKnuYFsqM86hQ==';
const GUMROAD_PRODUCT_URL = 'https://2chil.gumroad.com/l/snipbg-pro';
const GUMROAD_VERIFY_URL = 'https://api.gumroad.com/v2/licenses/verify';
const PRO_STORAGE_KEY = 'snipbg_pro_license';
const PRO_RECHECK_MS = 7 * 24 * 3600 * 1000;
const MAX_BATCH_FILES = 30;

/* E-commerce product-photo presets: square (or 4:3) canvas, pure #FFFFFF, subject auto-trimmed and centered. */
const PRO_PRESETS = {
  amazon:  { key: 'amazon',  label: 'Amazon',  name: 'Amazon main image', w: 2000, h: 2000, fill: 0.85, bg: '#ffffff' },
  shopify: { key: 'shopify', label: 'Shopify', name: 'Shopify product',    w: 2048, h: 2048, fill: 0.85, bg: '#ffffff' },
  ebay:    { key: 'ebay',    label: 'eBay',    name: 'eBay listing',      w: 1600, h: 1600, fill: 0.90, bg: '#ffffff' },
  etsy:    { key: 'etsy',    label: 'Etsy',    name: 'Etsy listing',      w: 2700, h: 2025, fill: 0.85, bg: '#ffffff' },
};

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
  // Pro / batch / export
  tabSingle: $('tabSingle'), tabBatch: $('tabBatch'), paneSingle: $('paneSingle'), paneBatch: $('paneBatch'),
  batchLocked: $('batchLocked'), batchApp: $('batchApp'), batchProPill: $('batchProPill'),
  batchDrop: $('batchDrop'), batchInput: $('batchInput'), btnBatchChoose: $('btnBatchChoose'),
  batchPreset: $('batchPreset'), batchCustom: $('batchCustom'),
  batchW: $('batchW'), batchH: $('batchH'), batchFill: $('batchFill'),
  batchColor: $('batchColor'), batchColorHex: $('batchColorHex'), batchTransparent: $('batchTransparent'),
  btnBatchClear: $('btnBatchClear'), btnBatchZip: $('btnBatchZip'),
  batchProgress: $('batchProgress'), batchFillBar: $('batchFillBar'), batchProgressText: $('batchProgressText'), btnBatchCancel: $('btnBatchCancel'),
  batchList: $('batchList'),
  proExport: $('proExport'), proExportSub: $('proExportSub'),
  exportBg: $('exportBg'), exportColorField: $('exportColorField'), exportColor: $('exportColor'), exportColorHex: $('exportColorHex'),
  exportPreset: $('exportPreset'), exportCustomFields: $('exportCustomFields'), exportW: $('exportW'), exportH: $('exportH'), exportFill: $('exportFill'),
  btnExportPro: $('btnExportPro'), btnExportProLabel: $('btnExportProLabel'),
  proModal: $('proModal'), btnProClose: $('btnProClose'), licenseKeyInput: $('licenseKeyInput'), btnActivate: $('btnActivate'),
  licenseStatus: $('licenseStatus'), modalActivate: $('modalActivate'), modalActive: $('modalActive'), modalActiveKey: $('modalActiveKey'),
  btnDeactivate: $('btnDeactivate'), proActivateBtn: $('proActivateBtn'), proState: $('proState'), proStateText: $('proStateText'),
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

/* ---------- Pro state, batch state ---------- */
let pro = { active: false, key: '', email: '', activatedAt: 0, checkedAt: 0 };
let currentStageColor = '#4f46e5';
const batch = {
  running: false, finished: false, runId: 0, items: [],
  spec: null, presetKey: 'amazon', done: 0, failed: 0, cancelledCount: 0, startedAt: 0, seconds: 0,
};
let revalidatedThisLoad = false;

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
  if (batch.running) { toast('Hang on — a batch is still running.'); return; }
  const invalid = validateFile(file);
  if (invalid) { showError(invalid); return; }

  busy = true;
  track('bg_remove_start', { mode: 'single' });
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
      originalUrl, resultUrl, resultBlob: blob, seconds, backend: e.backend, resultCanvas,
    };
    busy = false;
    track('bg_remove_complete', { seconds: Number(seconds.toFixed(1)), backend: e.backend, width: outW, height: outH, mode: 'single' });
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
    track('download_png', { kind: 'transparent', preset: 'original', background: 'transparent', width: c.outW, height: c.outH, pro: false });
  };

  resetExportControls();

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

function setBg(bg, customColor) {
  els.stage.classList.remove('bg-checker', 'bg-white', 'bg-black', 'bg-custom');
  if (bg === 'custom') {
    if (customColor) currentStageColor = customColor;
    els.stage.style.setProperty('--stage-bg', currentStageColor);
    els.stage.classList.add('bg-custom');
  } else {
    els.stage.classList.add('bg-' + bg);
  }
  document.querySelectorAll('[data-bg]').forEach((b) => {
    b.setAttribute('aria-pressed', String(b.dataset.bg === bg));
  });
  updateStageTag();
}

const BG_LABEL = { checker: 'Transparent', white: 'White', black: 'Black', custom: 'Custom' };
let currentBg = 'checker';
let currentView = 'cutout';

function updateStageTag() {
  let bg = 'checker';
  for (const k of ['checker', 'white', 'black', 'custom']) if (els.stage.classList.contains('bg-' + k)) bg = k;
  currentBg = bg;
  const label = bg === 'custom' ? `Custom ${(currentStageColor || '').toUpperCase()}` : BG_LABEL[bg];
  els.stageTag.textContent = currentView === 'original' ? 'Original image' : `Cutout · ${label}`;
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

/* ==========================================================
   Pro features: license, custom background / presets, batch + ZIP, analytics events
   ========================================================== */

function track(name, params) {
  try {
    if (typeof window.gtag === 'function') window.gtag('event', name, params || {});
  } catch { /* analytics must never break the tool */ }
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function normalizeHex(value) {
  let s = String(value || '').trim();
  if (!s) return null;
  if (!s.startsWith('#')) s = '#' + s;
  if (/^#[0-9a-fA-F]{3}$/.test(s)) s = '#' + s[1] + s[1] + s[2] + s[2] + s[3] + s[3];
  return /^#[0-9a-fA-F]{6}$/.test(s) ? s.toLowerCase() : null;
}

function hexUpper(hex) { return (hex || '').toUpperCase(); }

function syncColorPair(colorEl, textEl, hex) {
  const c = normalizeHex(hex);
  if (!c) return null;
  if (colorEl) colorEl.value = c;
  if (textEl) textEl.value = hexUpper(c);
  return c;
}

function triggerDownload(url, filename) {
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
}

/* ---------- local ZIP writer (Store/Deflate, no dependencies) ---------- */
let CRC_TABLE = null;
function crcTable() {
  if (CRC_TABLE) return CRC_TABLE;
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1);
    table[n] = c >>> 0;
  }
  CRC_TABLE = table;
  return table;
}
function crc32(bytes) {
  const table = crcTable();
  let crc = 0xFFFFFFFF;
  for (let i = 0; i < bytes.length; i++) crc = (crc >>> 8) ^ table[(crc ^ bytes[i]) & 0xFF];
  return (crc ^ 0xFFFFFFFF) >>> 0;
}
function dosDateTime(d) {
  const time = ((d.getHours() & 31) << 11) | ((d.getMinutes() & 63) << 5) | ((Math.floor(d.getSeconds() / 2)) & 31);
  const date = (((d.getFullYear() - 1980) & 127) << 9) | (((d.getMonth() + 1) & 15) << 5) | (d.getDate() & 31);
  return { time, date };
}
async function deflateRaw(bytes) {
  if (typeof CompressionStream === 'undefined' || typeof Response === 'undefined') return null;
  try {
    const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream('deflate-raw'));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  } catch { return null; }
}
async function buildZip(entries, onProgress) {
  const encoder = new TextEncoder();
  const stamp = dosDateTime(new Date());
  const parts = [];
  const central = [];
  let offset = 0;
  for (let i = 0; i < entries.length; i++) {
    const nameBytes = encoder.encode(entries[i].name);
    const raw = entries[i].data;
    const crc = crc32(raw);
    let method = 0;
    let payload = raw;
    if (raw.length > 512) {
      const deflated = await deflateRaw(raw);
      if (deflated && deflated.length < raw.length) { method = 8; payload = deflated; }
    }
    const local = new Uint8Array(30 + nameBytes.length);
    const lv = new DataView(local.buffer);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(4, 20, true);
    lv.setUint16(6, 0x0800, true);
    lv.setUint16(8, method, true);
    lv.setUint16(10, stamp.time, true);
    lv.setUint16(12, stamp.date, true);
    lv.setUint32(14, crc, true);
    lv.setUint32(18, payload.length, true);
    lv.setUint32(22, raw.length, true);
    lv.setUint16(26, nameBytes.length, true);
    lv.setUint16(28, 0, true);
    local.set(nameBytes, 30);
    parts.push(local, payload);

    const cd = new Uint8Array(46 + nameBytes.length);
    const cv = new DataView(cd.buffer);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(8, 0x0800, true);
    cv.setUint16(10, method, true);
    cv.setUint16(12, stamp.time, true);
    cv.setUint16(14, stamp.date, true);
    cv.setUint32(16, crc, true);
    cv.setUint32(20, payload.length, true);
    cv.setUint32(24, raw.length, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint16(30, 0, true);
    cv.setUint16(32, 0, true);
    cv.setUint16(34, 0, true);
    cv.setUint16(36, 0, true);
    cv.setUint32(38, 0, true);
    cv.setUint32(42, offset, true);
    cd.set(nameBytes, 46);
    central.push(cd);
    offset += local.length + payload.length;
    if (typeof onProgress === 'function') onProgress(i + 1, entries.length);
  }
  let centralSize = 0;
  for (let j = 0; j < central.length; j++) centralSize += central[j].length;
  const eocd = new Uint8Array(22);
  const ev = new DataView(eocd.buffer);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(4, 0, true);
  ev.setUint16(6, 0, true);
  ev.setUint16(8, entries.length, true);
  ev.setUint16(10, entries.length, true);
  ev.setUint32(12, centralSize, true);
  ev.setUint32(16, offset, true);
  ev.setUint16(20, 0, true);
  const total = offset + centralSize + eocd.length;
  const out = new Uint8Array(total);
  let pos = 0;
  for (let p = 0; p < parts.length; p++) { out.set(parts[p], pos); pos += parts[p].length; }
  for (let q = 0; q < central.length; q++) { out.set(central[q], pos); pos += central[q].length; }
  out.set(eocd, pos);
  return out;
}

/* ---------- compositing ---------- */
function alphaBounds(canvas) {
  const w = canvas.width, h = canvas.height;
  const d = canvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, w, h).data;
  let minX = w, minY = h, maxX = -1, maxY = -1;
  for (let y = 0; y < h; y++) {
    const row = y * w * 4;
    for (let x = 0; x < w; x++) {
      if (d[row + x * 4 + 3] > 8) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < minX) return { x0: 0, y0: 0, x1: w, y1: h, w, h, empty: true };
  return { x0: minX, y0: minY, x1: maxX + 1, y1: maxY + 1, w: maxX - minX + 1, h: maxY - minY + 1, empty: false };
}

function composeOnColor(cutoutCanvas, color) {
  const w = cutoutCanvas.width, h = cutoutCanvas.height;
  const out = document.createElement('canvas');
  out.width = w; out.height = h;
  const ctx = out.getContext('2d');
  ctx.fillStyle = color;
  ctx.fillRect(0, 0, w, h);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(cutoutCanvas, 0, 0);
  return out;
}

/* Frame a cutout on a w×h canvas: trim to the subject's alpha bbox, scale it to
   `fill` of the shorter canvas side and center it. `bg` null → transparent. */
function composeFramed(cutoutCanvas, { w, h, fill, bg }) {
  const out = document.createElement('canvas');
  out.width = w; out.height = h;
  const ctx = out.getContext('2d');
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  if (bg) { ctx.fillStyle = bg; ctx.fillRect(0, 0, w, h); }
  const b = alphaBounds(cutoutCanvas);
  const base = Math.min(w, h) * Math.max(0.1, Math.min(1, fill));
  const scale = Math.min(base / b.w, base / b.h);
  const dw = Math.max(1, Math.round(b.w * scale));
  const dh = Math.max(1, Math.round(b.h * scale));
  const dx = Math.round((w - dw) / 2);
  const dy = Math.round((h - dh) / 2);
  ctx.drawImage(cutoutCanvas, b.x0, b.y0, b.w, b.h, dx, dy, dw, dh);
  return { canvas: out, bbox: { dx, dy, dw, dh } };
}

/* ---------- Pro license (Gumroad) ---------- */
function maskKey(key) {
  const k = String(key || '');
  if (k.length <= 8) return '••••';
  return `${k.slice(0, 4)}…${k.slice(-4)}`;
}

function readStoredLicense() {
  try {
    const raw = localStorage.getItem(PRO_STORAGE_KEY);
    if (!raw) return null;
    const d = JSON.parse(raw);
    if (d && typeof d.key === 'string' && d.key && d.productId === GUMROAD_PRODUCT_ID) return d;
  } catch { /* corrupt or blocked storage */ }
  return null;
}

function persistLicense() {
  try {
    localStorage.setItem(PRO_STORAGE_KEY, JSON.stringify({
      key: pro.key, productId: GUMROAD_PRODUCT_ID, email: pro.email || '',
      activatedAt: pro.activatedAt, checkedAt: pro.checkedAt,
    }));
  } catch { /* private mode — Pro stays active for this tab only */ }
}

async function verifyLicenseWithGumroad(key) {
  const body = new URLSearchParams();
  body.set('product_id', GUMROAD_PRODUCT_ID);
  body.set('license_key', key);
  body.set('increment_uses_count', 'false');
  const res = await fetch(GUMROAD_VERIFY_URL, {
    method: 'POST',
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
    body: body.toString(),
  });
  let data = null;
  try { data = await res.json(); } catch { data = null; }
  return { status: res.status, data };
}

function licensePurchaseProblem(p) {
  if (!p) return null;
  if (p.refunded) return 'This license was refunded and is no longer active.';
  if (p.chargebacked) return 'This license was charged back and is no longer active.';
  if (p.disputed) return 'This license is under a payment dispute and is not active.';
  if (p.product_id && p.product_id !== GUMROAD_PRODUCT_ID) return 'This key belongs to a different product.';
  return null;
}

function setLicenseStatus(message, kind) {
  els.licenseStatus.textContent = message || '';
  els.licenseStatus.className = 'license-status' + (kind ? ' is-' + kind : '');
}

function applyProState() {
  const on = !!pro.active;
  document.body.classList.toggle('pro-active', on);
  if (els.batchLocked) els.batchLocked.hidden = on;
  if (els.batchApp) els.batchApp.hidden = !on;
  if (els.batchProPill) {
    els.batchProPill.textContent = on ? 'Unlocked' : 'Pro';
    els.batchProPill.classList.toggle('is-unlocked', on);
  }
  if (els.proExport) {
    els.proExport.classList.toggle('locked', !on);
    els.proExport.dataset.proLocked = String(!on);
  }
  if (els.proExportSub) {
    els.proExportSub.textContent = on
      ? 'Export this cutout on white, black or any custom color, or in an Amazon / Shopify / eBay / Etsy frame.'
      : 'Unlock Pro to export this cutout on a color, or in an Amazon / Shopify / eBay / Etsy frame.';
  }
  if (els.btnExportProLabel) els.btnExportProLabel.textContent = on ? 'Download export PNG' : 'Unlock Pro to export';
  if (els.btnExportPro) els.btnExportPro.classList.toggle('is-locked', !on);
  if (els.proState) els.proState.classList.toggle('is-active', on);
  if (els.proStateText) {
    els.proStateText.textContent = on
      ? `Pro is active on this browser (license ${maskKey(pro.key)}).`
      : 'Pro is not active on this browser yet.';
  }
  if (els.proActivateBtn) els.proActivateBtn.textContent = on ? 'Manage license' : 'Already bought? Activate license';
  if (els.modalActivate) els.modalActivate.hidden = on;
  if (els.modalActive) els.modalActive.hidden = !on;
  if (els.modalActiveKey) {
    els.modalActiveKey.textContent = on
      ? `License: ${maskKey(pro.key)}${pro.email ? ' · ' + pro.email : ''}${pro.activatedAt ? ' · activated ' + new Date(pro.activatedAt).toLocaleDateString() : ''}`
      : '';
  }
  syncExportControls();
  syncBatchCustomVisibility();
  renderBatchList();
  updateBatchUI();
}

async function activateLicense(rawKey) {
  const key = String(rawKey || '').trim();
  if (!key) { setLicenseStatus('Paste your Gumroad license key first.', 'error'); return; }
  if (key.length < 8) { setLicenseStatus('That doesn’t look like a Gumroad license key. Paste the full key from your receipt.', 'error'); return; }
  setLicenseStatus('Verifying your license with Gumroad…', 'pending');
  els.btnActivate.disabled = true;
  try {
    const { data } = await verifyLicenseWithGumroad(key);
    if (data && data.success === true) {
      const p = data.purchase || {};
      const problem = licensePurchaseProblem(p);
      if (problem) {
        setLicenseStatus(problem, 'error');
        track('pro_activate', { result: 'inactive' });
        return;
      }
      const now = Date.now();
      pro = { active: true, key, email: p.email || '', activatedAt: now, checkedAt: now };
      persistLicense();
      applyProState();
      setLicenseStatus('Pro unlocked on this browser. Batch, product presets and custom colors are ready.', 'success');
      toast('Pro unlocked on this browser.');
      track('pro_activate', { result: 'success' });
      els.licenseKeyInput.value = '';
    } else {
      setLicenseStatus('That license key wasn’t recognized for SnipBG Pro. Check for typos and paste the key from your Gumroad receipt.', 'error');
      track('pro_activate', { result: 'invalid' });
    }
  } catch {
    setLicenseStatus('Couldn’t reach Gumroad to verify the key. Check your connection and try again.', 'error');
    track('pro_activate', { result: 'error' });
  } finally {
    els.btnActivate.disabled = false;
  }
}

function deactivatePro(silent) {
  pro = { active: false, key: '', email: '', activatedAt: 0, checkedAt: 0 };
  try { localStorage.removeItem(PRO_STORAGE_KEY); } catch { /* ignore */ }
  applyProState();
  setLicenseStatus('', '');
  if (!silent) {
    toast('Pro deactivated on this browser.');
    track('pro_deactivate', {});
  }
}

async function revalidateLicense() {
  if (!pro.active || revalidatedThisLoad) return;
  revalidatedThisLoad = true;
  try {
    const { data } = await verifyLicenseWithGumroad(pro.key);
    if (data && data.success === true) {
      const problem = licensePurchaseProblem(data.purchase || {});
      if (problem) { deactivatePro(true); toast(problem); return; }
      pro.checkedAt = Date.now();
      persistLicense();
    } else if (data && data.success === false) {
      deactivatePro(true);
      toast('This Pro license is no longer valid. Please check your Gumroad receipt.');
    }
  } catch { /* offline — keep the locally verified license */ }
}

function initPro() {
  const stored = readStoredLicense();
  if (stored) {
    pro = { active: true, key: stored.key, email: stored.email || '', activatedAt: stored.activatedAt || 0, checkedAt: stored.checkedAt || 0 };
  }
  applyProState();
  if (pro.active && Date.now() - (pro.checkedAt || 0) > PRO_RECHECK_MS) revalidateLicense();
}

function openProModal(source) {
  if (source) track('pro_gate_click', { location: source });
  els.proModal.hidden = false;
  requestAnimationFrame(() => els.proModal.classList.add('open'));
  document.body.classList.add('modal-open');
  setLicenseStatus('', '');
  if (!pro.active) setTimeout(() => { try { els.licenseKeyInput.focus(); } catch { /* noop */ } }, 60);
  applyProState();
}

function closeProModal() {
  els.proModal.classList.remove('open');
  els.proModal.hidden = true;
  document.body.classList.remove('modal-open');
}

/* ---------- Single-image export (Pro) ---------- */
function syncExportControls() {
  const locked = !pro.active;
  const bg = els.exportBg.value;
  const preset = els.exportPreset.value;
  const isCustomBg = bg === 'custom';
  const isCustomPreset = preset === 'custom';
  if (els.exportColorField) els.exportColorField.hidden = !isCustomBg;
  if (els.exportCustomFields) els.exportCustomFields.hidden = !isCustomPreset;
  els.exportBg.disabled = locked;
  els.exportPreset.disabled = locked;
  els.exportColor.disabled = locked || !isCustomBg;
  els.exportColorHex.disabled = locked || !isCustomBg;
  for (const el of [els.exportW, els.exportH, els.exportFill]) if (el) el.disabled = locked || !isCustomPreset;
}

function resetExportControls() {
  els.exportBg.value = 'transparent';
  els.exportPreset.value = 'original';
  if (els.exportW) els.exportW.value = '2000';
  if (els.exportH) els.exportH.value = '2000';
  if (els.exportFill) els.exportFill.value = '85';
  syncExportControls();
}

function resolveSingleExport() {
  const preset = els.exportPreset.value;
  const bg = els.exportBg.value;
  let bgColor = null;
  if (bg === 'white') bgColor = '#ffffff';
  else if (bg === 'black') bgColor = '#000000';
  else if (bg === 'custom') {
    bgColor = normalizeHex(els.exportColorHex.value) || normalizeHex(els.exportColor.value);
    if (!bgColor) return null;
  }
  if (preset === 'original') {
    return { preset: 'original', bg: bgColor, kind: bgColor ? 'background' : 'transparent' };
  }
  if (PRO_PRESETS[preset]) {
    const p = PRO_PRESETS[preset];
    return { preset, w: p.w, h: p.h, fill: p.fill, bg: bgColor || p.bg, kind: 'preset' };
  }
  // custom canvas
  const w = Math.max(64, Math.min(6000, Math.round(Number(els.exportW.value) || 2000)));
  const h = Math.max(64, Math.min(6000, Math.round(Number(els.exportH.value) || 2000)));
  const fill = Math.max(0.3, Math.min(1, (Number(els.exportFill.value) || 85) / 100));
  return { preset: 'custom', w, h, fill, bg: bgColor, kind: 'preset' };
}

function exportFileName(baseNameStr, spec, outW, outH) {
  const nm = baseName(baseNameStr, 'image');
  if (spec.preset === 'original') {
    if (!spec.bg) return `${nm}-nobg.png`;
    if (spec.bg === '#ffffff') return `${nm}-white.png`;
    if (spec.bg === '#000000') return `${nm}-black.png`;
    return `${nm}-bg-${spec.bg.slice(1)}.png`;
  }
  return `${nm}-${spec.preset}-${outW}x${outH}.png`;
}

async function exportCurrent() {
  const c = current;
  if (!c || !c.resultCanvas) return;
  const spec = resolveSingleExport();
  if (!spec) { toast('Enter a valid hex color, like #1E88E5.'); return; }
  els.btnExportPro.disabled = true;
  try {
    let outCanvas;
    if (spec.preset === 'original') {
      outCanvas = spec.bg ? composeOnColor(c.resultCanvas, spec.bg) : c.resultCanvas;
    } else {
      outCanvas = composeFramed(c.resultCanvas, spec).canvas;
    }
    const blob = await canvasToBlob(outCanvas, 'image/png');
    const url = URL.createObjectURL(blob);
    const name = exportFileName(c.name, spec, outCanvas.width, outCanvas.height);
    triggerDownload(url, name);
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    toast(`Saved ${name}`);
    track('download_png', {
      kind: spec.preset === 'original' ? (spec.bg ? 'background' : 'transparent') : 'preset',
      preset: spec.preset, background: spec.bg || 'transparent',
      width: outCanvas.width, height: outCanvas.height, pro: true,
    });
  } catch (err) {
    console.warn('[SnipBG] export failed:', err);
    toast('Couldn’t create the export. Try a smaller image.');
  } finally {
    els.btnExportPro.disabled = false;
    syncExportControls();
  }
}

/* ---------- Batch (Pro) ---------- */
function syncBatchCustomVisibility() {
  if (!els.batchCustom) return;
  els.batchCustom.hidden = els.batchPreset.value !== 'custom';
}

function resolveBatchSpec() {
  const key = els.batchPreset.value;
  if (key === 'transparent') return { key, kind: 'transparent', bg: null };
  if (PRO_PRESETS[key]) {
    const p = PRO_PRESETS[key];
    return { key, kind: 'frame', w: p.w, h: p.h, fill: p.fill, bg: p.bg };
  }
  const w = Math.max(64, Math.min(6000, Math.round(Number(els.batchW.value) || 2000)));
  const h = Math.max(64, Math.min(6000, Math.round(Number(els.batchH.value) || 2000)));
  const fill = Math.max(0.3, Math.min(1, (Number(els.batchFill.value) || 85) / 100));
  const transparent = !!els.batchTransparent.checked;
  const color = transparent ? null : (normalizeHex(els.batchColorHex.value) || normalizeHex(els.batchColor.value) || '#ffffff');
  return { key: 'custom', kind: 'frame', w, h, fill, bg: color };
}

function batchOutputName(originalName, spec) {
  const nm = baseName(originalName, 'image');
  if (spec.kind === 'transparent') return `${nm}-nobg.png`;
  return `${nm}-${spec.key}-${spec.w}x${spec.h}.png`;
}

function updateBatchUI() {
  if (!els.batchProgress) return;
  const total = batch.items.length;
  const active = batch.running;
  els.batchProgress.hidden = !active;
  if (active) {
    const finishedCount = batch.items.filter((it) => it.status === 'done' || it.status === 'error').length;
    const pct = total ? Math.round((finishedCount / total) * 100) : 0;
    els.batchFillBar.style.width = pct + '%';
    const currentItem = batch.items.find((it) => it.status === 'processing');
    const label = engine ? `Removing backgrounds on your device…` : 'Loading the AI model (88 MB, one-time, cached after)…';
    els.batchProgressText.textContent = currentItem
      ? `Processing ${finishedCount + 1} of ${total}: ${currentItem.name} · ${label}`
      : `${label}`;
  }
  els.btnBatchClear.disabled = active || !total;
  const doneCount = batch.items.filter((it) => it.status === 'done').length;
  els.btnBatchZip.disabled = active || doneCount === 0;
  els.btnBatchZip.textContent = doneCount ? `Download ZIP (${doneCount})` : 'Download ZIP';
}

function renderBatchList() {
  if (!els.batchList) return;
  const list = batch.items;
  if (!list.length) { els.batchList.innerHTML = ''; return; }
  els.batchList.innerHTML = list.map((it) => {
    let meta = '';
    let chip = 'Waiting';
    if (it.status === 'processing') { chip = 'Processing…'; meta = 'Running on your device…'; }
    else if (it.status === 'done') {
      chip = 'Done';
      meta = `${it.outW}×${it.outH} px · ${fmtBytes(it.outBlob?.size || 0)}${it.seconds ? ' · ' + it.seconds.toFixed(1) + 's' : ''}`;
    } else if (it.status === 'error') { chip = 'Failed'; meta = it.error || 'Could not process this image.'; }
    else if (it.status === 'cancelled') { chip = 'Cancelled'; meta = 'Batch was cancelled.'; }
    const btn = it.status === 'done'
      ? `<button type="button" class="btn btn-ghost btn-sm batch-download" data-batch-download="${it.id}">PNG</button>`
      : '';
    return `<li class="batch-item" data-status="${it.status}" data-id="${it.id}">` +
      `<img class="batch-thumb" src="${it.thumbUrl}" alt="" />` +
      `<div class="batch-info"><div class="batch-name">${escapeHtml(it.name)}</div><div class="batch-meta">${escapeHtml(meta || 'Waiting…')}</div></div>` +
      `<div class="batch-item-actions"><span class="batch-chip" data-chip="${it.status}">${chip}</span>${btn}</div>` +
      `</li>`;
  }).join('');
}

function resetBatch() {
  for (const it of batch.items) {
    if (it.thumbUrl) URL.revokeObjectURL(it.thumbUrl);
    if (it.outUrl) URL.revokeObjectURL(it.outUrl);
  }
  batch.items = [];
  batch.running = false;
  batch.finished = false;
  batch.runId++;
  batch.done = 0; batch.failed = 0; batch.cancelledCount = 0;
  batch.spec = null;
  renderBatchList();
  updateBatchUI();
}

async function runInferenceResilient(sourceCanvas, outW, outH, check) {
  const e = await ensureEngine();
  if (check) check();
  try {
    return { canvas: await runInference(e, sourceCanvas, outW, outH), backend: e.backend };
  } catch (err) {
    if (e.backend === 'webgpu') {
      forceWasm = true;
      try { await engine.session.release?.(); } catch {}
      engine = null;
      const e2 = await ensureEngine();
      if (check) check();
      return { canvas: await runInference(e2, sourceCanvas, outW, outH), backend: e2.backend };
    }
    throw err;
  }
}

async function runBatch(fileList) {
  if (!pro.active) { openProModal('batch'); return; }
  if (batch.running) { toast('A batch is already running.'); return; }
  if (busy) { toast('Hang on — finish the single image first.'); return; }
  const files = [...fileList];
  if (!files.length) return;
  const valid = [];
  let skipped = 0;
  for (const f of files) {
    if (validateFile(f)) skipped++;
    else if (valid.length < MAX_BATCH_FILES) valid.push(f);
    else skipped++;
  }
  if (!valid.length) { toast('Those files aren’t supported images. Choose PNG, JPG, WebP, GIF, AVIF or BMP.'); return; }
  if (skipped) toast(`${skipped} file${skipped === 1 ? '' : 's'} were skipped (not an image, too large, or over the ${MAX_BATCH_FILES}-image limit).`);
  if (batch.running) return;

  for (const it of batch.items) {
    if (it.thumbUrl) URL.revokeObjectURL(it.thumbUrl);
    if (it.outUrl) URL.revokeObjectURL(it.outUrl);
  }
  batch.items = valid.map((file, i) => ({
    id: i, file, name: file.name || `image-${i + 1}`,
    thumbUrl: URL.createObjectURL(file),
    status: 'waiting', error: null, outBlob: null, outUrl: null, outName: null, outW: 0, outH: 0, seconds: 0,
  }));
  batch.spec = resolveBatchSpec();
  batch.presetKey = batch.spec.key;
  batch.running = true;
  batch.finished = false;
  batch.cancelledCount = 0;
  batch.done = 0; batch.failed = 0;
  batch.startedAt = performance.now();
  batch.seconds = 0;
  const myRun = ++batch.runId;
  renderBatchList();
  updateBatchUI();
  track('batch_start', { file_count: batch.items.length, preset: batch.presetKey });
  setEngineLine('Removing backgrounds on your device (batch)…', 'busy');

  for (const item of batch.items) {
    if (myRun !== batch.runId) break;
    item.status = 'processing';
    renderBatchList();
    updateBatchUI();
    const t0 = performance.now();
    try {
      const bitmap = await loadBitmap(item.file);
      if (myRun !== batch.runId) throw new DOMException('Aborted', 'AbortError');
      const srcW = bitmap.width, srcH = bitmap.height;
      const longest = Math.max(srcW, srcH);
      const ratio = longest > MAX_DIM ? MAX_DIM / longest : 1;
      const outW = Math.max(1, Math.round(srcW * ratio));
      const outH = Math.max(1, Math.round(srcH * ratio));
      const originalCanvas = drawToCanvas(bitmap, outW, outH);
      try { bitmap.close && bitmap.close(); } catch {}

      const spec = batch.spec;
      const { canvas: cutout } = await runInferenceResilient(originalCanvas, outW, outH, () => {
        if (myRun !== batch.runId) throw new DOMException('Aborted', 'AbortError');
      });
      if (myRun !== batch.runId) throw new DOMException('Aborted', 'AbortError');

      let outCanvas;
      if (spec.kind === 'transparent') outCanvas = cutout;
      else outCanvas = composeFramed(cutout, spec).canvas;

      const blob = await canvasToBlob(outCanvas, 'image/png');
      if (myRun !== batch.runId) throw new DOMException('Aborted', 'AbortError');
      item.outBlob = blob;
      item.outUrl = URL.createObjectURL(blob);
      item.outW = outCanvas.width;
      item.outH = outCanvas.height;
      item.outName = batchOutputName(item.name, spec);
      item.seconds = (performance.now() - t0) / 1000;
      item.status = 'done';
      batch.done++;
    } catch (err) {
      const aborted = err && (err.name === 'AbortError' || err.message === 'AbortError');
      if (aborted || myRun !== batch.runId) {
        item.status = 'cancelled';
        batch.cancelledCount++;
      } else {
        console.warn('[SnipBG] batch item failed:', err);
        item.status = 'error';
        item.error = errorMessage(err);
        batch.failed++;
      }
    }
    renderBatchList();
    updateBatchUI();
  }

  if (myRun === batch.runId) {
    for (const it of batch.items) {
      if (it.status === 'waiting' || it.status === 'processing') { it.status = 'cancelled'; batch.cancelledCount++; }
    }
    batch.seconds = (performance.now() - batch.startedAt) / 1000;
    batch.running = false;
    batch.finished = true;
    setEngineLine(engine ? `AI engine ready — ${describeEngine(engine)}` : 'AI engine idle — loads on your first image (88 MB, cached after)', engine ? 'ready' : '');
    renderBatchList();
    updateBatchUI();
    track('batch_complete', {
      file_count: batch.items.length, done: batch.done, failed_count: batch.failed,
      cancelled_count: batch.cancelledCount, preset: batch.presetKey, seconds: Math.round(batch.seconds),
    });
    if (batch.cancelledCount) toast(`Batch cancelled — ${batch.done} image${batch.done === 1 ? '' : 's'} kept.`);
    else if (batch.failed === 0) toast(`Batch complete — ${batch.done} image${batch.done === 1 ? '' : 's'} ready. Download the ZIP.`);
    else toast(`Batch finished — ${batch.done} done, ${batch.failed} failed.`);
  }
}

async function downloadBatchZip() {
  if (!pro.active) { openProModal('batch'); return; }
  if (batch.running) return;
  const done = batch.items.filter((it) => it.status === 'done' && it.outBlob);
  if (!done.length) { toast('Process at least one image first.'); return; }
  const presetKey = batch.presetKey || 'batch';
  els.btnBatchZip.disabled = true;
  const prevLabel = els.btnBatchZip.textContent;
  els.btnBatchZip.textContent = 'Building ZIP…';
  try {
    const entries = [];
    const used = new Set();
    for (const it of done) {
      const raw = new Uint8Array(await it.outBlob.arrayBuffer());
      let name = it.outName || `${baseName(it.name)}-nobg.png`;
      let n = 1;
      while (used.has(name)) { name = String(it.outName || name).replace(/\.png$/i, `-${++n}.png`); }
      used.add(name);
      entries.push({ name, data: raw });
    }
    const zipBytes = await buildZip(entries);
    const zipBlob = new Blob([zipBytes], { type: 'application/zip' });
    const url = URL.createObjectURL(zipBlob);
    const zipName = `snipbg-batch-${presetKey}.zip`;
    triggerDownload(url, zipName);
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    track('zip_download', { file_count: entries.length, bytes: zipBytes.length, preset: presetKey, pro: true });
    toast(`Saved ${zipName} — ${entries.length} PNG${entries.length === 1 ? '' : 's'}`);
  } catch (err) {
    console.warn('[SnipBG] zip failed:', err);
    toast('Couldn’t build the ZIP. Try again with fewer images.');
  } finally {
    els.btnBatchZip.textContent = prevLabel;
    updateBatchUI();
  }
}

function setMode(mode) {
  const single = mode !== 'batch';
  els.paneSingle.classList.toggle('active', single);
  els.paneBatch.classList.toggle('active', !single);
  els.tabSingle.setAttribute('aria-selected', String(single));
  els.tabBatch.setAttribute('aria-selected', String(!single));
  els.tabSingle.classList.toggle('active', single);
  els.tabBatch.classList.toggle('active', !single);
  if (!single && !pro.active) track('pro_gate_click', { location: 'batch_tab' });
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
      if (els.paneBatch.classList.contains('active') && pro.active) { runBatch([f]); return; }
      setMode('single');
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

document.querySelectorAll('[data-bg]').forEach((b) => b.addEventListener('click', () => {
  setBg(b.dataset.bg);
  els.exportBg.value = b.dataset.bg === 'checker' ? 'transparent' : b.dataset.bg;
  syncExportControls();
}));
document.querySelectorAll('[data-view]').forEach((b) => b.addEventListener('click', () => setView(b.dataset.view)));

/* ---------- Pro / batch / export wiring ---------- */
els.tabSingle.addEventListener('click', () => setMode('single'));
els.tabBatch.addEventListener('click', () => setMode('batch'));
document.querySelectorAll('[data-switch-single]').forEach((a) => a.addEventListener('click', (e) => { e.preventDefault(); setMode('single'); }));

document.querySelectorAll('[data-open-pro]').forEach((btn) => btn.addEventListener('click', () => openProModal('modal')));
document.querySelectorAll('[data-pro-buy]').forEach((a) => a.addEventListener('click', () => {
  track('pro_upgrade_click', { location: a.dataset.proBuy || 'unknown' });
}));
els.btnProClose.addEventListener('click', closeProModal);
els.proModal.addEventListener('click', (e) => { if (e.target === els.proModal) closeProModal(); });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !els.proModal.hidden) closeProModal(); });
els.btnActivate.addEventListener('click', () => activateLicense(els.licenseKeyInput.value));
els.licenseKeyInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); activateLicense(els.licenseKeyInput.value); } });
els.btnDeactivate.addEventListener('click', () => deactivatePro(false));

els.exportBg.addEventListener('change', () => {
  const v = els.exportBg.value;
  if (v === 'custom') {
    const c = syncColorPair(els.exportColor, els.exportColorHex, els.exportColorHex.value) || '#4f46e5';
    syncColorPair(els.exportColor, els.exportColorHex, c);
    currentStageColor = c;
    setBg('custom', c);
  } else {
    setBg(v === 'transparent' ? 'checker' : v);
  }
  syncExportControls();
});
els.exportPreset.addEventListener('change', () => {
  const v = els.exportPreset.value;
  if (PRO_PRESETS[v]) {
    els.exportBg.value = 'white';
    setBg('white');
  }
  syncExportControls();
});
els.exportColorHex.addEventListener('input', () => {
  const c = normalizeHex(els.exportColorHex.value);
  if (c) {
    els.exportColor.value = c;
    currentStageColor = c;
    if (els.exportBg.value === 'custom') setBg('custom', c);
  }
});
els.exportColorHex.addEventListener('change', () => {
  const c = normalizeHex(els.exportColorHex.value) || normalizeHex(els.exportColor.value) || '#4f46e5';
  syncColorPair(els.exportColor, els.exportColorHex, c);
  currentStageColor = c;
  if (els.exportBg.value === 'custom') setBg('custom', c);
});
els.exportColor.addEventListener('input', () => {
  const c = els.exportColor.value;
  syncColorPair(els.exportColor, els.exportColorHex, c);
  currentStageColor = c;
  if (els.exportBg.value === 'custom') setBg('custom', c);
});
els.btnExportPro.addEventListener('click', () => {
  if (!pro.active) { openProModal('export'); return; }
  exportCurrent();
});

/* batch controls */
els.batchPreset.addEventListener('change', () => { syncBatchCustomVisibility(); });
els.batchColor.addEventListener('input', () => { syncColorPair(els.batchColor, els.batchColorHex, els.batchColor.value); });
els.batchColorHex.addEventListener('input', () => {
  const c = normalizeHex(els.batchColorHex.value);
  if (c) els.batchColor.value = c;
});
els.batchColorHex.addEventListener('change', () => {
  const c = normalizeHex(els.batchColorHex.value) || normalizeHex(els.batchColor.value) || '#ffffff';
  syncColorPair(els.batchColor, els.batchColorHex, c);
});

const openBatchPicker = () => { els.batchInput.value = ''; els.batchInput.click(); };
els.btnBatchChoose.addEventListener('click', (e) => { e.stopPropagation(); openBatchPicker(); });
els.batchDrop.addEventListener('click', (e) => { if (!e.target.closest('button')) openBatchPicker(); });
els.batchDrop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openBatchPicker(); } });
els.batchInput.addEventListener('change', () => {
  const files = els.batchInput.files ? [...els.batchInput.files] : [];
  if (files.length) runBatch(files);
});
let batchDragDepth = 0;
els.batchDrop.addEventListener('dragenter', (e) => { if (hasFiles(e)) { e.preventDefault(); batchDragDepth++; els.batchDrop.classList.add('dragover'); } });
els.batchDrop.addEventListener('dragover', (e) => { if (hasFiles(e)) { e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; } });
els.batchDrop.addEventListener('dragleave', () => { batchDragDepth = Math.max(0, batchDragDepth - 1); if (!batchDragDepth) els.batchDrop.classList.remove('dragover'); });
els.batchDrop.addEventListener('drop', (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  batchDragDepth = 0;
  els.batchDrop.classList.remove('dragover');
  const files = e.dataTransfer.files ? [...e.dataTransfer.files] : [];
  if (files.length) runBatch(files);
});
els.btnBatchCancel.addEventListener('click', () => {
  if (!batch.running) return;
  batch.runId++;
  batch.running = false;
  batch.finished = true;
  for (const it of batch.items) {
    if (it.status === 'waiting' || it.status === 'processing') { it.status = 'cancelled'; batch.cancelledCount++; }
  }
  renderBatchList();
  updateBatchUI();
  setEngineLine(engine ? `AI engine ready — ${describeEngine(engine)}` : 'AI engine idle — loads on your first image (88 MB, cached after)', engine ? 'ready' : '');
  toast('Batch cancelled.');
});
els.btnBatchClear.addEventListener('click', () => { if (!batch.running) resetBatch(); });
els.btnBatchZip.addEventListener('click', () => { downloadBatchZip(); });
els.batchList.addEventListener('click', (e) => {
  const btn = e.target.closest('[data-batch-download]');
  if (!btn) return;
  const it = batch.items.find((x) => String(x.id) === btn.getAttribute('data-batch-download'));
  if (!it || !it.outUrl) return;
  triggerDownload(it.outUrl, it.outName || `${baseName(it.name)}-nobg.png`);
  toast(`Saved ${it.outName || 'PNG'}`);
  track('batch_item_download', { preset: batch.presetKey, width: it.outW, height: it.outH });
});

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
      mode: els.paneBatch.classList.contains('active') ? 'batch' : 'single',
      engine: engine ? { backend: engine.backend, dtype: engine.dtype } : null,
      current: current ? { outW: current.outW, outH: current.outH, srcW: current.srcW, srcH: current.srcH, seconds: current.seconds, backend: current.backend, bytes: current.resultBlob?.size } : null,
      pro: {
        active: !!pro.active,
        keyMasked: pro.active ? maskKey(pro.key) : '',
        hasKey: !!pro.key,
        email: pro.email || '',
        activatedAt: pro.activatedAt || null,
      },
      batch: {
        running: batch.running,
        status: batch.running ? 'running' : (batch.finished ? 'done' : 'idle'),
        total: batch.items.length,
        done: batch.done,
        failed: batch.failed,
        cancelled: batch.cancelledCount,
        preset: batch.presetKey || null,
        seconds: batch.seconds,
        items: batch.items.map((it) => ({
          id: it.id, name: it.name, status: it.status, outW: it.outW, outH: it.outH,
          outName: it.outName, bytes: it.outBlob?.size || 0, error: it.error || null,
        })),
      },
      exportState: { bg: els.exportBg.value, preset: els.exportPreset.value, locked: !pro.active },
      model: MODEL,
    };
  },
  get resultBlob() { return current?.resultBlob || null; },
};

initPro();
setMode('single');

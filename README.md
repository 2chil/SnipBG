# SnipBG — Free On-Device AI Background Remover

**Live site:** https://2chil.github.io/SnipBG/

SnipBG removes image backgrounds entirely inside the browser. No uploads, no sign-up, no watermark, no daily limit — just a full-resolution transparent PNG.

![SnipBG social preview](assets/og-image.png)

## What it does

- **Input:** drag & drop, file picker, or clipboard paste (`Ctrl/⌘ + V`). PNG, JPG, WebP, GIF, AVIF, BMP; up to 50 MB; up to 8192 px on the longest side.
- **Processing:** an ISNet salient-object segmentation model runs locally via ONNX Runtime Web (WebAssembly on the CPU, or WebGPU on supported desktop GPUs when available, with automatic fallback).
- **Output:** transparent RGBA PNG at the original resolution (no downscaling, no watermark), with a preview on checkerboard / white / black and an Original ↔ Cutout toggle.
- **First run:** downloads the model once (about 88 MB) with a visible progress bar, verifies its SHA-256, and stores it in the browser's Cache Storage. Later visits (and offline use) skip the download.

## Model & license (commercial use OK)

| Component | License | Notes |
|---|---|---|
| [ISNet (DIS) general-use](https://github.com/xuebinqin/DIS) | Apache-2.0 | Salient object segmentation by Xuebin Qin et al. |
| [Ko033/isnet-general-use-onnx](https://huggingface.co/Ko033/isnet-general-use-onnx) | Apache-2.0 | fp16 ONNX conversion (pinned rev `5349b617911fd60c619b52f32e2b593517b78df3`) derived from the [rembg](https://github.com/danielgatis/rembg) ONNX export (MIT) |
| [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) `1.31.1` | MIT | Loaded from jsDelivr |

SnipBG does **not** use RMBG-1.4 / RMBG-2.0 or any other non-commercial model. See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

> Why fp16 instead of the smaller q8 file? The int8-quantized build (≈44 MB) left a visible haze of residual alpha around product photos. The fp16 weights (≈88 MB) reproduce the fp32 mask quality exactly in our side-by-side checks.

## Privacy

Images are decoded, processed and exported in the browser tab and are never uploaded. The only network requests are the static page files (GitHub Pages), the ONNX Runtime Web script (jsDelivr) and the one-time model download (Hugging Face). No cookies, no analytics, no ad scripts at launch. Details: [privacy.html](privacy.html).

## Repository layout

```
index.html          Tool + landing page (hero, how it works, why, FAQ, Pro preview)
faq.html            Full FAQ (with FAQPage JSON-LD)
about.html          Story, technology, limits, roadmap
privacy.html        Privacy policy
404.html            Not-found page
assets/app.js       On-device pipeline (ORT loading, cache, inference, alpha compositing, UI)
assets/style.css    Dark modern theme (no external fonts or libraries)
assets/favicon.svg  Logo
assets/og-image.png 1200×630 social preview
robots.txt, sitemap.xml, .nojekyll
tests/e2e.py        Headless Chromium end-to-end test (Playwright + Pillow)
tests/fixtures/     Real sample photos used by the E2E test
```

## Run locally

The site is fully static. Serve the folder and open it:

```bash
cd site   # this directory
python3 -m http.server 8080
# http://127.0.0.1:8080/
```

An internet connection is needed on the first run (model + ONNX Runtime CDN); after that the model is cached.

## End-to-end test

`tests/e2e.py` starts a local server, launches headless Chromium (Playwright), uploads real photos, runs the real model and checks the downloaded PNG pixel data with Pillow.

```bash
# from this directory (repo root)
LD_LIBRARY_PATH=/workspace/.tmp/sysroot/usr/lib/x86_64-linux-gnu python3 tests/e2e.py
```

It verifies 59 checks, including:

- the page loads with HTTP 200 and shows the trust messages (`No Uploads`, `100% On-Device`, `Commercial Use OK`, …);
- the processing panel and model progress bar advance (0% → 100%) and the step narration appears;
- a 1024×683 portrait and a 1024×683 product photo are both cut out at original resolution in WASM, ~8–9 s each on the test machine;
- the downloaded file is an RGBA PNG with transparent background, opaque subject and soft partially-transparent edges (≈74% transparent / 25% opaque for the portrait; ≈57% / 41% for the bag);
- checkerboard / white / black previews and Original ↔ Cutout toggling work;
- the model is downloaded exactly once, a new page load in the same profile is served from Cache Storage (0 model requests), and an in-session second image reuses the loaded engine;
- clipboard paste works and non-image files show a friendly error;
- no POST/PUT requests are made, no sample image is sent to a remote host, all network hosts are expected (`127.0.0.1`, `cdn.jsdelivr.net`, `huggingface.co` / `*.hf.co`), and there are zero console errors, page errors or failed requests.

Screenshots and the downloaded PNGs are written to `../screenshots/`.

## Deploy (GitHub Pages)

This directory is the repository root of [`2chil/SnipBG`](https://github.com/2chil/SnipBG). Any push to `main` is served at https://2chil.github.io/SnipBG/ via GitHub Pages (branch `main`, folder `/`).

## Known limits & roadmap

- Desktop CPU inference takes several seconds per image; phones are slower and may run out of memory on very large photos.
- One subject per photo works best; low-contrast or cluttered scenes can come out imperfect.
- **Pro (coming soon):** batch removal + ZIP, e-commerce product-photo presets (pure white 2000 px), background colours/shadows.

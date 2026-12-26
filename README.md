# SnipBG — Free On-Device AI Background Remover

**Live site:** https://snipbg.runlocaltools.com/

SnipBG removes image backgrounds entirely inside the browser. No uploads, no sign-up, no watermark, no daily limit — just a full-resolution transparent PNG. An optional **SnipBG Pro** lifetime license ($9 one-time, Gumroad) adds batch removal with ZIP download, e-commerce product-photo presets and custom background colors.

![SnipBG social preview](assets/og-image.png)

## What it does

- **Input:** drag & drop, file picker, or clipboard paste (`Ctrl/⌘ + V`). PNG, JPG, WebP, GIF, AVIF, BMP; up to 50 MB; up to 8192 px on the longest side.
- **Processing:** an ISNet salient-object segmentation model runs locally via ONNX Runtime Web (WebAssembly on the CPU, or WebGPU on supported desktop GPUs when available, with automatic fallback).
- **Output:** transparent RGBA PNG at the original resolution (no downscaling, no watermark), with a preview on checkerboard / white / black and an Original ↔ Cutout toggle.
- **First run:** downloads the model once (about 88 MB) with a visible progress bar, verifies its SHA-256, and stores it in the browser's Cache Storage. Later visits (and offline use) skip the download.
- **Pro ($9 lifetime, optional):** license keys sold via [Gumroad](https://2chil.gumroad.com/l/snipbg-pro) and verified with `api.gumroad.com/v2/licenses/verify` (product ID `m3ZDNpkjfKKnuYFsqM86hQ==`).
  - **Batch removal + ZIP:** up to 30 images per run, processed sequentially on-device, packaged with a dependency-free JS ZIP writer (Store/Deflate).
  - **E-commerce presets:** Amazon 2000×2000, Shopify 2048×2048, eBay 1600×1600 (85–90% fill) and Etsy 2700×2025 on pure `#FFFFFF`; subject auto-trimmed (alpha bbox), centered and padded.
  - **Custom background colors & canvas sizes:** single-image export and batch, transparent/white/black/custom hex.
  - The single-image transparent PNG download stays free and unlimited.

## Model & license (commercial use OK)

| Component | License | Notes |
|---|---|---|
| [ISNet (DIS) general-use](https://github.com/xuebinqin/DIS) | Apache-2.0 | Salient object segmentation by Xuebin Qin et al. |
| [Ko033/isnet-general-use-onnx](https://huggingface.co/Ko033/isnet-general-use-onnx) | Apache-2.0 | fp16 ONNX conversion (pinned rev `5349b617911fd60c619b52f32e2b593517b78df3`) derived from the [rembg](https://github.com/danielgatis/rembg) ONNX export (MIT) |
| [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) `1.31.1` | MIT | Loaded from jsDelivr |

SnipBG does **not** use RMBG-1.4 / RMBG-2.0 or any other non-commercial model. See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

> Why fp16 instead of the smaller q8 file? The int8-quantized build (≈44 MB) left a visible haze of residual alpha around product photos. The fp16 weights (≈88 MB) reproduce the fp32 mask quality exactly in our side-by-side checks.

## Privacy

Images are decoded, processed and exported in the browser tab and are never uploaded. The only network requests are the static page files (GitHub Pages), the ONNX Runtime Web script (jsDelivr), the one-time model download (Hugging Face), Google Analytics 4 (`G-DS02TPSSWM`, only under Consent Mode v2 — analytics storage is denied by default, cookies only after pressing **Accept** in the banner) and Gumroad's license verification when a Pro key is activated. Details: [privacy.html](privacy.html).

Consent: `assets/consent.js` draws the bottom cookie banner (Accept / Decline, stored in `localStorage` as `snipbg_consent`) and injects a **Cookie settings** button in the footer. All pages share the same inline Consent Mode v2 snippet before the GA4 tag configures.

## Repository layout

```
index.html          Tool (Single + Pro Batch) + landing page (hero, how it works, why, FAQ, Pro, guides)
product-photo-background-remover.html     Long-tail SEO page (Amazon/Shopify white 2000×2000)
transparent-png-maker.html                Long-tail SEO page (transparent PNG)
remove-white-background.html              Long-tail SEO page (remove white background)
remove-bg-alternative.html                Long-tail SEO page (free remove.bg alternative)
photoroom-alternative.html                 Long-tail SEO page (free Photoroom alternative)
profile-picture-background-remover.html   Long-tail SEO page (profile picture/DP)
faq.html            Full FAQ (with FAQPage JSON-LD)
about.html          Story, technology, limits, what is available
privacy.html        Privacy policy (analytics, cookies, Pro license, Gumroad)
404.html            Not-found page
google3191348b2681486b.html  Google Search Console verification file
assets/app.js       On-device pipeline + Pro license, presets, batch, ZIP writer, GA4 events
assets/consent.js   Cookie consent banner + Consent Mode v2 update + footer Cookie settings
assets/style.css    Dark modern theme (no external fonts or libraries)
assets/favicon.svg  Logo
assets/og-image.png 1200×630 social preview
robots.txt, sitemap.xml, .nojekyll
tests/e2e.py        Headless Chromium end-to-end test (Playwright + Pillow)
tests/test_live.py  Live smoke test against GitHub Pages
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

It verifies 130 checks, including:

- the page loads with HTTP 200 and shows the trust messages (`No Uploads`, `100% On-Device`, `Commercial Use OK`, …);
- GA4 + Consent Mode v2: default denied before config, measurement ID `G-DS02TPSSWM`, cookie banner shown, Decline / Accept stored in `localStorage`, consent updates and reload order;
- the processing panel and model progress bar advance (0% → 100%) and the step narration appears;
- a 1024×683 portrait and a 1024×683 product photo are both cut out at original resolution in WASM;
- the downloaded file is an RGBA PNG with transparent background, opaque subject and soft partially-transparent edges (≈74% transparent / 25% opaque for the portrait; ≈57% / 41% for the bag);
- checkerboard / white / black previews and Original ↔ Cutout toggling work;
- the model is downloaded exactly once, a new page load in the same profile is served from Cache Storage (0 model requests), and an in-session second image reuses the loaded engine;
- clipboard paste works and non-image files show a friendly error;
- **Pro gate & license:** locked batch/export for free users, Gumroad link (`https://2chil.gumroad.com/l/snipbg-pro`), mocked `api.gumroad.com/v2/licenses/verify` calls (invalid key rejected, valid key unlocks Pro, persisted across a fresh page);
- **Pro exports:** custom color `#1E88E5` composite at original size; Amazon preset 2000×2000 pure `#FFFFFF`, subject centered at ~85% fill; batch of 2 photos → valid ZIP with both 2000×2000 PNGs; transparent batch preset → original-size RGBA PNG;
- **SEO & consent pages:** 5 long-tail SEO pages (title/H1/canonical/JSON-LD internal links), `sitemap.xml` (9 URLs), GSC verification file, Accept path in a fresh context;
- GA4 events pushed to `dataLayer` (`bg_remove_*`, `download_png`, `batch_*`, `zip_download`, `pro_activate`, `pro_gate_click`);
- no image upload requests (only GA collect and the mocked license verify may POST), no sample image is sent to a remote host, all network hosts are expected, and there are zero console errors, page errors or failed requests.

Screenshots and the downloaded PNGs are written to `../screenshots/`.

## Deploy (GitHub Pages)

This directory is the repository root of [`2chil/SnipBG`](https://github.com/2chil/SnipBG). Any push to `main` is served at https://snipbg.runlocaltools.com/ via GitHub Pages (branch `main`, folder `/`).

## Known limits & roadmap

- Desktop CPU inference takes several seconds per image; phones are slower and may run out of memory on very large photos.
- One subject per photo works best; low-contrast or cluttered scenes can come out imperfect.
- **Pro (available, $9 lifetime):** batch removal + ZIP (up to 30 images), e-commerce presets (Amazon 2000×2000, Shopify 2048×2048, eBay 1600×1600, Etsy 2700×2025 on pure #FFFFFF), custom background colors and canvas sizes.
- **Next:** optional soft drop shadows, PWA/offline install, more long-tail guides.

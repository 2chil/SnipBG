#!/usr/bin/env python3
"""SnipBG end-to-end test.

Serves the static site on 127.0.0.1, opens it in headless Chromium (Playwright),
removes the background from real sample photos with the real ONNX model
(downloaded from Hugging Face and cached in the browser), and verifies that a
transparent RGBA PNG at the original resolution is produced.

Run from anywhere:
    LD_LIBRARY_PATH=/workspace/.tmp/sysroot/usr/lib/x86_64-linux-gnu python3 tests/e2e.py
"""
import asyncio
import base64
import functools
import http.server
import io
import json
import os
import pathlib
import sys
import threading
import time
import urllib.parse
import zipfile
import xml.etree.ElementTree as ET

from PIL import Image, ImageChops
from playwright.async_api import async_playwright

ROOT = pathlib.Path(__file__).resolve().parent.parent          # site/ (repo root)
FIX = ROOT / "tests" / "fixtures"
SHOTS = ROOT.parent / "screenshots"
SHOTS.mkdir(parents=True, exist_ok=True)

ALLOWED_HOSTS = {
    "", "127.0.0.1", "localhost",
    "cdn.jsdelivr.net",
    "huggingface.co", "cdn-lfs.huggingface.co", "cdn-lfs.hf.co",
    "us.aws.cdn.hf.co", "cas-bridge.xethub.hf.co", "xethub.hf.co",
    "www.googletagmanager.com", "googletagmanager.com",
    "www.google-analytics.com", "google-analytics.com",
    "region1.google-analytics.com", "region1.analytics.google.com",
    "analytics.google.com",
    "api.gumroad.com",
}
GA_SUFFIXES = ("google-analytics.com", "analytics.google.com")


def is_ga_host(host):
    return any(host == s or host.endswith("." + s) or host.endswith(s) for s in GA_SUFFIXES)


def non_white_bbox(png_path, threshold=14):
    """Bounding box of pixels that differ from pure white by more than threshold."""
    im = Image.open(png_path).convert("RGB")
    diff = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).convert("L")
    mask = diff.point(lambda v: 255 if v > threshold else 0)
    return mask.getbbox()


def pixel(png_path, x, y):
    im = Image.open(png_path)
    return im.getpixel((x, y))

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""), flush=True)
    return ok


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def start_server():
    handler = functools.partial(QuietHandler, directory=str(ROOT))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, port


def alpha_stats(png_path):
    im = Image.open(png_path)
    out = {"size": im.size, "mode": im.mode}
    if im.mode != "RGBA":
        return out
    a = im.getchannel("A")
    hist = a.histogram()
    total = im.width * im.height
    out["transparent_ratio"] = sum(hist[:16]) / total
    out["opaque_ratio"] = sum(hist[240:]) / total
    out["partial_ratio"] = (total - sum(hist[:16]) - sum(hist[240:])) / total
    out["corner_alpha"] = a.getpixel((0, 0))
    out["center_alpha"] = a.getpixel((im.width // 2, im.height // 2))
    out["alpha_min"] = a.getextrema()[0]
    out["alpha_max"] = a.getextrema()[1]
    return out


async def wait_for_result(page, timeout_ms=300_000):
    await page.wait_for_function(
        "() => document.getElementById('panelResult').classList.contains('active')"
        " || document.getElementById('panelError').classList.contains('active')",
        timeout=timeout_ms,
    )
    err = await page.evaluate("document.getElementById('panelError').classList.contains('active')")
    if err:
        msg = await page.evaluate("document.getElementById('errorMsg').textContent")
        raise RuntimeError("app showed error panel: " + msg)
    await page.wait_for_function("() => window.SnipBG && window.SnipBG.state.current !== null", timeout=15_000)


async def run():
    httpd, port = start_server()
    base = f"http://127.0.0.1:{port}"
    print(f"[server] {base} -> {ROOT}")

    requests_log = []      # (method, url, resource_type)
    console_errors = []
    page_errors = []
    failed_requests = []
    downloads = []

    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chromium", headless=True, args=["--no-sandbox"])
        context = await browser.new_context(viewport={"width": 1280, "height": 1000}, accept_downloads=True)
        page = await context.new_page()

        page.on("request", lambda r: requests_log.append((r.method, r.url, r.resource_type)))
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: page_errors.append(str(e)))
        page.on("requestfailed", lambda r: failed_requests.append((r.url, r.failure)))
        page.on("download", lambda d: downloads.append(d))

        # ---------- 1. page load ----------
        t0 = time.time()
        resp = await page.goto(base + "/", wait_until="load")
        check("home page HTTP 200", resp and resp.status == 200, f"status={resp.status if resp else None}")
        check("title mentions SnipBG", "SnipBG" in (await page.title()), await page.title())
        desc = await page.get_attribute('meta[name="description"]', "content")
        check("meta description present", bool(desc and "background" in desc.lower()))
        body_text = await page.inner_text("body")
        for phrase in ["No Uploads", "100% On-Device", "Commercial Use OK", "Free & Unlimited", "Drop an image here"]:
            check(f"hero/tool contains '{phrase}'", phrase in body_text)
        check("dropzone visible", await page.is_visible("#dropzone"))
        check("file input accepts images", "image" in (await page.get_attribute("#fileInput", "accept") or ""))

        # ---------- 1b. GA4 + Consent Mode v2 + cookie banner ----------
        await page.wait_for_function("() => typeof window.gtag === 'function'", timeout=10_000)
        dl0 = await page.evaluate("window.dataLayer.map(a => Array.from(a).map(x => (x && typeof x === 'object' && !(x instanceof Date)) ? Object.assign({}, x) : (x instanceof Date ? 'DATE' : x)))")
        default_entry = next((e for e in dl0 if len(e) >= 3 and e[0] == "consent" and e[1] == "default"), None)
        check("Consent Mode v2 default is denied before any tag config",
              bool(default_entry) and default_entry[2].get("analytics_storage") == "denied" and default_entry[2].get("ad_storage") == "denied",
              json.dumps(default_entry[2] if default_entry else None))
        config_entry = next((e for e in dl0 if len(e) >= 2 and e[0] == "config"), None)
        check("GA4 tag configured with measurement ID G-DS02TPSSWM", bool(config_entry) and config_entry[1] == "G-DS02TPSSWM", str(config_entry))
        idx_default = next((i for i, e in enumerate(dl0) if len(e) >= 2 and e[0] == "consent" and e[1] == "default"), 99)
        idx_config = next((i for i, e in enumerate(dl0) if len(e) >= 1 and e[0] == "config"), 99)
        check("consent default is queued before gtag config", idx_default < idx_config, f"default@{idx_default} config@{idx_config}")
        check("cookie consent banner shown on first visit", await page.is_visible("#cookie-banner"))
        banner_text = await page.inner_text("#cookie-banner")
        check("banner explains analytics + links privacy policy", "Google Analytics" in banner_text and "images" in banner_text and await page.locator('#cookie-banner a[href="privacy.html#cookies"]').count() == 1, banner_text[:120])
        await page.click('[data-consent-choice="denied"]')
        await page.wait_for_function("() => document.getElementById('cookie-banner').hidden", timeout=5_000)
        check("Decline hides banner and stores denied choice", await page.evaluate("localStorage.getItem('snipbg_consent')") == "denied")
        dl1 = await page.evaluate("window.dataLayer.map(a => Array.from(a).map(x => (x && typeof x === 'object' && !(x instanceof Date)) ? Object.assign({}, x) : (x instanceof Date ? 'DATE' : x)))")
        upd = next((e for e in dl1 if len(e) >= 3 and e[0] == "consent" and e[1] == "update"), None)
        check("Decline sends consent update analytics_storage=denied", bool(upd) and upd[2].get("analytics_storage") == "denied", str(upd))
        check("footer Cookie settings button injected by consent.js", await page.locator(".site-footer [data-cookie-settings]").count() == 1)
        rlt_hrefs = await page.evaluate("() => [...document.querySelectorAll('.site-footer .footer-col-rlt a[href]')].map(a => a.getAttribute('href'))")
        check("footer RunLocalTools column links hub + 15 sibling tools (16-tool network)", rlt_hrefs == [
            "https://runlocaltools.com/",
            "https://textorbit.runlocaltools.com/",
            "https://signlane.runlocaltools.com/",
            "https://saveimageas.runlocaltools.com/",
            "https://gridtosheet.runlocaltools.com/",
            "https://waveorbit.runlocaltools.com/",
            "https://upscalenest.runlocaltools.com/",
            "https://invoorbit.runlocaltools.com/",
            "https://payapporbit.runlocaltools.com/",
            "https://sdsorbit.runlocaltools.com/",
            "https://superbillorbit.runlocaltools.com/",
            "https://leaseorbit.runlocaltools.com/",
            "https://nutrilabelorbit.runlocaltools.com/",
            "https://esaorbit.runlocaltools.com/",
            "https://stormorbit.runlocaltools.com/",
            "https://medchronorbit.runlocaltools.com/",
        ], str(rlt_hrefs))
        await page.screenshot(path=str(SHOTS / "e2e-initial.png"))

        # ---------- 2. upload sample photo ----------
        print("[run] uploading sample-person.jpg (1024x683) …", flush=True)
        install_progress_observer = """() => {
            window.__metaLog = []; window.__titleLog = []; window.__fillLog = [];
            const push = (arr, v) => { if (arr[arr.length - 1] !== v) arr.push(v); };
            const el = document.getElementById('stepModelMeta');
            new MutationObserver(() => push(window.__metaLog, el.textContent)).observe(el, { childList: true, characterData: true, subtree: true });
            const t = document.getElementById('procTitle');
            new MutationObserver(() => push(window.__titleLog, t.textContent)).observe(t, { childList: true, characterData: true, subtree: true });
            const f = document.getElementById('modelFill');
            new MutationObserver(() => push(window.__fillLog, f.style.width)).observe(f, { attributes: true, attributeFilter: ['style'] });
            window.__panelLog = [];
            const panels = ['panelIdle', 'panelProcessing', 'panelResult', 'panelError'];
            new MutationObserver(() => push(window.__panelLog, panels.find(id => document.getElementById(id).classList.contains('active')))).observe(document.querySelector('.tool-body'), { attributes: true, attributeFilter: ['class'], subtree: true });
        }"""
        await page.evaluate(install_progress_observer)
        await page.set_input_files("#fileInput", str(FIX / "sample-person.jpg"))

        # capture progress states while the model downloads / inference runs
        await wait_for_result(page)
        meta_log = await page.evaluate("window.__metaLog")
        title_log = await page.evaluate("window.__titleLog")
        fill_log = await page.evaluate("window.__fillLog")
        panel_log = await page.evaluate("window.__panelLog")
        saw_processing = "panelProcessing" in panel_log
        check("processing panel shown with progress UI", saw_processing, " → ".join(panel_log[:6]))
        pct_samples = [m for m in meta_log if "%" in m]
        check("model loading progress text observed (0% → 100%)", len(pct_samples) >= 2,
              " | ".join(meta_log[:10]))
        check("model progress bar filled progressively", len(set(fill_log)) >= 3, ",".join(fill_log[:10]))
        check("processing steps narrated (model → engine → cutout → encode)",
              any("AI model" in t for t in title_log) and any("engine" in t for t in title_log)
              and any("Removing the background" in t for t in title_log),
              " → ".join(title_log))

        state = await page.evaluate("window.SnipBG.state")
        cur = state["current"]
        check("background removal completed (no error panel)", True,
              f"backend={cur['backend']} seconds={cur['seconds']:.1f} out={cur['outW']}x{cur['outH']} png={cur['bytes']} bytes")
        check("output keeps original resolution 1024x683", (cur["outW"], cur["outH"]) == (1024, 683), f"{cur['outW']}x{cur['outH']}")
        check("ran fully on-device (WASM/WebGPU)", cur["backend"] in ("wasm", "webgpu"), cur["backend"])

        img_info = await page.evaluate(
            "() => { const i = document.getElementById('resultImg');"
            " return {w:i.naturalWidth, h:i.naturalHeight, complete:i.complete, hidden:i.hidden, src:i.src.slice(0,5)}; }"
        )
        check("result image shown in stage", img_info["complete"] and not img_info["hidden"] and img_info["w"] == 1024 and img_info["h"] == 683,
              json.dumps(img_info))

        # ---------- 3. download PNG and inspect alpha ----------
        async with page.expect_download(timeout=30_000) as dl_info:
            await page.click("#btnDownload")
        dl = await dl_info.value
        dl_path = SHOTS / "e2e-download-person.png"
        await dl.save_as(str(dl_path))
        check("download filename ends with -nobg.png", dl.suggested_filename == "sample-person-nobg.png", dl.suggested_filename)
        st = alpha_stats(dl_path)
        check("download is RGBA PNG at 1024x683", st["mode"] == "RGBA" and st["size"] == (1024, 683), f"{st['mode']} {st['size']}")
        check("transparent pixels present (alpha < 16)", st.get("transparent_ratio", 0) > 0.30, f"{st.get('transparent_ratio', 0):.3f}")
        check("opaque subject pixels present (alpha > 239)", st.get("opaque_ratio", 0) > 0.10, f"{st.get('opaque_ratio', 0):.3f}")
        check("soft edge pixels present (partial alpha)", st.get("partial_ratio", 0) > 0.002, f"{st.get('partial_ratio', 0):.4f}")
        check("top-left corner is transparent", st.get("corner_alpha", 255) < 16, f"alpha={st.get('corner_alpha')}")
        check("subject center is opaque", st.get("center_alpha", 0) > 200, f"alpha={st.get('center_alpha')}")

        # ---------- 4. preview background + before/after switches ----------
        await page.click('[data-bg="white"]')
        cls = await page.get_attribute("#stage", "class")
        tag = await page.inner_text("#stageTag")
        check("white preview background works", "bg-white" in cls and tag == "Cutout · White", f"{cls} | {tag}")
        await page.click('[data-bg="black"]')
        cls = await page.get_attribute("#stage", "class")
        tag = await page.inner_text("#stageTag")
        check("black preview background works", "bg-black" in cls and tag == "Cutout · Black", f"{cls} | {tag}")
        await page.click('[data-bg="checker"]')
        cls = await page.get_attribute("#stage", "class")
        tag = await page.inner_text("#stageTag")
        check("checkerboard (transparent) preview works", "bg-checker" in cls and tag == "Cutout · Transparent", f"{cls} | {tag}")
        await page.click('[data-view="original"]')
        vis = await page.evaluate("() => ({r: document.getElementById('resultImg').hidden, o: document.getElementById('originalImg').hidden})")
        check("Original/Cutout compare toggle works", vis["r"] and not vis["o"], json.dumps(vis))
        await page.click('[data-view="cutout"]')

        # screenshot of the result state (for the report)
        await page.wait_for_timeout(3400)  # let the toast fade out
        await page.evaluate("window.scrollTo(0, Math.max(0, document.getElementById('tool').getBoundingClientRect().top + window.scrollY - 76))")
        await page.wait_for_timeout(300)
        await page.screenshot(path=str(SHOTS / "e2e-result-person.png"))

        # ---------- 5. same-page second image (engine reused in memory) ----------
        model_reqs_before = [u for m, u, t in requests_log if "onnx/model_" in u]
        hf_resolve_reqs = [u for u in model_reqs_before if u.startswith("https://huggingface.co/")]
        check("model downloaded exactly once (HF resolve request)", len(hf_resolve_reqs) == 1,
              f"hf_resolve={len(hf_resolve_reqs)}, total incl. CDN redirect={len(model_reqs_before)}")

        print("[run] same page: uploading sample-product.jpg …", flush=True)
        await page.click("#btnNew")
        await page.wait_for_function("() => document.getElementById('panelIdle').classList.contains('active')")
        await page.evaluate(install_progress_observer)
        await page.set_input_files("#fileInput", str(FIX / "sample-product.jpg"))
        await wait_for_result(page)
        cur2 = (await page.evaluate("window.SnipBG.state"))["current"]
        check("second image (bag product photo) processed at original resolution", (cur2["outW"], cur2["outH"]) == (1024, 683),
              f"{cur2['outW']}x{cur2['outH']} in {cur2['seconds']:.1f}s")
        check("in-session second image reuses the loaded engine (no new model request)",
              len([u for m, u, t in requests_log if "onnx/model_" in u]) == len(model_reqs_before),
              f"model requests still {len(model_reqs_before)}")
        async with page.expect_download(timeout=30_000) as dl2_info:
            await page.click("#btnDownload")
        dl2 = await dl2_info.value
        dl2_path = SHOTS / "e2e-download-product.png"
        await dl2.save_as(str(dl2_path))
        st2 = alpha_stats(dl2_path)
        check("second PNG is RGBA with transparency (bag cutout)", st2["mode"] == "RGBA" and st2.get("transparent_ratio", 0) > 0.20 and st2.get("opaque_ratio", 0) > 0.10,
              f"transparent={st2.get('transparent_ratio', 0):.3f} opaque={st2.get('opaque_ratio', 0):.3f}")
        await page.wait_for_timeout(3400)  # let the toast fade out
        await page.evaluate("window.scrollTo(0, Math.max(0, document.getElementById('tool').getBoundingClientRect().top + window.scrollY - 76))")
        await page.wait_for_timeout(300)
        await page.screenshot(path=str(SHOTS / "e2e-result-product.png"))

        # ---------- 6. fresh page (same browser profile) → model served from Cache Storage ----------
        print("[run] new page in the same browser profile: testing cached-model path …", flush=True)
        await page.close()
        page2 = await context.new_page()
        page2.on("request", lambda r: requests_log.append((r.method, r.url, r.resource_type)))
        page2.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page2.on("pageerror", lambda e: page_errors.append(str(e)))
        page2.on("requestfailed", lambda r: failed_requests.append((r.url, r.failure)))
        requests_before_p2 = len(requests_log)
        await page2.goto(base + "/", wait_until="load")
        await page2.evaluate(install_progress_observer)
        await page2.set_input_files("#fileInput", str(FIX / "sample-person.jpg"))
        await wait_for_result(page2)
        meta_log2 = await page2.evaluate("window.__metaLog")
        title_log2 = await page2.evaluate("window.__titleLog")
        cache_seen = any("cache" in m.lower() for m in meta_log2) or any("cache" in t.lower() for t in title_log2)
        check("returning visit loads the model from browser cache", cache_seen,
              " | ".join((meta_log2[:4] + title_log2[:3])))
        model_reqs_p2 = [u for m, u, t in requests_log[requests_before_p2:] if "onnx/model_" in u]
        check("no network request for the model on the cached visit", len(model_reqs_p2) == 0, f"model_requests={len(model_reqs_p2)}")
        cur3 = (await page2.evaluate("window.SnipBG.state"))["current"]
        check("cached-visit run still completes correctly", (cur3["outW"], cur3["outH"]) == (1024, 683), f"in {cur3['seconds']:.1f}s")
        page = page2

        # ---------- 7. paste (Ctrl+V) path with a synthetic ClipboardEvent ----------
        print("[run] testing clipboard paste path …", flush=True)
        await page.click("#btnNew")
        await page.wait_for_function("() => document.getElementById('panelIdle').classList.contains('active')")
        await page.evaluate(
            """async () => {
                const res = await fetch('/tests/fixtures/sample-product.jpg');
                const blob = await res.blob();
                const file = new File([blob], 'pasted-photo.jpg', { type: 'image/jpeg' });
                const dt = new DataTransfer();
                dt.items.add(file);
                window.dispatchEvent(new ClipboardEvent('paste', { clipboardData: dt, bubbles: true, cancelable: true }));
            }"""
        )
        await wait_for_result(page)
        meta = await page.inner_text("#resultMeta")
        check("pasted image processed (paste event handler)", "pasted-photo.jpg" in meta and "1024×683" in meta, meta)

        # ---------- 8. non-image error handling ----------
        await page.click("#btnNew")
        await page.wait_for_function("() => document.getElementById('panelIdle').classList.contains('active')")
        await page.set_input_files("#fileInput", files=[{"name": "notes.txt", "mimeType": "text/plain", "buffer": b"not an image"}])
        await page.wait_for_function("() => document.getElementById('panelError').classList.contains('active')", timeout=10_000)
        emsg = await page.inner_text("#errorMsg")
        check("non-image file shows a friendly error", "isn’t an image" in emsg or "isn't an image" in emsg, emsg)
        await page.click("#btnErrorNew")
        check("error panel can return to the picker", await page.evaluate("document.getElementById('panelIdle').classList.contains('active')"))

        # ---------- 8b. Pro gate, Gumroad license activation (API mocked) ----------
        dl_before_reload = await page.evaluate("window.dataLayer.filter(a => a[0] === 'event').map(a => ({name: a[1], params: a[2] || {}}))")
        gate = await page.evaluate("window.SnipBG.state.pro.active")
        check("Pro is locked by default (no license)", gate is False)
        buy_href = await page.get_attribute("#proBuyBtn", "href")
        buy_text = await page.inner_text("#proBuyBtn")
        check("Pro section shows real Gumroad buy link ($9)", buy_href == "https://2chil.gumroad.com/l/snipbg-pro" and "$9" in buy_text, f"{buy_text} -> {buy_href}")
        check("no 'coming soon' wording remains on Pro", "coming soon" not in (await page.inner_text("body")).lower())
        await page.click("#tabBatch")
        check("Batch tab shows locked Pro paywall when not licensed", await page.is_visible("#batchLocked") and not await page.is_visible("#batchApp"))
        check("locked batch panel links to Gumroad and $9 price", await page.get_attribute("#batchBuy", "href") == "https://2chil.gumroad.com/l/snipbg-pro" and "$9" in (await page.inner_text("#batchLocked")))
        await page.click("#batchActivate")
        await page.wait_for_function("() => !document.getElementById('proModal').hidden", timeout=5_000)
        check("Activate license button opens the Pro modal", await page.is_visible("#proModal"))
        check("Pro modal has Gumroad buy link and license input", await page.get_attribute("#modalBuyBtn", "href") == "https://2chil.gumroad.com/l/snipbg-pro" and await page.is_visible("#licenseKeyInput"))

        verify_calls = []
        async def handle_verify(route):
            body = route.request.post_data or ""
            verify_calls.append((route.request.method, body))
            if "TEST-VALID-KEY-1234" in body:
                await route.fulfill(status=200, content_type="application/json", body=json.dumps({
                    "success": True,
                    "purchase": {"product_id": "m3ZDNpkjfKKnuYFsqM86hQ==", "license_key": "TEST-VALID-KEY-1234", "email": "buyer@example.com",
                                 "refunded": False, "chargebacked": False, "disputed": False, "product_name": "SnipBG Pro — Lifetime License"}
                }))
            else:
                # Same JSON body Gumroad returns (with HTTP 404); 200 here keeps the browser console clean.
                await route.fulfill(status=200, content_type="application/json", body=json.dumps(
                    {"success": False, "message": "That license does not exist for the provided product."}))
        await page.route("https://api.gumroad.com/v2/licenses/verify", handle_verify)

        await page.fill("#licenseKeyInput", "WRONG-KEY-0000")
        await page.click("#btnActivate")
        await page.wait_for_function("() => document.getElementById('licenseStatus').classList.contains('is-error')", timeout=10_000)
        err_txt = await page.inner_text("#licenseStatus")
        check("invalid license key shows a clear error and stays locked", "recognized" in err_txt and await page.evaluate("window.SnipBG.state.pro.active") is False, err_txt)
        check("license verify call posts product_id + key to Gumroad API", bool(verify_calls) and "product_id=m3ZDNpkjfKKnuYFsqM86hQ%3D%3D" in verify_calls[-1][1] and "license_key=WRONG-KEY-0000" in verify_calls[-1][1] and "increment_uses_count=false" in verify_calls[-1][1], verify_calls[-1][1][:120])

        await page.fill("#licenseKeyInput", "TEST-VALID-KEY-1234")
        await page.click("#btnActivate")
        await page.wait_for_function("() => window.SnipBG.state.pro.active === true", timeout=10_000)
        ok_txt = await page.inner_text("#licenseStatus")
        check("valid Gumroad license activates Pro", "unlocked" in ok_txt.lower(), ok_txt)
        stored = await page.evaluate("localStorage.getItem('snipbg_pro_license')")
        check("license persisted in localStorage keyed to product ID", bool(stored) and "TEST-VALID-KEY-1234" in stored and "m3ZDNpkjfKKnuYFsqM86hQ==" in stored)
        check("batch mode unlocks after activation", await page.is_visible("#batchApp") and not await page.is_visible("#batchLocked"))
        check("Pro status shown in Pro section and tab pill", "active" in (await page.inner_text("#proState")).lower() and (await page.inner_text("#batchProPill")).strip().lower() == "unlocked", await page.inner_text("#proState"))
        act_ev = await page.evaluate("window.dataLayer.filter(a => a[0] === 'event' && a[1] === 'pro_activate').map(a => a[2])")
        check("pro_activate GA4 event sent with result=success", any((e or {}).get("result") == "success" for e in act_ev), str(act_ev))
        gate_ev = await page.evaluate("window.dataLayer.filter(a => a[0] === 'event' && a[1] === 'pro_gate_click').map(a => a[2])")
        check("pro_gate_click GA4 event sent when locked features are opened", len(gate_ev) >= 1, str(gate_ev))
        await page.click("#btnProClose")

        print("[run] opening a fresh page: Pro license should persist …", flush=True)
        await page.close()
        page = await context.new_page()
        page.on("request", lambda r: requests_log.append((r.method, r.url, r.resource_type)))
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: page_errors.append(str(e)))
        page.on("requestfailed", lambda r: failed_requests.append((r.url, r.failure)))
        await page.goto(base + "/", wait_until="load")
        check("Pro stays active in a fresh page (stored license)", await page.evaluate("window.SnipBG.state.pro.active") is True)
        check("Pro license survives without another API call on reload", len(verify_calls) == 2, f"verify_calls={len(verify_calls)}")
        check("export controls enabled for licensed Pro", await page.evaluate("!document.getElementById('exportBg').disabled && !document.getElementById('exportPreset').disabled"))

        # ---------- 8c. Pro custom background color export ----------
        print("[run] uploading sample-person.jpg (Pro export tests) …", flush=True)
        await page.set_input_files("#fileInput", str(FIX / "sample-person.jpg"))
        await wait_for_result(page)
        await page.select_option("#exportBg", "custom")
        await page.fill("#exportColorHex", "#1e88e5")
        toggle = await page.evaluate("() => ({cls: document.getElementById('stage').className, tag: document.getElementById('stageTag').textContent})")
        check("custom export color previews live on the stage", "bg-custom" in toggle["cls"] and toggle["tag"] == "Cutout · Custom #1E88E5", json.dumps(toggle))
        async with page.expect_download(timeout=60_000) as dcol_info:
            await page.click("#btnExportPro")
        dcol = await dcol_info.value
        col_path = SHOTS / "e2e-export-color.png"
        await dcol.save_as(str(col_path))
        cst = alpha_stats(col_path)
        corner = pixel(col_path, 0, 0)
        center = pixel(col_path, 512, 341)
        check("Pro custom-color export filename + size", dcol.suggested_filename == "sample-person-bg-1e88e5.png" and cst["size"] == (1024, 683) and cst["mode"] == "RGBA", f"{dcol.suggested_filename} {cst['mode']} {cst['size']}")
        check("custom-color export fills #1E88E5 behind the cutout", all(abs(corner[i] - v) <= 3 for i, v in enumerate((30, 136, 229))) and corner[3] == 255 and center[3] == 255, f"corner={corner} center={center}")

        # ---------- 8d. Pro e-commerce preset export (Amazon 2000×2000 #FFFFFF) ----------
        await page.select_option("#exportPreset", "amazon")
        auto_bg = await page.input_value("#exportBg")
        check("choosing a product preset switches background to white", auto_bg == "white", auto_bg)
        async with page.expect_download(timeout=60_000) as damz_info:
            await page.click("#btnExportPro")
        damz = await damz_info.value
        amz_path = SHOTS / "e2e-export-amazon.png"
        await damz.save_as(str(amz_path))
        ast_ = alpha_stats(amz_path)
        abox = non_white_bbox(amz_path)
        amz_corner = pixel(amz_path, 0, 0)
        check("Amazon preset downloads 2000×2000 PNG", damz.suggested_filename == "sample-person-amazon-2000x2000.png" and ast_["size"] == (2000, 2000), f"{damz.suggested_filename} {ast_['size']} {ast_['mode']}")
        bw, bh = abox[2] - abox[0], abox[3] - abox[1]
        acx, acy = (abox[0] + abox[2]) / 2, (abox[1] + abox[3]) / 2
        check("Amazon preset background is pure #FFFFFF", amz_corner[:3] == (255, 255, 255) and (len(amz_corner) == 3 or amz_corner[3] == 255), f"corner={amz_corner}")
        check("Amazon preset centers subject at ~85% fill", 1680 <= max(bw, bh) <= 1720 and abs(acx - 1000) <= 6 and abs(acy - 1000) <= 6, f"bbox={abox} max={max(bw, bh)} center=({acx:.1f},{acy:.1f})")

        # ---------- 8e. Pro batch removal + ZIP (Amazon preset, 2 photos) ----------
        print("[run] batch: 2 product photos with Amazon preset …", flush=True)
        await page.click("#tabBatch")
        await page.select_option("#batchPreset", "amazon")
        await page.set_input_files("#batchInput", [str(FIX / "sample-person.jpg"), str(FIX / "sample-product.jpg")])
        await page.wait_for_function("() => window.SnipBG.state.batch.status === 'done'", timeout=300_000)
        bs = await page.evaluate("window.SnipBG.state.batch")
        check("batch processed both photos with Amazon preset", bs["total"] == 2 and bs["done"] == 2 and bs["failed"] == 0 and bs["preset"] == "amazon", json.dumps({k: bs[k] for k in ('total', 'done', 'failed', 'preset', 'seconds')}))
        check("batch items render 2000×2000 outputs", all(it["status"] == "done" and it["outW"] == 2000 and it["outH"] == 2000 and it["outName"].endswith("-amazon-2000x2000.png") for it in bs["items"]), json.dumps([(it["name"], it["outW"], it["outH"], it["outName"]) for it in bs["items"]]))
        check("batch list shows 2 completed rows", await page.locator(".batch-item").count() == 2 and await page.locator('.batch-chip[data-chip="done"]').count() == 2)
        async with page.expect_download(timeout=60_000) as zinfo:
            await page.click("#btnBatchZip")
        zdl = await zinfo.value
        zip_path = SHOTS / "e2e-batch-amazon.zip"
        await zdl.save_as(str(zip_path))
        zf = zipfile.ZipFile(zip_path)
        zip_names = sorted(zf.namelist())
        check("ZIP download named per preset and is a valid archive", zdl.suggested_filename == "snipbg-batch-amazon.zip" and zf.testzip() is None, f"{zdl.suggested_filename} names={zip_names}")
        check("ZIP contains the 2 expected PNG files", zip_names == ["sample-person-amazon-2000x2000.png", "sample-product-amazon-2000x2000.png"], str(zip_names))
        zmetas = []
        z_ok = True
        for n in zip_names:
            zp = SHOTS / ("e2e-zip-" + n)
            zp.write_bytes(zf.read(n))
            im = Image.open(zp)
            box = non_white_bbox(zp)
            zmetas.append((n, im.size, im.mode, box, pixel(zp, 0, 0)))
            if im.size != (2000, 2000) or pixel(zp, 0, 0)[:3] != (255, 255, 255):
                z_ok = False
            if not (1680 <= max(box[2] - box[0], box[3] - box[1]) <= 1720):
                z_ok = False
        check("ZIP PNGs are 2000×2000, pure white, subject ~85% centered", z_ok, str(zmetas))
        zip_ev = await page.evaluate("window.dataLayer.filter(a => a[0] === 'event' && a[1] === 'zip_download').map(a => a[2])")
        check("zip_download GA4 event sent with file_count=2", any((e or {}).get("file_count") == 2 and (e or {}).get("pro") is True for e in zip_ev), str(zip_ev))

        # batch transparent preset (1 file) → per-item PNG download
        print("[run] batch: 1 photo with transparent preset …", flush=True)
        await page.select_option("#batchPreset", "transparent")
        await page.set_input_files("#batchInput", [str(FIX / "sample-product.jpg")])
        await page.wait_for_function("() => window.SnipBG.state.batch.status === 'done' && window.SnipBG.state.batch.preset === 'transparent'", timeout=300_000)
        bs2 = await page.evaluate("window.SnipBG.state.batch")
        check("batch transparent preset outputs original-size PNG", bs2["total"] == 1 and bs2["done"] == 1 and bs2["items"][0]["outW"] == 1024 and bs2["items"][0]["outH"] == 683 and bs2["items"][0]["outName"] == "sample-product-nobg.png", json.dumps(bs2["items"]))
        async with page.expect_download(timeout=30_000) as pit_info:
            await page.click(".batch-download")
        pit = await pit_info.value
        pit_path = SHOTS / "e2e-batch-transparent-item.png"
        await pit.save_as(str(pit_path))
        pst = alpha_stats(pit_path)
        check("batch transparent item is an RGBA PNG with real transparency", pit.suggested_filename == "sample-product-nobg.png" and pst["mode"] == "RGBA" and pst["size"] == (1024, 683) and pst.get("transparent_ratio", 0) > 0.20 and pst.get("opaque_ratio", 0) > 0.10, f"{pst}")

        ev_after = await page.evaluate("(window.dataLayer || []).filter(a => a[0] === 'event').map(a => ({name: a[1], params: a[2] || {}}))")
        ev_names = {e["name"] for e in ev_after}
        check("GA4 conversion events pushed after fresh page (bg_remove, download, batch, zip)",
              {"bg_remove_start", "bg_remove_complete", "download_png", "batch_start", "batch_complete", "zip_download"} <= ev_names, str(sorted(ev_names)))
        await page.click("#tabSingle")

        # ---------- 8f. long-tail SEO pages (incl. remove-bg-alternative), sitemap, verification file, consent Accept path ----------
        seo_pages = ["product-photo-background-remover.html", "transparent-png-maker.html", "remove-white-background.html", "profile-picture-background-remover.html", "remove-bg-alternative.html", "photoroom-alternative.html"]
        for path in seo_pages:
            r = await context.request.get(base + "/" + path)
            txt = await r.text() if r.status == 200 else ""
            await page.goto(base + "/" + path, wait_until="load")
            body_txt = await page.inner_text("body")
            h1s = await page.locator("h1").count()
            ld_ok = await page.evaluate("() => { const s = document.querySelector('script[type=\"application/ld+json\"]'); if (!s) return false; try { const d = JSON.parse(s.textContent); const g = d['@graph'] || []; return g.some(x => x['@type'] === 'FAQPage') && g.some(x => x['@type'] === 'BreadcrumbList'); } catch(e) { return false; } }")
            check(f"SEO page {path}: HTTP 200 with unique title, single H1, rich content",
                  r.status == 200 and "SnipBG" in txt and h1s == 1 and len(body_txt) > 2500 and f'<link rel="canonical" href="https://snipbg.runlocaltools.com/{path}"' in txt, f"status={r.status} h1={h1s} chars={len(body_txt)}")
            check(f"SEO page {path}: FAQPage + Breadcrumb JSON-LD and GA4/consent tags", ld_ok and txt.count("G-DS02TPSSWM") >= 2 and "'consent', 'default'" in txt and "analytics_storage: 'denied'" in txt and 'src="assets/consent.js"' in txt)
            links = await page.evaluate("() => [...document.querySelectorAll('a[href]')].map(a => a.getAttribute('href')).filter(h => h && !h.startsWith('http') && !h.startsWith('mailto:') && !h.startsWith('#'))")
            broken = []
            for h in sorted(set(links)):
                path_only = h.split('#')[0]
                if not path_only:
                    continue
                rr = await context.request.get(urllib.parse.urljoin(base + "/" + path, path_only))
                if rr.status != 200:
                    broken.append((h, rr.status))
            check(f"SEO page {path}: all internal links resolve", not broken, f"{len(set(links))} links" + (f" broken={broken}" if broken else ""))

        await page.goto(base + "/", wait_until="load")
        sm = await context.request.get(base + "/sitemap.xml")
        sm_txt = await sm.text()
        ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        locs = [e.text for e in ET.fromstring(sm_txt).findall("s:url/s:loc", ns)]
        prod = "https://snipbg.runlocaltools.com/"
        check("sitemap.xml lists home + 6 long-tail pages + faq/about/privacy", sm.status == 200 and all(f"{prod}{p}" in locs for p in seo_pages) and prod in locs and f"{prod}faq.html" in locs and len(locs) == 10, f"{len(locs)} urls")
        vr = await context.request.get(base + "/google3191348b2681486b.html")
        check("Google Search Console verification file served", vr.status == 200 and "google-site-verification: google3191348b2681486b.html" in (await vr.text()), f"status={vr.status}")
        cr = await context.request.get(base + "/assets/consent.js")
        check("consent.js served", cr.status == 200, f"status={cr.status}")

        # fresh context: Accept path + banner state after reload (light page, no model)
        ctx2 = await browser.new_context(viewport={"width": 1280, "height": 1000})
        p2 = await ctx2.new_page()
        p2_errors = []
        p2.on("pageerror", lambda e: p2_errors.append(str(e)))
        await p2.goto(base + "/transparent-png-maker.html", wait_until="load")
        check("fresh visitor sees consent banner on SEO page", await p2.is_visible("#cookie-banner"))
        await p2.click('[data-consent-choice="granted"]')
        await p2.wait_for_function("() => document.getElementById('cookie-banner').hidden", timeout=5_000)
        check("Accept stores granted choice in localStorage", await p2.evaluate("localStorage.getItem('snipbg_consent')") == "granted")
        dl_a = await p2.evaluate("window.dataLayer.map(a => Array.from(a).map(x => (x && typeof x === 'object' && !(x instanceof Date)) ? Object.assign({}, x) : (x instanceof Date ? 'DATE' : x)))")
        check("Accept sends consent update analytics_storage=granted", any(len(e) >= 3 and e[0] == "consent" and e[1] == "update" and e[2].get("analytics_storage") == "granted" for e in dl_a), str(dl_a[-1] if dl_a else None))
        await p2.reload(wait_until="load")
        await p2.wait_for_timeout(400)
        dl_b = await p2.evaluate("window.dataLayer.map(a => Array.from(a).map(x => (x && typeof x === 'object' && !(x instanceof Date)) ? Object.assign({}, x) : (x instanceof Date ? 'DATE' : x)))")
        kinds = [(e[0], e[1]) for e in dl_b if len(e) >= 2 and e[0] in ("consent", "config")]
        check("saved Accept is restored: default denied → update granted → config order", kinds[:3] == [("consent", "default"), ("consent", "update"), ("config", "G-DS02TPSSWM")] and dl_b[1][2].get("analytics_storage") == "granted", str(kinds[:4]))
        check("banner stays hidden after choice is saved", await p2.evaluate("document.getElementById('cookie-banner').hidden"))
        check("SEO page has no JS errors", len(p2_errors) == 0, "; ".join(p2_errors[:2]))
        await ctx2.close()

        # ---------- 9. static pages & internal links ----------
        for path in ["/faq.html", "/about.html", "/privacy.html", "/404.html", "/robots.txt", "/sitemap.xml",
                     "/assets/style.css", "/assets/app.js", "/assets/favicon.svg", "/assets/og-image.png",
                     "/assets/consent.js", "/google3191348b2681486b.html",
                     "/product-photo-background-remover.html", "/transparent-png-maker.html",
                     "/remove-white-background.html", "/profile-picture-background-remover.html", "/remove-bg-alternative.html", "/photoroom-alternative.html"]:
            r = await context.request.get(base + path)
            check(f"GET {path} → 200", r.status == 200, f"status={r.status} type={r.headers.get('content-type', '')[:30]}")

        await page.goto(base + "/", wait_until="load")
        links = await page.evaluate(
            "() => [...document.querySelectorAll('a[href]')].map(a => a.getAttribute('href'))"
            ".filter(h => h && !h.startsWith('http') && !h.startsWith('mailto:') && !h.startsWith('#'))"
        )
        broken = []
        for h in sorted(set(links)):
            path = h.split("#")[0]
            if not path:
                continue
            full = urllib.parse.urljoin(base + "/", path)
            r = await context.request.get(full)
            if r.status != 200:
                broken.append((h, r.status))
        check("all internal links on home page resolve", not broken, f"{len(set(links))} links checked" + (f" broken={broken}" if broken else ""))
        for pg in ["faq.html", "about.html", "privacy.html"]:
            await page.goto(base + "/" + pg, wait_until="load")
            t = await page.inner_text("body")
            check(f"{pg} renders content", len(t) > 800 and "SnipBG" in t, f"{len(t)} chars")
        await page.goto(base + "/", wait_until="load")
        await page.screenshot(path=str(SHOTS / "e2e-home-full.png"), full_page=True)

        # ---------- 10. privacy: no uploads / no unexpected hosts ----------
        methods = sorted({m for m, u, t in requests_log})
        verify_url = "https://api.gumroad.com/v2/licenses/verify"
        non_ga_writes = [(m, u) for m, u, t in requests_log if m not in ("GET", "HEAD", "OPTIONS") and not is_ga_host(urllib.parse.urlparse(u).hostname or "") and not (m == "POST" and u.split("?")[0] == verify_url)]
        ga_posts = [(m, u) for m, u, t in requests_log if m == "POST" and is_ga_host(urllib.parse.urlparse(u).hostname or "")]
        check("no image upload requests sent (only GA collect + license verify POST)", not non_ga_writes, f"methods={methods} ga_posts={len(ga_posts)} other={non_ga_writes[:2]}")
        hosts = sorted({(urllib.parse.urlparse(u).hostname or "") for m, u, t in requests_log})
        unexpected = [h for h in hosts if h not in ALLOWED_HOSTS and not h.endswith("huggingface.co") and not h.endswith("hf.co") and not is_ga_host(h)]
        check("all network hosts are expected (site, jsdelivr, huggingface, google analytics, gumroad verify)", not unexpected, f"hosts={hosts} unexpected={unexpected}")
        gumroad_reqs = [(m, u) for m, u, t in requests_log if "api.gumroad.com" in u]
        check("Gumroad API contacted only via the mocked license verify endpoint", all(m == "POST" and u.split("?")[0] == verify_url for m, u in gumroad_reqs) and len(gumroad_reqs) == 2, f"{len(gumroad_reqs)} requests")
        image_requests = [u for m, u, t in requests_log if "sample-person" in u or "sample-product" in u or "pasted-photo" in u]
        check("no sample image ever sent to a remote host", all(u.startswith(base) for u in image_requests), f"local only: {len(image_requests)}")

        # ---------- 11. JS errors ----------
        check("zero page errors", len(page_errors) == 0, "; ".join(page_errors[:3]))
        print("console.error lines:", console_errors[:8])
        check("zero console errors", len(console_errors) == 0, "; ".join(c.splitlines()[0][:160] for c in console_errors[:3]))
        net_failed = [(u, f) for u, f in failed_requests if "favicon" not in u]
        check("zero failed network requests", len(net_failed) == 0, str(net_failed[:2]))

        await browser.close()

    httpd.shutdown()

    print("\n================ E2E SUMMARY ================")
    passed = sum(1 for _, ok, _ in results if ok)
    failed = [r for r in results if not r[1]]
    print(f"{passed}/{len(results)} checks passed")
    for name, ok, detail in failed:
        print("  FAILED:", name, "—", detail)
    print("screenshots:", ", ".join(str(p) for p in sorted(SHOTS.glob("e2e-*.png"))))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(run()))

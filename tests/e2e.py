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

from PIL import Image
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
}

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

        # ---------- 9. static pages & internal links ----------
        for path in ["/faq.html", "/about.html", "/privacy.html", "/404.html", "/robots.txt", "/sitemap.xml",
                     "/assets/style.css", "/assets/app.js", "/assets/favicon.svg", "/assets/og-image.png"]:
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
        check("no POST/PUT upload requests sent", all(m in ("GET", "HEAD", "OPTIONS") for m in methods), f"methods={methods}")
        hosts = sorted({(urllib.parse.urlparse(u).hostname or "") for m, u, t in requests_log})
        unexpected = [h for h in hosts if h not in ALLOWED_HOSTS and not h.endswith("huggingface.co") and not h.endswith("hf.co")]
        check("all network hosts are expected (site, jsdelivr, huggingface)", not unexpected, f"hosts={hosts} unexpected={unexpected}")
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

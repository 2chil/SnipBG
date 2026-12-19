#!/usr/bin/env python3
"""Live smoke test against the deployed GitHub Pages site.

Opens https://2chil.github.io/SnipBG/ in headless Chromium, removes a real
background end-to-end with the deployed assets, checks the downloaded PNG's
alpha channel, and confirms zero JS errors.

    FONTCONFIG_FILE=/tmp/fonts.conf LD_LIBRARY_PATH=/workspace/.tmp/sysroot/usr/lib/x86_64-linux-gnu python3 tests/test_live.py
"""
import asyncio
import json
import pathlib
import sys
import time
import urllib.parse

from PIL import Image
from playwright.async_api import async_playwright

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIX = ROOT / "tests" / "fixtures"
SHOTS = ROOT.parent / "screenshots"
SHOTS.mkdir(parents=True, exist_ok=True)
LIVE = "https://2chil.github.io/SnipBG/"

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""), flush=True)
    return ok


def alpha_stats(png_path):
    im = Image.open(png_path)
    out = {"size": im.size, "mode": im.mode}
    if im.mode == "RGBA":
        a = im.getchannel("A")
        hist = a.histogram()
        total = im.width * im.height
        out["transparent_ratio"] = sum(hist[:16]) / total
        out["opaque_ratio"] = sum(hist[240:]) / total
        out["partial_ratio"] = (total - sum(hist[:16]) - sum(hist[240:])) / total
        out["corner_alpha"] = a.getpixel((0, 0))
        out["center_alpha"] = a.getpixel((im.width // 2, im.height // 2))
    return out


async def run():
    requests_log, console_errors, page_errors, failed = [], [], [], []
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chromium", headless=True, args=["--no-sandbox"])
        context = await browser.new_context(viewport={"width": 1280, "height": 1000}, accept_downloads=True)
        page = await context.new_page()
        page.on("request", lambda r: requests_log.append((r.method, r.url, r.resource_type)))
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: page_errors.append(str(e)))
        page.on("requestfailed", lambda r: failed.append((r.url, r.failure)))

        t0 = time.time()
        resp = await page.goto(LIVE, wait_until="load")
        check("live home page HTTP 200", resp and resp.status == 200, f"status={resp.status if resp else None} in {time.time()-t0:.1f}s")
        check("live title mentions SnipBG", "SnipBG" in (await page.title()), await page.title())
        body = await page.inner_text("body")
        check("trust messages present on live page", all(s in body for s in ["No Uploads", "100% On-Device", "Commercial Use OK", "Free & Unlimited"]))
        check("app.js loaded live (SnipBG hook present)", await page.evaluate("typeof window.SnipBG === 'object'"))

        # static pages on the live site
        for path in ["faq.html", "about.html", "privacy.html", "robots.txt", "sitemap.xml",
                     "assets/app.js", "assets/style.css", "assets/og-image.png", "assets/favicon.svg"]:
            r = await context.request.get(LIVE + path)
            check(f"live GET /{path} → 200", r.status == 200, f"status={r.status}")

        # install progress observer, then upload the sample portrait
        await page.evaluate(
            """() => {
                window.__metaLog = []; window.__titleLog = [];
                const push = (arr, v) => { if (arr[arr.length - 1] !== v) arr.push(v); };
                const el = document.getElementById('stepModelMeta');
                new MutationObserver(() => push(window.__metaLog, el.textContent)).observe(el, { childList: true, characterData: true, subtree: true });
                const t = document.getElementById('procTitle');
                new MutationObserver(() => push(window.__titleLog, t.textContent)).observe(t, { childList: true, characterData: true, subtree: true });
            }"""
        )
        print("[live] uploading sample-person.jpg …", flush=True)
        t1 = time.time()
        await page.set_input_files("#fileInput", str(FIX / "sample-person.jpg"))
        await page.wait_for_function(
            "() => document.getElementById('panelResult').classList.contains('active')"
            " || document.getElementById('panelError').classList.contains('active')", timeout=300_000
        )
        err = await page.evaluate("document.getElementById('panelError').classList.contains('active')")
        if err:
            msg = await page.inner_text("#errorMsg")
            check("live background removal completed", False, msg)
            raise SystemExit(1)
        await page.wait_for_function("() => window.SnipBG.state.current !== null", timeout=15_000)
        elapsed = time.time() - t1
        state = await page.evaluate("window.SnipBG.state")
        cur = state["current"]
        meta_log = await page.evaluate("window.__metaLog")
        title_log = await page.evaluate("window.__titleLog")
        check("live background removal completed", True,
              f"backend={cur['backend']} inference={cur['seconds']:.1f}s total={elapsed:.1f}s out={cur['outW']}x{cur['outH']}")
        check("live output at original resolution 1024x683", (cur["outW"], cur["outH"]) == (1024, 683))
        check("live progress UI observed", any("%" in m for m in meta_log) and any("Removing the background" in t for t in title_log),
              " | ".join(meta_log[:6]))

        async with page.expect_download(timeout=30_000) as dl_info:
            await page.click("#btnDownload")
        dl = await dl_info.value
        dl_path = SHOTS / "live-download-person.png"
        await dl.save_as(str(dl_path))
        st = alpha_stats(dl_path)
        check("live download is RGBA PNG 1024x683", st["mode"] == "RGBA" and st["size"] == (1024, 683), f"{st['mode']} {st['size']}")
        check("live download has transparent background + opaque subject + soft edges",
              st.get("transparent_ratio", 0) > 0.30 and st.get("opaque_ratio", 0) > 0.10 and st.get("partial_ratio", 0) > 0.002,
              f"transparent={st.get('transparent_ratio', 0):.3f} opaque={st.get('opaque_ratio', 0):.3f} partial={st.get('partial_ratio', 0):.4f}")
        check("live corner transparent / center opaque", st.get("corner_alpha", 255) < 16 and st.get("center_alpha", 0) > 200,
              f"corner={st.get('corner_alpha')} center={st.get('center_alpha')}")

        await page.click('[data-bg="white"]')
        tag = await page.inner_text("#stageTag")
        check("live preview background toggle works", tag == "Cutout · White", tag)

        await page.wait_for_timeout(3400)
        await page.evaluate("window.scrollTo(0, Math.max(0, document.getElementById('tool').getBoundingClientRect().top + window.scrollY - 76))")
        await page.wait_for_timeout(250)
        await page.screenshot(path=str(SHOTS / "live-result.png"))

        hosts = sorted({(urllib.parse.urlparse(u).hostname or "") for m, u, t in requests_log})
        methods = sorted({m for m, u, t in requests_log})
        check("live: no upload requests (GET only)", methods == ["GET"], f"methods={methods}")
        check("live: only expected hosts contacted", set(hosts) <= {"", "2chil.github.io", "cdn.jsdelivr.net", "huggingface.co", "us.aws.cdn.hf.co", "cdn-lfs.huggingface.co", "cdn-lfs.hf.co", "cas-bridge.xethub.hf.co"},
              f"hosts={hosts}")
        arch = [u for m, u, t in requests_log if "SnipBG" in u or "assets/app.js" in u]
        check("live: app assets served from 2chil.github.io", any("2chil.github.io" in u for u in arch), f"{len(arch)} asset requests")
        check("live: zero page errors", len(page_errors) == 0, "; ".join(page_errors[:2]))
        check("live: zero console errors", len(console_errors) == 0, "; ".join(c.splitlines()[0][:120] for c in console_errors[:2]))
        check("live: zero failed requests", len(failed) == 0, str(failed[:2]))

        await browser.close()

    passed = sum(1 for _, ok, _ in results if ok)
    failed_checks = [r for r in results if not r[1]]
    print(f"\n================ LIVE SUMMARY: {passed}/{len(results)} ================")
    for n, ok, d in failed_checks:
        print("  FAILED:", n, "—", d)
    return 0 if not failed_checks else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(run()))

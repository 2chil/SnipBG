#!/usr/bin/env python3
"""Live smoke test against the deployed GitHub Pages site.

Opens https://snipbg.runlocaltools.com/ in headless Chromium, removes a real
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
import zipfile

from PIL import Image, ImageChops
from playwright.async_api import async_playwright

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIX = ROOT / "tests" / "fixtures"
SHOTS = ROOT.parent / "screenshots"
SHOTS.mkdir(parents=True, exist_ok=True)
LIVE = "https://snipbg.runlocaltools.com/"

results = []
GA_HOSTS = ("google-analytics.com", "analytics.google.com")


def is_ga_host(host):
    return any(host == s or host.endswith("." + s) for s in GA_HOSTS)


def non_white_bbox(png_path, threshold=14):
    im = Image.open(png_path).convert("RGB")
    diff = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).convert("L")
    return diff.point(lambda v: 255 if v > threshold else 0).getbbox()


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

        # GA4 + Consent Mode v2 + cookie banner
        await page.wait_for_function("() => typeof window.gtag === 'function'", timeout=10_000)
        dl0 = await page.evaluate("window.dataLayer.map(a => Array.from(a).map(x => (x && typeof x === 'object' && !(x instanceof Date)) ? Object.assign({}, x) : (x instanceof Date ? 'DATE' : x)))")
        dflt = next((e for e in dl0 if len(e) >= 3 and e[0] == "consent" and e[1] == "default"), None)
        cfg = next((e for e in dl0 if len(e) >= 2 and e[0] == "config"), None)
        check("live: Consent Mode v2 default denied + GA4 G-DS02TPSSWM configured", bool(dflt) and dflt[2].get("analytics_storage") == "denied" and bool(cfg) and cfg[1] == "G-DS02TPSSWM", str(cfg))
        check("live: cookie consent banner shown on first visit", await page.is_visible("#cookie-banner"))
        await page.click('[data-consent-choice="denied"]')
        await page.wait_for_function("() => document.getElementById('cookie-banner').hidden", timeout=5_000)
        check("live: Decline stores denied choice", await page.evaluate("localStorage.getItem('snipbg_consent')") == "denied")
        check("live: Pro section has real Gumroad $9 buy link", await page.get_attribute("#proBuyBtn", "href") == "https://2chil.gumroad.com/l/snipbg-pro" and "$9" in (await page.inner_text("#proBuyBtn")))
        check("live: 'coming soon' wording removed from Pro", "coming soon" not in body.lower())
        await page.click("#tabBatch")
        check("live: batch tab is locked for unlicensed visitors with Gumroad link", await page.is_visible("#batchLocked") and await page.get_attribute("#batchBuy", "href") == "https://2chil.gumroad.com/l/snipbg-pro")
        await page.click("#tabSingle")

        # static pages on the live site
        seo_pages = ["product-photo-background-remover.html", "transparent-png-maker.html", "remove-white-background.html", "profile-picture-background-remover.html", "remove-bg-alternative.html", "photoroom-alternative.html"]
        for path in ["faq.html", "about.html", "privacy.html", "robots.txt", "sitemap.xml",
                     "assets/app.js", "assets/style.css", "assets/og-image.png", "assets/favicon.svg",
                     "assets/consent.js", "google3191348b2681486b.html"] + seo_pages:
            r = await context.request.get(LIVE + path)
            check(f"live GET /{path} → 200", r.status == 200, f"status={r.status}")
            if path in seo_pages:
                t = await r.text()
                check(f"live SEO page {path} has GA4 + consent + canonical", "G-DS02TPSSWM" in t and "assets/consent.js" in t and f'rel="canonical" href="{LIVE}{path}"' in t and "FAQPage" in t)
        sm_txt = await (await context.request.get(LIVE + "sitemap.xml")).text()
        check("live sitemap.xml lists the 6 long-tail SEO pages", all(f"{LIVE}{p}" in sm_txt for p in seo_pages))
        lrlt = await page.evaluate("() => [...document.querySelectorAll('.site-footer .footer-col-rlt a[href]')].map(a => a.getAttribute('href'))")
        check("live: footer RunLocalTools column links hub + 15 sibling tools (16-tool network)", lrlt == [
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
        ], str(lrlt))
        for p in ["faq.html", "about.html", "privacy.html"] + seo_pages:
            pt = (await (await context.request.get(LIVE + p)).text())
            check(f"live: {p} has the RunLocalTools footer column", 'class="footer-col footer-col-rlt"' in pt and 'https://runlocaltools.com/' in pt)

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

        # Pro license activation (Gumroad verify mocked) + Amazon preset export
        check("live: Pro export panel locked for unlicensed visitor", await page.get_attribute("#proExport", "data-pro-locked") == "true")
        async def handle_verify(route):
            body = route.request.post_data or ""
            await route.fulfill(status=200, content_type="application/json", body=json.dumps({
                "success": "TEST-VALID-KEY-1234" in body,
                "purchase": {"product_id": "m3ZDNpkjfKKnuYFsqM86hQ==", "license_key": "TEST-VALID-KEY-1234", "email": "buyer@example.com", "refunded": False},
                "message": "That license does not exist for the provided product."}))
        await page.route("https://api.gumroad.com/v2/licenses/verify", handle_verify)
        await page.click("#proActivateBtn")
        await page.wait_for_function("() => !document.getElementById('proModal').hidden", timeout=5_000)
        await page.fill("#licenseKeyInput", "TEST-VALID-KEY-1234")
        await page.click("#btnActivate")
        await page.wait_for_function("() => window.SnipBG.state.pro.active === true", timeout=10_000)
        check("live: Pro activates from a Gumroad license key", await page.evaluate("window.SnipBG.state.pro.active") is True)
        await page.click("#btnProClose")
        await page.select_option("#exportPreset", "amazon")
        async with page.expect_download(timeout=60_000) as lamz_info:
            await page.click("#btnExportPro")
        lamz = await lamz_info.value
        lamz_path = SHOTS / "live-export-amazon.png"
        await lamz.save_as(str(lamz_path))
        ast_ = alpha_stats(lamz_path)
        abox = non_white_bbox(lamz_path)
        corner = Image.open(lamz_path).convert("RGB").getpixel((0, 0))
        bw, bh = abox[2] - abox[0], abox[3] - abox[1]
        check("live: Amazon preset export is 2000×2000 on pure #FFFFFF", ast_["size"] == (2000, 2000) and corner == (255, 255, 255), f"{ast_['size']} corner={corner}")
        check("live: Amazon preset centers subject at ~85% fill", 1680 <= max(bw, bh) <= 1720 and abs((abox[0] + abox[2]) / 2 - 1000) <= 6, f"bbox={abox}")

        # live batch (2 photos, Amazon preset) + ZIP
        await page.click("#tabBatch")
        await page.select_option("#batchPreset", "amazon")
        await page.set_input_files("#batchInput", [str(FIX / "sample-person.jpg"), str(FIX / "sample-product.jpg")])
        await page.wait_for_function("() => window.SnipBG.state.batch.status === 'done'", timeout=300_000)
        bstate = await page.evaluate("window.SnipBG.state.batch")
        check("live: batch processed 2 photos with Amazon preset", bstate["total"] == 2 and bstate["done"] == 2 and bstate["failed"] == 0, json.dumps({k: bstate[k] for k in ("total", "done", "failed", "seconds")}))
        async with page.expect_download(timeout=60_000) as lzip_info:
            await page.click("#btnBatchZip")
        lzip = await lzip_info.value
        lzip_path = SHOTS / "live-batch-amazon.zip"
        await lzip.save_as(str(lzip_path))
        zf = zipfile.ZipFile(lzip_path)
        znames = sorted(zf.namelist())
        zok = zf.testzip() is None and len(znames) == 2
        for n in znames:
            zp = SHOTS / ("live-zip-" + n)
            zp.write_bytes(zf.read(n))
            im = Image.open(zp)
            if im.size != (2000, 2000) or im.convert("RGB").getpixel((0, 0)) != (255, 255, 255):
                zok = False
        check("live: batch ZIP contains two valid 2000×2000 white PNGs", zok, str(znames))
        await page.click("#tabSingle")

        await page.wait_for_timeout(3400)
        await page.evaluate("window.scrollTo(0, Math.max(0, document.getElementById('tool').getBoundingClientRect().top + window.scrollY - 76))")
        await page.wait_for_timeout(250)
        await page.screenshot(path=str(SHOTS / "live-result.png"))

        hosts = sorted({(urllib.parse.urlparse(u).hostname or "") for m, u, t in requests_log})
        methods = sorted({m for m, u, t in requests_log})
        verify_url = "https://api.gumroad.com/v2/licenses/verify"
        bad_writes = [(m, u) for m, u, t in requests_log if m not in ("GET", "HEAD", "OPTIONS") and not is_ga_host(urllib.parse.urlparse(u).hostname or "") and not (m == "POST" and u.split("?")[0] == verify_url)]
        check("live: no image upload requests (only GA collect + mocked license verify POST)", not bad_writes, f"methods={methods} bad={bad_writes[:2]}")
        allowed_live = {"", "snipbg.runlocaltools.com", "cdn.jsdelivr.net", "huggingface.co", "us.aws.cdn.hf.co", "cdn-lfs.huggingface.co", "cdn-lfs.hf.co", "cas-bridge.xethub.hf.co",
                        "www.googletagmanager.com", "www.google-analytics.com", "region1.google-analytics.com", "api.gumroad.com"}
        unexpected = [h for h in hosts if h not in allowed_live and not is_ga_host(h)]
        check("live: only expected hosts contacted", not unexpected, f"hosts={hosts} unexpected={unexpected}")
        arch = [u for m, u, t in requests_log if "SnipBG" in u or "assets/app.js" in u]
        check("live: app assets served from snipbg.runlocaltools.com", any("snipbg.runlocaltools.com" in u for u in arch), f"{len(arch)} asset requests")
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

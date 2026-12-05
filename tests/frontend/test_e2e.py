"""End-to-end browser test of the seven-stage journey for configurations A-D.

    python tests/frontend/test_e2e.py --base-url http://127.0.0.1:8000 [--shots out/]

Drives a real Chromium (Playwright). For each configuration it walks stages
1-7, checks that the charts render, that clicking a stimulus updates the 3D
read-out to exactly the value the API returned for that scene, and that the
report export downloads. Console errors fail the test.
"""

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

CONFIGS = {
    "A": dict(n=1, groups=["VISp--Slc17a7-IRES2-Cre"], f=1, feats=["rms_contrast"]),
    "B": dict(n=1, groups=["VISp--Slc17a7-IRES2-Cre"], f=2, feats=["rms_contrast", "high_spatial_freq_fraction"]),
    "C": dict(n=2, groups=["VISp--Rorb-IRES2-Cre", "VISp--Cux2-CreERT2"], f=1, feats=["rms_contrast"]),
    "D": dict(n=2, groups=["VISp--Rorb-IRES2-Cre", "VISp--Cux2-CreERT2"], f=2, feats=["rms_contrast", "high_spatial_freq_fraction"]),
}
results = []


def check(label, ok, detail=""):
    results.append((ok, label))
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))


def chrome_path():
    for p in ("/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"):
        if os.path.exists(p):
            return p
    return None


def run(base, shots, viewport=(1600, 1000)):
    shots = Path(shots) if shots else None
    if shots:
        shots.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=chrome_path(),
                                     args=["--use-gl=angle", "--use-angle=swiftshader",
                                           "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        for key, cfg in CONFIGS.items():
            print(f"\nConfiguration {key}")
            ctx = browser.new_context(viewport={"width": viewport[0], "height": viewport[1]},
                                      accept_downloads=True)
            page = ctx.new_page()
            errors = []
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(base + "/")
            page.wait_for_selector("#landing-stats b")
            page.wait_for_timeout(1500)
            if shots and key == "A":
                page.screenshot(path=str(shots / "00_landing.png"))
            page.click("#btn-begin")
            # stage 1
            page.click(f".choice[data-n='{cfg['n']}']")
            page.click("[data-go='2']")
            # stage 2
            for g in cfg["groups"]:
                page.click(f".gcard[data-id='{g}']")
            check("stage 2 selection tags shown", page.locator(".gcard .tag").count() == cfg["n"])
            if shots:
                page.wait_for_timeout(800)
                page.screenshot(path=str(shots / f"{key}_2_groups.png"))
            page.click("#stage-main [data-go='3']")
            # stage 3
            page.click(f"[data-fc='{cfg['f']}']")
            for f in cfg["feats"]:
                page.click(f".fcard[data-f='{f}']")
            page.wait_for_selector("#validation .notice.ok", timeout=15000)
            check("configuration validated", True, page.inner_text("#validation .notice.ok").split("\n")[0])
            if shots:
                page.wait_for_timeout(600)
                page.screenshot(path=str(shots / f"{key}_3_features.png"))
            page.click("#stage-main [data-go='4']")
            # stage 4
            page.wait_for_selector(".q-card", timeout=15000)
            check("research questions generated", page.locator(".q-card").count() >= 1,
                  f"{page.locator('.q-card').count()} questions")
            page.locator(".q-card").first.click()
            page.click("#stage-main [data-go='5']")
            # stage 5
            page.wait_for_selector("#hyp textarea", timeout=15000)
            page.click("[data-d='greater']")
            page.wait_for_selector("#hyp textarea", timeout=15000)
            h1 = page.input_value("#hyp textarea[data-k='Hypothesis (H1)']")
            check("hypothesis generated and editable", len(h1) > 20)
            page.fill("#hyp textarea[data-k='Predictions']", "Edited prediction for test.")
            page.click("#stage-main [data-go='6']")
            # stage 6
            page.click("#run")
            page.wait_for_selector(".card .stat", timeout=60000)
            page.wait_for_timeout(1500)
            n_plots = page.locator(".js-plotly-plot").count()
            check("result charts rendered", n_plots >= 3, f"{n_plots} plots")
            run_id = page.evaluate("JSON.parse(localStorage.getItem('nv3-state')).runId")
            api = json.load(urllib.request.urlopen(f"{base}/api/experiments/{run_id}/activity"))
            res = json.load(urllib.request.urlopen(f"{base}/api/experiments/{run_id}/results"))
            comps = [c["workflow"] for c in res["result"]["components"]]
            check("expected workflows ran", comps, ", ".join(comps))
            # p-values in the cards equal the API's
            labels = page.locator(".stat .k:text('p-value') + .v").all_inner_texts()
            api_p = [c["p_value_label"].replace("p ", "") for c in res["result"]["components"] if "p_value" in c]
            check("displayed p-values match the API", [l.strip() for l in labels] == api_p, f"{labels} vs {api_p}")
            # click a stimulus -> the 3D read-out shows that scene's value
            page.click(".stim-strip button[data-s='46']")
            page.wait_for_timeout(500)
            vals = page.locator("#viewer-host .vp .vval").all_inner_texts()
            want = [f"{g['values'][46]:+.3f}".replace("+-", "-") for g in api["groups"]]
            got = [v.split("\n")[0].strip() for v in vals]
            check("3D illumination read-out equals API activity for scene 46", got == want, f"{got} vs {want}")
            check("viewer shows one viewport per group", page.locator("#viewer-host .vp").count() == cfg["n"])
            check("stimulus image shows scene 46", "scene_046" in page.get_attribute(".stim-main img", "src"))
            if shots:
                page.wait_for_timeout(1200)
                page.screenshot(path=str(shots / f"{key}_6_results.png"))
                page.screenshot(path=str(shots / f"{key}_6_results_full.png"), full_page=False)
            page.click("#stage-main [data-go='7']")
            # stage 7
            page.wait_for_selector(".interp p", timeout=20000)
            check("interpretation shown", page.locator(".interp p").count() >= 1)
            with page.expect_download() as dl:
                page.click("#ex-md")
            path = dl.value.path()
            text = Path(path).read_text()
            check("markdown report downloaded with hypothesis and results",
                  "## Hypothesis" in text and "Edited prediction for test." in text and run_id in text)
            if shots:
                page.screenshot(path=str(shots / f"{key}_7_analyze.png"))
            page.click("#ex-save")
            page.wait_for_timeout(500)
            real_errors = [e for e in errors if "favicon" not in e]
            check("no console errors", not real_errors, "; ".join(real_errors[:3]))
            ctx.close()

        # mobile layout smoke check
        print("\nMobile layout")
        ctx = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2)
        page = ctx.new_page()
        page.goto(base + "/")
        page.wait_for_selector("#landing-stats b")
        page.click("#btn-begin")
        page.click(".choice[data-n='1']")
        overflow = page.evaluate("document.documentElement.scrollWidth > window.innerWidth + 1")
        check("no horizontal overflow on a 390px screen", not overflow)
        if shots:
            page.wait_for_timeout(800)
            page.screenshot(path=str(shots / "mobile_stage1.png"))
        ctx.close()
        browser.close()
    n_fail = sum(1 for ok, _ in results if not ok)
    print(f"\n{len(results) - n_fail}/{len(results)} browser checks passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--shots")
    a = ap.parse_args()
    sys.exit(run(a.base_url, a.shots))

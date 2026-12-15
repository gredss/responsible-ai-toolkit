"""Smoke-test the dashboard in a real browser (Chrome via Playwright).

Opens every tab, then runs tab 5 ("Coba judul sendiri") for each model size with word
replacement at Medium. Works on the deployed app or on a local `streamlit run`. Doubles as
the pre-defence warm-up: it wakes the inference Space and loads each model once, so the
first live demo is not the slow one.

    pip install playwright
    python tools/check_deployed_dashboard.py https://clickbait-id.streamlit.app [lite base large]
    python tools/check_deployed_dashboard.py http://localhost:8501

Set CHROME_PATH if Chrome is not in the default macOS location.
"""
import os
import re
import sys
import time

from playwright.sync_api import sync_playwright

CHROME = os.environ.get("CHROME_PATH", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
TAB5 = re.compile(r"5\. Coba judul")
RESULT = "Tebakan model (judul asli)"
ERRORS = ("Mesin inferensi belum merespons", "Batas pemakaian", "Model tidak bisa dimuat")
HEADLINE = "Wanita 108 Tahun Masih Bugar, Begini Rutinitasnya Biar Panjang Umur"


def log(*args):
    print(*args, flush=True)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    url = sys.argv[1].rstrip("/") + "/?embed=true"
    sizes = sys.argv[2:] or ["lite", "base", "large"]
    failures = 0

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME, headless=True)
        page = browser.new_page(viewport={"width": 1500, "height": 1600})
        page.goto(url, wait_until="domcontentloaded", timeout=90000)
        page.wait_for_timeout(8000)
        # Streamlit Cloud renders the app inside a nested frame; a local server does not.
        app = next((f for f in page.frames if "/~/+/" in f.url), page.main_frame)

        for i, tab in enumerate(app.get_by_role("tab").all()):
            tab.click()
            app.wait_for_timeout(1200)
            boxes = app.locator("[data-testid=stException]").count()
            log(f"tab {i}: {tab.inner_text()[:32]:34} exception boxes: {boxes}")
            failures += boxes

        for size in sizes:
            app.locator('[data-testid="stSidebar"] [data-testid="stSelectbox"]').first.click()
            app.get_by_role("option", name=re.compile(f"^{size}$")).click()
            app.wait_for_timeout(3000)
            app.get_by_role("tab", name=TAB5).click()
            app.wait_for_timeout(1000)
            # Word replacement level: second select box in the tab (Medium = 20 %).
            app.get_by_role("combobox", name=re.compile("Tingkat ganti kata")).click()
            app.get_by_role("option", name=re.compile("Medium")).click()
            box = app.get_by_role("textbox", name="Judul berita")
            box.fill(HEADLINE)
            box.press("Enter")
            app.wait_for_timeout(1000)
            app.get_by_role("button", name="Jalankan analisis").click()
            t0 = time.time()
            body = ""
            for _ in range(45):
                app.wait_for_timeout(2000)
                body = app.inner_text("body")
                if RESULT in body or any(e in body for e in ERRORS):
                    break
            lines = [x.strip() for x in body.splitlines() if x.strip()]
            err = [x for x in lines if x.startswith(ERRORS)]
            if err or RESULT not in lines:
                failures += 1
                log(f"{size:5} FAILED after {time.time() - t0:.0f}s: {(err or ['no result'])[0][:200]}")
                continue
            i = lines.index(RESULT)
            log(f"{size:5} OK {time.time() - t0:4.1f}s {lines[i:i + 4]} | words swapped: "
                f"{any('kata diganti sinonim' in x for x in lines)}")

        browser.close()
    log("RESULT:", "all good" if failures == 0 else f"{failures} problem(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

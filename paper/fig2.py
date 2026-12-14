"""Figure 2: the shared optimizer setup. A hand-authored SVG (fig2_setup.svg) rendered to PDF and PNG with a local
Chromium through Playwright; no network access. Playwright is optional: without it the script says so and exits.

The numbers in panel D are recomputed by extra_stats.py (key fig2_panel_d) from the MetaTool held-out files:
61 held-out items whose gold tool is FinanceTool or blockatlas, 23 correct with the one-line descriptions and 56
with ReAPO's set (35 fixed, 2 broken); held-out accuracy 58.6 -> 74.2. The two request probabilities quoted in the
panel (p(blockatlas) 0.66 and p(FinanceTool) 0.23 before; p(FinanceTool) 1.0 and p(blockatlas) about 1e-12 after)
are read from the same score files for that request's item.

  python paper/fig2.py [--channel chrome]
"""
import argparse
import sys

import common as K

W_PT, H_PT = 400, 300
WIDTH_IN = 5.5
SCALE = WIDTH_IN * 72 / W_PT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default=None, help="Playwright browser channel, e.g. chrome (default: bundled)")
    a = ap.parse_args()
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("SKIP: playwright is not installed; the SVG is paper/fig2_setup.svg")
        return 0
    svg = (K.HERE / "fig2_setup.svg").read_text(encoding="utf-8")
    w_in, h_in = WIDTH_IN, H_PT * SCALE / 72
    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>
      @page {{ size: {w_in}in {h_in}in; margin: 0 }}
      html, body {{ margin: 0; padding: 0; background: #fff }}
      svg {{ display: block; width: {w_in}in; height: {h_in}in }}
    </style></head><body>{svg}</body></html>"""
    K.FIGS.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(**({"channel": a.channel} if a.channel else {}))
        page = browser.new_page(viewport={"width": int(w_in * 96), "height": int(h_in * 96)}, device_scale_factor=4)
        page.set_content(html)
        page.pdf(path=str(K.FIGS / "fig2_setup.pdf"), width=f"{w_in}in", height=f"{h_in}in",
                 print_background=True, page_ranges="1")
        page.screenshot(path=str(K.FIGS / "fig2_setup.png"), full_page=True)
        browser.close()
    print("wrote", K.FIGS / "fig2_setup.pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())

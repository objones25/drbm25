"""Record the demo page's autoplay mode to a video file.

Serve the page first (``python3 -m http.server -d demo/site 8000``), then:

    uv run --with playwright python demo/scripts/record_video.py \
        --url 'http://localhost:8000/?autoplay=1' --out demo/video/drbm25_demo.webm

Playwright is not a project dependency; ``uv run --with playwright`` supplies it for this one command
(``uv run --with playwright python -m playwright install chromium`` once, to get the browser).
"""

import argparse
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

DONE_SELECTOR = 'body[data-autoplay="done"]'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True, help="the page's autoplay URL")
    parser.add_argument("--out", type=Path, required=True, help="output .webm file")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--timeout-s", type=float, default=180.0, help="how long to wait for autoplay to finish")
    ns = parser.parse_args()
    size = {"width": ns.width, "height": ns.height}
    ns.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch()
        context = browser.new_context(viewport=size, record_video_dir=tmp, record_video_size=size, color_scheme="dark")
        page = context.new_page()
        page.goto(ns.url)
        page.wait_for_selector(DONE_SELECTOR, state="attached", timeout=ns.timeout_s * 1000)
        video = page.video
        context.close()  # the video file is complete only after the context closes
        if video is None:
            raise RuntimeError("the browser context recorded no video")
        video.save_as(ns.out)
        browser.close()


if __name__ == "__main__":
    main()

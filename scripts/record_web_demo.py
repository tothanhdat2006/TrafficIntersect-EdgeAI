"""Record a continuous, subtitle-free demo on the 01 Operations view using the NPU recording."""

from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:8010/"
OUT_MP4 = Path("outputs/demo_web_operations.mp4")


def main() -> None:
    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, executable_path="/usr/bin/google-chrome")
            context = browser.new_context(
                viewport={"width": 1440, "height": 900},
                record_video_dir=str(tmp),
                record_video_size={"width": 1440, "height": 900},
            )
            page = context.new_page()
            page.goto(URL, wait_until="networkidle")
            page.wait_for_selector("#videoSelect option[value*='20250525']", state="attached", timeout=10000)

            opt_val = page.eval_on_selector(
                "#videoSelect",
                "sel => Array.from(sel.options).find(o => o.value.includes('20250525_video.mp4'))?.value || sel.options[1]?.value",
            )
            page.select_option("#videoSelect", opt_val)

            # Configure Replay with NPU recording + ID/class/speed labels, then switch to 01 Operations
            page.click("#replayInferBtn")
            page.wait_for_selector("#replayRecording option[value*='full14_20250525_video.jsonl']", state="attached", timeout=10000)

            rec_val = page.eval_on_selector(
                "#replayRecording",
                "sel => Array.from(sel.options).find(o => o.value.includes('full14_20250525_video.jsonl'))?.value",
            )
            if rec_val:
                page.select_option("#replayRecording", rec_val)

            if not page.is_checked("#replayLabels"):
                page.check("#replayLabels")

            page.wait_for_selector("#replayStart:not([disabled])", timeout=10000)
            page.click("#replayStart")
            page.wait_for_selector("#frameImg[src^='data:image']", state="visible", timeout=15000)

            # Switch to 01 Operations while NPU replay keeps running in #operationsPlayer
            page.click('[data-view="operations"]')
            page.evaluate("""() => {
                const el = document.getElementById('operationsPlayer') || document.getElementById('videoStage');
                const y = el.getBoundingClientRect().top + window.scrollY - 16;
                window.scrollTo({top: y, behavior: 'instant'});
            }""")

            # Let NPU replay run continuously on 01 Operations for 20 seconds
            time.sleep(20.0)

            video_path = page.video.path()
            context.close()
            browser.close()

        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(video_path),
                "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
                "-an", str(OUT_MP4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
        print(f"[OK] Recorded continuous NPU demo on 01 Operations -> {OUT_MP4} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()

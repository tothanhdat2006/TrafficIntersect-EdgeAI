"""Record a continuous, subtitle-free demo on 01 Operations showing active NPU conflicts."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:8010/"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="20250525_video.mp4", help="Substring to match in #videoSelect")
    parser.add_argument("--recording", default="full14_20250525_video.jsonl", help="Recording filename in #replayRecording")
    parser.add_argument("--seek-index", type=int, default=3740)
    parser.add_argument("--duration", type=float, default=45.0)
    parser.add_argument("--output", type=Path, default=Path("outputs/demo_web_operations_conflict.mp4"))
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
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
            page.wait_for_selector("#videoSelect option[value*='2025']", state="attached", timeout=15000)

            opt_val = page.eval_on_selector(
                "#videoSelect",
                """(sel, match) => Array.from(sel.options).find(o => o.value.includes(match))?.value || sel.options[1]?.value""",
                args.video,
            )
            page.select_option("#videoSelect", opt_val)
            page.click("#replayInferBtn")

            page.wait_for_function(
                """(rec) => {
                    const sel = document.getElementById('replayRecording');
                    if (!sel) return false;
                    return Array.from(sel.options).some(o => o.value.includes(rec));
                }""",
                arg=args.recording,
                timeout=15000,
            )
            page.select_option("#replayRecording", args.recording)

            if not page.is_checked("#replayLabels"):
                page.check("#replayLabels")

            page.wait_for_selector("#replayStart:not([disabled])", timeout=10000)
            page.click("#replayStart")
            page.wait_for_selector("#frameImg[src^='data:image']", state="visible", timeout=20000)

            # Seek right before the dense conflict cluster and wait for the seeked frame to arrive
            if args.seek_index > 0:
                page.evaluate(
                    """(idx) => {
                        const sc = document.getElementById('replayScrubber');
                        if (sc) {
                            sc.value = String(idx);
                            sc.dispatchEvent(new Event('change', { bubbles: true }));
                        }
                    }""",
                    args.seek_index,
                )
                page.wait_for_function(
                    """(target) => {
                        const pos = document.getElementById('framePosition')?.textContent || '';
                        const btn = document.getElementById('pauseBtn')?.textContent?.trim();
                        return pos.includes('#' + target) && btn === 'Tiếp tục';
                    }""",
                    arg=args.seek_index,
                    timeout=15000,
                )
                # Seek pauses replay; resume continuous playback
                page.click("#pauseBtn")
                page.wait_for_function(
                    "() => document.getElementById('pauseBtn')?.textContent?.trim() === 'Tạm dừng'",
                    timeout=10000,
                )

            # Switch to 01 Operations while NPU replay keeps running
            page.click('[data-view="operations"]')
            page.evaluate("""() => {
                const el = document.getElementById('operationsPlayer') || document.getElementById('videoStage');
                const y = el.getBoundingClientRect().top + window.scrollY - 16;
                window.scrollTo({top: y, behavior: 'instant'});
            }""")

            time.sleep(args.duration)

            video_path = page.video.path()
            context.close()
            browser.close()

        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(video_path),
                "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
                "-an", str(args.output),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        size_mb = args.output.stat().st_size / (1024 * 1024)
        print(f"[OK] Recorded conflict demo -> {args.output} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()

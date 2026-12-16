"""Record continuous, subtitle-free Operations demo(s) of TrafficIntersect Web UI."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

URL = "http://127.0.0.1:8010/"

MULTI_SEGMENTS = [
    ("20250120_video.mp4", "gpu3_FIDRT_20250120_video.jsonl", 12020, 45.0),
    ("FI/20250121_video-2.mp4", "gpu3_FI_20250121_video-2.jsonl", 3530, 45.0),
    ("TI/20250529_video-2.mp4", "gpu3_TI_20250529_video-2.jsonl", 2570, 45.0),
]


def play_segment(page: Page, video_substr: str, recording: str, seek_index: int, duration: float) -> None:
    # Scroll smoothly to top so the user sees NGUỒN VIDEO dropdown selection
    page.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})")
    time.sleep(0.8)

    opt_val = page.eval_on_selector(
        "#videoSelect",
        """(sel, match) => Array.from(sel.options).find(o => o.value.includes(match))?.value || sel.options[1]?.value""",
        video_substr,
    )
    page.select_option("#videoSelect", opt_val)
    time.sleep(0.5)

    page.click("#replayInferBtn")
    page.wait_for_function(
        """(rec) => {
            const sel = document.getElementById('replayRecording');
            return sel && Array.from(sel.options).some(o => o.value.includes(rec));
        }""",
        arg=recording,
        timeout=15000,
    )
    page.select_option("#replayRecording", recording)

    if not page.is_checked("#replayLabels"):
        page.check("#replayLabels")

    page.wait_for_selector("#replayStart:not([disabled])", timeout=10000)
    page.click("#replayStart")
    page.wait_for_selector("#frameImg[src^='data:image']", state="visible", timeout=20000)

    if seek_index > 0:
        page.evaluate(
            """(idx) => {
                const sc = document.getElementById('replayScrubber');
                if (sc) {
                    sc.value = String(idx);
                    sc.dispatchEvent(new Event('change', { bubbles: true }));
                }
            }""",
            seek_index,
        )
        page.wait_for_function(
            """(target) => {
                const pos = document.getElementById('framePosition')?.textContent || '';
                const btn = document.getElementById('pauseBtn')?.textContent?.trim();
                return pos.includes('#' + target) && btn === 'Tiếp tục';
            }""",
            arg=seek_index,
            timeout=20000,
        )
        page.click("#pauseBtn")
        page.wait_for_function(
            "() => document.getElementById('pauseBtn')?.textContent?.trim() === 'Tạm dừng'",
            timeout=10000,
        )

    page.click('[data-view="operations"]')
    page.evaluate("""() => {
        const el = document.getElementById('operationsPlayer') || document.getElementById('videoStage');
        const y = el.getBoundingClientRect().top + window.scrollY - 16;
        window.scrollTo({top: y, behavior: 'instant'});
    }""")
    time.sleep(duration)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--multi", action="store_true", help="Combine FIDRT + FI + TI segments into one video")
    parser.add_argument("--video", default="20250525_video.mp4", help="Substring to match in #videoSelect")
    parser.add_argument("--recording", default="full14_20250525_video.jsonl", help="Recording filename in #replayRecording")
    parser.add_argument("--seek-index", type=int, default=3740)
    parser.add_argument("--duration", type=float, default=45.0)
    parser.add_argument("--output", type=Path, default=Path("outputs/demo_web_3intersections_merged.mp4"))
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

            if args.multi:
                for vid, rec, seek_idx, dur in MULTI_SEGMENTS:
                    play_segment(page, vid, rec, seek_idx, dur)
            else:
                play_segment(page, args.video, args.recording, args.seek_index, args.duration)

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
        print(f"[OK] Recorded demo -> {args.output} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()

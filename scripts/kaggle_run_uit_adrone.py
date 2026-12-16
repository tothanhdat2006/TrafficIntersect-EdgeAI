"""Run trained YOLO26n (+ ConflictNet) bbox inference over the full UIT-ADrone dataset on Kaggle GPU."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def ensure_packages() -> None:
    for mod, pkg in (("ultralytics", "ultralytics"), ("huggingface_hub", "huggingface_hub>=1.0"), ("hf_xet", "hf-xet")):
        try:
            __import__(mod)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


def find_runtime_parts() -> tuple[Path, Path, Path]:
    """Locate best.pt, conflict_net.pt, gpu3_bbox_runner.py, and src/ anywhere under /kaggle/input."""
    inp = Path("/kaggle/input")
    best_pt = next(inp.rglob("best.pt"), None)
    cnet_pt = next(inp.rglob("conflict_net.pt"), None)
    runner = next(inp.rglob("gpu3_bbox_runner.py"), None)
    pipeline_py = next(inp.rglob("pipeline.py"), None)
    if not (best_pt and cnet_pt and runner and pipeline_py):
        tree = [str(p) for p in list(inp.rglob("*"))[:40]]
        raise FileNotFoundError(f"Missing runtime files in /kaggle/input; sample={tree}")
    # pipeline_py is .../src/core/pipeline.py -> src_dir is pipeline_py.parents[1]
    return best_pt, cnet_pt, runner, pipeline_py.parents[1]


def find_dataset_root() -> Path:
    inp = Path("/kaggle/input")
    tp1 = next((p for p in inp.rglob("test_part1") if p.is_dir()), None)
    if tp1 is not None:
        return tp1.parent
    for cand in sorted(inp.glob("*")):
        if "trafficintersect" not in cand.name.lower() and any(cand.rglob("*.jpg")):
            return cand
    raise FileNotFoundError("Could not find UIT-ADrone dataset in /kaggle/input")


def discover_frame_dirs(dataset_root: Path) -> list[tuple[Path, int]]:
    sources: list[tuple[Path, int]] = []
    for dirpath, _, filenames in os.walk(dataset_root):
        imgs = [f for f in filenames if Path(f).suffix.lower() in IMAGE_EXTS]
        if imgs:
            sources.append((Path(dirpath), len(imgs)))
    sources.sort(key=lambda x: x[0].as_posix())
    return sources


def resolve_hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None


def main() -> None:
    ensure_packages()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected on Kaggle; enable GPU accelerator.")

    num_gpus = torch.cuda.device_count()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[INFO] Detected {num_gpus}x GPU: {gpu_name}", flush=True)

    best_pt_src, cnet_pt_src, runner_src, src_dir_src = find_runtime_parts()
    dataset_root = find_dataset_root()
    work_code = Path("/kaggle/working/runtime")
    if work_code.exists():
        shutil.rmtree(work_code)
    (work_code / "scripts").mkdir(parents=True, exist_ok=True)
    (work_code / "models/yolo26n_fluid").mkdir(parents=True, exist_ok=True)
    (work_code / "models/conflict_net_kaggle/conflict_net_work").mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_dir_src, work_code / "src")
    for py in runner_src.parent.glob("*.py"):
        shutil.copy2(py, work_code / "scripts" / py.name)
    model_pt = work_code / "models/yolo26n_fluid/best.pt"
    cnet_pt = work_code / "models/conflict_net_kaggle/conflict_net_work/conflict_net.pt"
    shutil.copy2(best_pt_src, model_pt)
    shutil.copy2(cnet_pt_src, cnet_pt)
    runner = work_code / "scripts/gpu3_bbox_runner.py"

    out_dir = Path("/kaggle/working/outputs/uit_adrone")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path("/kaggle/working/logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    sources = discover_frame_dirs(dataset_root)
    print(f"[INFO] Discovered {len(sources)} UIT-ADrone frame directories ({sum(c for _, c in sources)} images)", flush=True)

    manifest_items = []
    for idx, (src_dir, count) in enumerate(sources):
        rel = src_dir.relative_to(dataset_root).as_posix()
        stem = rel.replace("/", "__")
        manifest_items.append({
            "index": idx,
            "rel": rel,
            "input_file_count": count,
            "src_dir": str(src_dir),
            "output_jsonl": str(out_dir / f"{stem}.jsonl"),
            "summary_path": str(out_dir / f"{stem}.summary.json"),
            "log_path": str(log_dir / f"{stem}.log"),
            "status": "queued",
        })

    manifest_path = out_dir / "uit_adrone_manifest.json"
    manifest_path.write_text(json.dumps({
        "phase": "uit_adrone",
        "gpu": gpu_name,
        "num_gpus": num_gpus,
        "total_sources": len(manifest_items),
        "total_images": sum(c for _, c in sources),
        "sources": manifest_items,
    }, indent=2))

    def run_one(item: dict, gpu_id: int) -> dict:
        out_jsonl = Path(item["output_jsonl"])
        if out_jsonl.is_file() and Path(item["summary_path"]).is_file():
            item["status"] = "done"
            return item
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["GPU3_DEVICE"] = "0"
        cmd = [
            sys.executable, "-u", str(runner),
            "--source", item["src_dir"],
            "--output-jsonl", item["output_jsonl"],
            "--model", str(model_pt),
            "--conflict-pt", str(cnet_pt),
            "--conflict-mode", "conflict_net",
            "--dataset-root", str(dataset_root),
            "--record-source", f"uit_adrone/{item['rel']}",
            "--source-uri", f"hf://buckets/bibocat/uit-adrone-yolo/{item['rel']}",
            "--backend-label", f"Kaggle-CUDA ({gpu_name}, YOLO26n + ConflictNet)",
            "--batch-size", "32",
        ]
        t0 = time.perf_counter()
        with open(item["log_path"], "w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, env=env, cwd=str(work_code), stdout=lf, stderr=subprocess.STDOUT)
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            tail = Path(item["log_path"]).read_text(errors="replace")[-1000:]
            raise RuntimeError(f"Failed {item['rel']} (rc={proc.returncode}):\n{tail}")
        summary = json.loads(Path(item["summary_path"]).read_text())
        item["status"] = "done"
        item["elapsed_s"] = round(dt, 2)
        item["wall_fps"] = round(summary.get("wall_fps", 0.0), 2)
        item["total_detections"] = summary.get("total_detections", 0)
        print(f"[DONE] ({item['index']+1}/{len(manifest_items)}) {item['rel']} | {summary['frames']} frames in {dt:.1f}s ({item['wall_fps']} FPS) | dets={item['total_detections']}", flush=True)
        return item

    # Spread across available GPUs (e.g., 2x T4 -> 2 workers).
    t_all = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, num_gpus)) as pool:
        futures = {pool.submit(run_one, item, i % num_gpus): item for i, item in enumerate(manifest_items)}
        for fut in as_completed(futures):
            fut.result()

    total_dt = time.perf_counter() - t_all
    manifest_path.write_text(json.dumps({
        "phase": "uit_adrone",
        "status": "done",
        "gpu": gpu_name,
        "num_gpus": num_gpus,
        "elapsed_s": round(total_dt, 2),
        "total_sources": len(manifest_items),
        "total_images": sum(c for _, c in sources),
        "sources": manifest_items,
    }, indent=2))
    print(f"[ALL DONE] {len(manifest_items)} sources in {total_dt:.1f}s", flush=True)

    token = resolve_hf_token()
    if token:
        from huggingface_hub import sync_bucket
        print("[HF] Syncing outputs to hf://buckets/bibocat/uit-adrone-yolo/bbox_outputs ...", flush=True)
        sync_bucket(str(out_dir), "hf://buckets/bibocat/uit-adrone-yolo/bbox_outputs", token=token)
        print("[HF] Sync complete.", flush=True)
    else:
        print("[WARN] HF_TOKEN not set; outputs remain in /kaggle/working/outputs/uit_adrone", flush=True)


if __name__ == "__main__":
    main()

"""Quantize, compile and profile the finetuned YOLO26n on Qualcomm AI Hub.

Needs `qai-hub configure --api_token ...` done beforehand. Nothing is trained
here: the heavy work (quantization, compilation, profiling) runs on AI Hub.

Stages (each stores its job id in models/yolo26n_fluid/aihub_jobs.json, so
re-running resumes instead of resubmitting):
  export    best.pt -> static ONNX (1,3,384,640), raw head, boxes and scores as two outputs
  quantize  W8A8 with calibration images from the training videos
  compile   float + quantized -> qnn_dlc for Arduino VENTUNO Q
  profile   latency on the real device, both variants
  check     run the quantized model on test images on device, compare with float
  fetch     download the two .dlc into models/yolo26n_fluid/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models" / "yolo26n_fluid"
LEDGER = OUT / "aihub_jobs.json"
IMG_H, IMG_W = 384, 640
DEVICE = "Arduino VENTUNO Q"
RUNTIME = "qnn_dlc"


def ledger() -> dict:
    return json.loads(LEDGER.read_text()) if LEDGER.exists() else {}


def save(key: str, value) -> None:
    d = ledger()
    d[key] = value
    LEDGER.write_text(json.dumps(d, indent=2))


def letterbox(path: Path) -> np.ndarray:
    """Same preprocessing as ultralytics rect inference at imgsz 640."""
    import cv2

    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    r = min(IMG_H / h, IMG_W / w)
    nh, nw = round(h * r), round(w * r)
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (IMG_H - nh) // 2, (IMG_W - nw) // 2
    canvas = np.full((IMG_H, IMG_W, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = img
    x = canvas[:, :, ::-1].transpose(2, 0, 1)
    return np.ascontiguousarray(x, dtype=np.float32)[None] / 255.0


def pick(folder: Path, n: int) -> list[Path]:
    files = sorted(folder.glob("*.jpg"))
    step = max(1, len(files) // n)
    return files[::step][:n]


def export() -> None:
    from ultralytics import YOLO

    YOLO(str(OUT / "best.pt")).export(
        format="onnx", imgsz=[IMG_H, IMG_W], opset=17, simplify=False,
        end2end=False, dynamic=False, batch=1, device="cpu")
    split_outputs(OUT / "best.onnx")


def split_outputs(path: Path) -> None:
    """Replace the final Concat(boxes px, scores 0-1) by two graph outputs.

    One int8 tensor holding both pixel coordinates (0-640) and probabilities
    (0-1) gets a single scale of ~2.5, which rounds every score to 0 (the W8A8
    model detected nothing). Separate outputs get separate scales.
    """
    import onnx

    m = onnx.load(str(path))
    last = m.graph.node[-1]
    assert last.op_type == "Concat" and last.output[0] == "output0", last.op_type
    boxes, scores = last.input
    m.graph.node.remove(last)
    del m.graph.output[:]
    for name, ch in ((boxes, 4), (scores, 8)):
        out = m.graph.output.add()
        out.name = name
        out.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
        for d in (1, ch, IMG_H // 8 * IMG_W // 8 + IMG_H // 16 * IMG_W // 16 + IMG_H // 32 * IMG_W // 32):
            out.type.tensor_type.shape.dim.add().dim_value = d
    onnx.checker.check_model(m)
    onnx.save(m, str(path))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["export", "quantize", "compile", "profile", "check", "fetch"])
    ap.add_argument("--calib", type=int, default=100)
    ap.add_argument("--act", type=int, choices=[8, 16], default=8,
                    help="activation bits: 8 = W8A8, 16 = W8A16")
    ap.add_argument("--images", default=str(ROOT / "data/yolo/fluid/images"))
    args = ap.parse_args()

    if args.stage == "export":
        return export()

    import qai_hub as hub

    dev = hub.get_devices(DEVICE)[0]
    onnx = str(OUT / "best.onnx")
    L = ledger()
    tag = f"w8a{args.act}"
    adt = hub.QuantizeDtype.INT8 if args.act == 8 else hub.QuantizeDtype.INT16

    if args.stage == "quantize":
        calib = [letterbox(p) for p in pick(Path(args.images) / "train", args.calib)]
        job = hub.submit_quantize_job(
            model=onnx, calibration_data={"images": calib},
            weights_dtype=hub.QuantizeDtype.INT8,
            activations_dtype=adt, name=f"yolo26n_fluid_{tag}")
        save(f"quantize_{tag}", job.job_id)
        print("quantize", job.job_id, job.url)
    elif args.stage == "compile":
        q = hub.get_job(L[f"quantize_{tag}"])
        q.wait()
        for key, model in (("compile_float", onnx), (f"compile_{tag}", q.get_target_model())):
            if key in L:
                continue
            job = hub.submit_compile_job(model=model, device=dev,
                                         options=f"--target_runtime {RUNTIME}",
                                         name=f"yolo26n_fluid_{key[8:]}",
                                         input_specs={"images": ((1, 3, IMG_H, IMG_W), "float32")}
                                         if key == "compile_float" else None)
            save(key, job.job_id)
            print(key, job.job_id, job.url)
    elif args.stage == "profile":
        for key in ("compile_float", f"compile_{tag}"):
            c = hub.get_job(L[key])
            c.wait()
            job = hub.submit_profile_job(model=c.get_target_model(), device=dev,
                                         name=f"profile_{key[8:]}")
            save(key.replace("compile", "profile"), job.job_id)
            print(key, job.job_id, job.url)
    elif args.stage == "check":
        test = pick(Path(args.images) / "val", 20)
        data = {"images": [letterbox(p) for p in test]}
        for key in ("compile_float", f"compile_{tag}"):
            c = hub.get_job(L[key])
            c.wait()
            job = hub.submit_inference_job(model=c.get_target_model(), device=dev,
                                           inputs=data, name=f"check_{key[8:]}")
            save(key.replace("compile", "check"), job.job_id)
            print(key, job.job_id, job.url)
    elif args.stage == "fetch":
        for key, name in (("compile_float", "yolo26n_fluid_float.dlc"),
                          (f"compile_{tag}", f"yolo26n_fluid_{tag}.dlc")):
            m = hub.get_job(L[key]).get_target_model()
            m.download(str(OUT / name))
            print("saved", OUT / name)


if __name__ == "__main__":
    main()

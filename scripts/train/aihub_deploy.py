"""Quantize, compile and profile the finetuned YOLO26n on Qualcomm AI Hub.

Needs `qai-hub configure --api_token ...` done beforehand. Nothing is trained
here: the heavy work (quantization, compilation, profiling) runs on AI Hub.

Stages (each stores its job id in models/yolo26n/aihub_jobs.json, so
re-running resumes instead of resubmitting):
  export    best.pt -> static ONNX (1,3,384,640), raw head, boxes and scores as two outputs
  quantize  W8A8 with calibration images from the training videos
  compile   float + quantized -> qnn_dlc for Arduino VENTUNO Q
  profile   latency on the real device, both variants
  check     run the quantized model on test images on device, compare with float
  fetch     download the two .dlc into models/yolo26n/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "models" / "yolo26n"
LEDGER = OUT / "aihub_jobs.json"
DEVICE = "Arduino VENTUNO Q"
RUNTIME = "qnn_dlc"


def ledger() -> dict:
    return json.loads(LEDGER.read_text()) if LEDGER.exists() else {}


def save(key: str, value) -> None:
    d = ledger()
    d[key] = value
    LEDGER.write_text(json.dumps(d, indent=2))


def letterbox(img_h: int, img_w: int, path: Path) -> np.ndarray:
    """Same preprocessing as ultralytics rect inference at imgsz 640."""
    import cv2

    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    r = min(img_h / h, img_w / w)
    nh, nw = round(h * r), round(w * r)
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (img_h - nh) // 2, (img_w - nw) // 2
    canvas = np.full((img_h, img_w, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = img
    x = canvas[:, :, ::-1].transpose(2, 0, 1)
    return np.ascontiguousarray(x, dtype=np.float32)[None] / 255.0


def pick(folder: Path, n: int) -> list[Path]:
    files = sorted(folder.glob("*.jpg"))
    step = max(1, len(files) // n)
    return files[::step][:n]


def compute_artifact_tags(
    img_h: int,
    img_w: int,
    act: int = 8,
    mixed_precision: bool = False,
    head_dtype: str = "int16",
    normalize_boxes: bool = False,
) -> tuple[str, str, str]:
    """Return ``(onnx_stem, float_tag, quant_tag)`` using ``<H>x<W>[_norm]_<tag>``."""
    res_tag = f"{img_h}x{img_w}"
    norm_suffix = "_norm" if normalize_boxes else ""
    onnx_stem = f"best_{res_tag}{norm_suffix}"
    float_tag = f"{res_tag}{norm_suffix}_float"
    if mixed_precision:
        quant_tag = f"{res_tag}{norm_suffix}_w8a8_mixed_{head_dtype}"
    else:
        quant_tag = f"{res_tag}{norm_suffix}_w8a{act}"
    return onnx_stem, float_tag, quant_tag


def find_box_head_tensors(path: Path, max_depth: int = 2) -> list[str]:
    """Collect the box output tensor and its immediate regression-head ancestors."""
    import onnx

    m = onnx.load(str(path))
    if not m.graph.output:
        return []
    # split_outputs puts boxes first (index 0) and scores second (index 1)
    boxes_name = m.graph.output[0].name
    producers = {out: node for node in m.graph.node for out in node.output}
    collected: list[str] = []
    seen: set[str] = set()
    frontier = [(boxes_name, 0)]
    # BFS on node.input
    while frontier:
        tname, depth = frontier.pop(0)
        if tname in seen:
            continue
        seen.add(tname)
        collected.append(tname)
        if depth >= max_depth:
            continue
        node = producers.get(tname)
        if node is None:
            continue
        for inp in node.input:
            if inp in producers:
                frontier.append((inp, depth + 1))
    return collected


def write_mixed_precision_overrides(onnx_path: Path, out_path: Path, head_dtype: str = "int16") -> Path:
    """Write AIMET/QNN quantization overrides keeping box-head tensors at INT16 or FP16."""
    bitwidth = 16
    dtype_label = "float" if head_dtype == "float16" else "int"
    tensors = find_box_head_tensors(onnx_path)
    overrides = {
        "version": "0.6.1",
        "activation_encodings": {
            name: [{"bitwidth": bitwidth, "dtype": dtype_label}] for name in tensors
        },
        "param_encodings": {},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(overrides, indent=2), encoding="utf-8")
    return out_path


def export_onnx(
    img_h: int,
    img_w: int,
    onnx_path: Path,
    normalize_boxes: bool = False,
) -> None:
    """Export ``best.pt`` to static ONNX and split boxes/scores without clobbering baseline."""
    import shutil
    from ultralytics import YOLO

    default_onnx = OUT / "best.onnx"
    backup_onnx = OUT / "best.onnx.bak"
    has_backup = False
    if onnx_path != default_onnx and default_onnx.is_file():
        shutil.copy2(default_onnx, backup_onnx)
        has_backup = True
    try:
        YOLO(str(OUT / "best.pt")).export(
            format="onnx", imgsz=[img_h, img_w], opset=17, simplify=False,
            end2end=False, dynamic=False, batch=1, device="cpu")
        if onnx_path != default_onnx:
            shutil.move(str(default_onnx), str(onnx_path))
    finally:
        if has_backup and backup_onnx.is_file():
            shutil.move(str(backup_onnx), str(default_onnx))
    split_outputs(img_h, img_w, onnx_path, normalize_boxes=normalize_boxes)


def split_outputs(
    img_h: int,
    img_w: int,
    path: Path,
    normalize_boxes: bool = False,
) -> None:
    """Replace the final Concat(boxes px, scores 0-1) by two graph outputs.

    One int8 tensor holding both pixel coordinates (0-640) and probabilities
    (0-1) gets a single scale of ~2.5, which rounds every score to 0 (the W8A8
    model detected nothing). Separate outputs get separate scales.
    When ``normalize_boxes=True``, divides ``boxes`` by ``[W, H, W, H]`` so
    coordinates lie in ``[0, 1]`` for better quantization dynamic range.
    """
    import onnx
    from onnx import helper, numpy_helper

    # 1. Load ONNX graph and remove the final Concat(boxes, scores) node
    m = onnx.load(str(path))
    last = m.graph.node[-1]
    assert last.op_type == "Concat" and last.output[0] == "output0", \
        f"Last node is {last.op_type}, not `Concat`"
    boxes, scores = last.input
    m.graph.node.remove(last)
    del m.graph.output[:]

    # 2. Optionally normalize boxes into [0, 1] by dividing by [W, H, W, H]
    boxes_out_name = boxes
    if normalize_boxes:
        scale_name = "box_norm_whwh"
        boxes_out_name = "boxes_norm"
        scale_arr = np.array([img_w, img_h, img_w, img_h], dtype=np.float32).reshape(1, 4, 1)
        m.graph.initializer.append(numpy_helper.from_array(scale_arr, name=scale_name))
        # Create new node for norm "boxes"/"scale_name", output the "boxes_out_name"
        m.graph.node.append(helper.make_node("Div", [boxes, scale_name], [boxes_out_name], name="NormalizeBoxes"))

    # 3. Expose boxes (4 ch) and scores (8 ch) as separate static graph outputs
    num_anchors = img_h // 8 * img_w // 8 + img_h // 16 * img_w // 16 + img_h // 32 * img_w // 32
    for name, ch in ((boxes_out_name, 4), (scores, 8)):
        out = m.graph.output.add()
        out.name = name
        out.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
        for d in (1, ch, num_anchors):
            out.type.tensor_type.shape.dim.add().dim_value = d

    # 4. Validate and save updated ONNX model
    onnx.checker.check_model(m)
    onnx.save(m, str(path))


def quantize_stage(
    hub,
    onnx_path: Path,
    img_h: int,
    img_w: int,
    images_dir: Path,
    calib_n: int,
    act_bits: int,
    tag: str,
    mixed_precision: bool = False,
    head_dtype: str = "int16",
) -> None:
    """Submit a quantization job (W8A8, W8A16, or mixed-precision box head)."""
    adt = hub.QuantizeDtype.INT8 if (mixed_precision or act_bits == 8) else hub.QuantizeDtype.INT16
    calib = [letterbox(img_h, img_w, p) for p in pick(images_dir / "train", calib_n)]
    quant_kwargs = {}
    if mixed_precision:
        overrides_path = write_mixed_precision_overrides(
            onnx_path, OUT / f"overrides_{tag}.json", head_dtype=head_dtype,
        )
        print(f"[mixed-precision] overrides -> {overrides_path}")
        quant_kwargs["options"] = f"--quantize_full_type w8a8 --quantization_overrides {overrides_path}"
    job = hub.submit_quantize_job(
        model=str(onnx_path),
        calibration_data={"images": calib},
        weights_dtype=hub.QuantizeDtype.INT8,
        activations_dtype=adt,
        name=f"yolo26n_fluid_{tag}",
        **quant_kwargs,
    )
    save(f"quantize_{tag}", job.job_id)
    print("quantize", job.job_id, job.url)


def compile_stage(
    hub,
    dev,
    L: dict,
    onnx_path: Path,
    img_h: int,
    img_w: int,
    compile_float_key: str,
    compile_quant_key: str,
    tag: str,
) -> None:
    """Compile float ONNX and quantized target model to QNN DLC."""
    q = hub.get_job(L[f"quantize_{tag}"])
    q.wait()
    for key, model in ((compile_float_key, str(onnx_path)), (compile_quant_key, q.get_target_model())):
        if key in L:
            continue
        job = hub.submit_compile_job(
            model=model,
            device=dev,
            options=f"--target_runtime {RUNTIME}",
            name=f"yolo26n_fluid_{key[8:]}",
            input_specs={"images": ((1, 3, img_h, img_w), "float32")}
            if key == compile_float_key else None,
        )
        save(key, job.job_id)
        print(key, job.job_id, job.url)


def profile_stage(hub, dev, L: dict, compile_float_key: str, compile_quant_key: str) -> None:
    """Submit latency profile jobs for both float and quantized DLCs."""
    for key in (compile_float_key, compile_quant_key):
        c = hub.get_job(L[key])
        c.wait()
        job = hub.submit_profile_job(
            model=c.get_target_model(),
            device=dev,
            name=f"profile_{key[8:]}",
        )
        save(key.replace("compile", "profile"), job.job_id)
        print(key, job.job_id, job.url)


def check_stage(
    hub,
    dev,
    L: dict,
    img_h: int,
    img_w: int,
    images_dir: Path,
    compile_float_key: str,
    compile_quant_key: str,
) -> None:
    """Run on-device inference checks on 20 validation images for both DLCs."""
    test = pick(images_dir / "val", 20)
    data = {"images": [letterbox(img_h, img_w, p) for p in test]}
    for key in (compile_float_key, compile_quant_key):
        c = hub.get_job(L[key])
        c.wait()
        job = hub.submit_inference_job(
            model=c.get_target_model(),
            device=dev,
            inputs=data,
            name=f"check_{key[8:]}",
        )
        save(key.replace("compile", "check"), job.job_id)
        print(key, job.job_id, job.url)


def fetch_stage(
    hub,
    L: dict,
    compile_float_key: str,
    compile_quant_key: str,
    float_tag: str,
    tag: str,
) -> None:
    """Download compiled float and quantized DLC files into models/yolo26n/."""
    for key, name in (
        (compile_float_key, f"yolo26n_fluid_{float_tag}.dlc"),
        (compile_quant_key, f"yolo26n_fluid_{tag}.dlc"),
    ):
        m = hub.get_job(L[key]).get_target_model()
        m.download(str(OUT / name))
        print("saved", OUT / name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["export", "quantize", "compile", "profile", "check", "fetch"])
    ap.add_argument("--calib", type=int, default=100)
    ap.add_argument("--act", type=int, choices=[8, 16], default=8,
                    help="activation bits: 8 = W8A8, 16 = W8A16")
    ap.add_argument("--images", default=str(ROOT / "data/yolo/fluid/images"))
    ap.add_argument("--imgsz", type=int, nargs=2, default=[384, 640], metavar=("H", "W"))
    ap.add_argument("--mixed-precision", action="store_true",
                    help="Quantize backbone to W8A8 and keep box regression head at --head-dtype")
    ap.add_argument("--head-dtype", choices=["int16", "float16"], default="int16",
                    help="Precision for box regression head when --mixed-precision is set")
    ap.add_argument("--normalize-boxes", action="store_true",
                    help="Divide box outputs by [W, H, W, H] to normalize coordinates into [0, 1]")
    args = ap.parse_args()

    img_h, img_w = int(args.imgsz[0]), int(args.imgsz[1])
    onnx_stem, float_tag, tag = compute_artifact_tags(
        img_h, img_w, args.act,
        mixed_precision=args.mixed_precision,
        head_dtype=args.head_dtype,
        normalize_boxes=args.normalize_boxes,
    )
    onnx_path = OUT / f"{onnx_stem}.onnx"

    if args.stage == "export":
        return export_onnx(img_h, img_w, onnx_path, normalize_boxes=args.normalize_boxes)

    import qai_hub as hub

    dev = hub.get_devices(DEVICE)[0]
    L = ledger()
    images_dir = Path(args.images)
    compile_float_key = f"compile_{float_tag}"
    compile_quant_key = f"compile_{tag}"

    dispatch = {
        "quantize": lambda: quantize_stage(
            hub, onnx_path, img_h, img_w, images_dir, args.calib,
            args.act, tag, args.mixed_precision, args.head_dtype,
        ),
        "compile": lambda: compile_stage(
            hub, dev, L, onnx_path, img_h, img_w, compile_float_key, compile_quant_key, tag,
        ),
        "profile": lambda: profile_stage(hub, dev, L, compile_float_key, compile_quant_key),
        "check": lambda: check_stage(
            hub, dev, L, img_h, img_w, images_dir, compile_float_key, compile_quant_key,
        ),
        "fetch": lambda: fetch_stage(hub, L, compile_float_key, compile_quant_key, float_tag, tag),
    }
    dispatch[args.stage]()


if __name__ == "__main__":
    main()

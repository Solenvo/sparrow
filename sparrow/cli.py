"""Symmetrical Dual-Syntax CLI for Sparrow (accepts both `--key val` and YOLO-style `key=val`).

Examples:
  sparrow doctor
  sparrow info --model sparrow
  sparrow predict model=sparrow source=image.jpg save=True
  sparrow train model=sparrow data=dataset.yaml epochs=30 batch=16
  sparrow val model=runs/train/exp/weights/best.pt data=dataset.yaml split=test protocol=all
  sparrow data split source=raw_dataset/ ratios=80,10,10
  sparrow data audit data=dataset.yaml
  sparrow export model=sparrow format=onnx
  sparrow optimize model=best.pt data=dataset.yaml device=cpu
  sparrow benchmark model=sparrow
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .ui import Style, supports_ansi, supports_unicode


def _input_size(value: str) -> int | tuple[int, int]:
    parts = value.lower().split("x")
    if len(parts) not in (1, 2) or not all(p.isdigit() and int(p) > 0 for p in parts):
        raise argparse.ArgumentTypeError("Use a side length or WIDTHxHEIGHT, e.g. 416 or 512x288")
    return int(parts[0]) if len(parts) == 1 else (int(parts[1]), int(parts[0]))


def _resume_arg(value: str) -> bool | str:
    if value.lower() in ("true", "yes", "1"):
        return True
    if value.lower() in ("false", "no", "0"):
        return False
    return value


def _normalize_argv(argv: list[str]) -> list[str]:
    """Translate YOLO-style `key=value` tokens into `--key value` flags seamlessly."""
    out: list[str] = []
    key_aliases = {
        "img": "imgsz",
        "size": "imgsz",
        "image": "source",
        "checkpoint": "model",
        "weights": "model",
        "conf_thres": "conf",
        "confidence": "conf",
        "iou_thres": "iou",
        "project": "output",
        "save_dir": "output",
        "save-dir": "output",
        "output_dir": "output",
        "output-dir": "output",
    }
    bool_flags = {
        "save",
        "save-json",
        "multiscale",
        "no-pretrained",
        "no-amp",
        "compile",
        "quiet",
        "dry-run",
        "jsonl",
        "no-open",
        "half",
        "int8",
        "dynamic",
        "no-simplify",
        "track",
        "persist",
        "release-check",
        "check-remote",
        "json",
        "agnostic-nms",
        "save-crop",
        "save-cutout",
        "json-masks",
        "npu",
        "no-masks",
        "numbers-only",
        "deep",
        "yolo-json",
    }

    for tok in argv:
        # A URL supplied after --source may have a query such as watch?v=...
        if "=" in tok and not tok.startswith("-") and tok.partition("=")[0].strip().replace("-", "_").isidentifier():
            k_raw, v_raw = tok.split("=", 1)
            k_clean = key_aliases.get(k_raw.strip().lower(), k_raw.strip().lower()).replace("_", "-")
            v_low = v_raw.strip().lower()
            if k_clean == "masks" and v_low in ("false", "0", "no"):
                out.append("--no-masks")
                continue
            if k_clean == "masks" and v_low in ("true", "1", "yes"):
                out.append("--masks")
                continue
            if k_clean == "pretrained" and v_low in ("false", "0", "no"):
                out.append("--no-pretrained")
                continue
            if k_clean == "pretrained" and v_low in ("true", "1", "yes"):
                continue
            if k_clean == "amp" and v_low in ("false", "0", "no"):
                out.append("--no-amp")
                continue
            if k_clean == "amp" and v_low in ("true", "1", "yes"):
                continue
            if k_clean == "simplify" and v_low in ("false", "0", "no"):
                out.append("--no-simplify")
                continue
            if k_clean == "simplify" and v_low in ("true", "1", "yes"):
                continue
            if k_clean == "save" and v_low in ("false", "0", "no"):
                out.append("--no-save")
                continue
            if k_clean in bool_flags:
                if v_low in ("true", "1", "yes"):
                    out.append(f"--{k_clean}")
                continue
            out.extend([f"--{k_clean}", v_raw])
        elif tok.startswith("--") and tok[2:] in key_aliases:
            out.append(f"--{key_aliases[tok[2:]]}")
        else:
            out.append(tok)
    return out


def _print_doctor(rep: dict) -> None:
    st = Style(supports_ansi())
    uni = supports_unicode()
    dot = "•" if uni else "|"
    rule = ("─" if uni else "-") * 74
    env = rep["environment"]
    print(st.dim(rule))
    print(st.bold("Sparrow System & Hardware Doctor"))
    print(st.dim(rule))
    print(f"  Sparrow             : {env['sparrow']}")
    if env.get("distribution_version") and env["distribution_version"] != env["sparrow"]:
        print(st.yellow(f"  Package metadata reports sparrow-vision {env['distribution_version']}. Check your Python environment."))
    print(f"  OS / Platform       : {env['os']} ({env['machine']}) {dot} Python {env['python']}")
    print(f"  PyTorch             : {env['torch']} {dot} Selected Device: {st.cyan(env['device'])}")
    if "gpu" in env:
        cap = f" (sm_{env['capability'][0]}{env['capability'][1]}, {env['vram_mib']} MiB)" if "capability" in env else ""
        print(f"  Accelerator         : {st.green(env['gpu'])}{cap}")
    print(f"  CPU                 : {env['cpu']} ({env['logical_cpus']} logical cores, ISA: {', '.join(env['cpu_isa']) or 'generic'})")
    print(f"  Compilers           : nvcc={rep['compilers']['nvcc'] or 'not found'} {dot} cxx={rep['compilers']['cxx'] or 'not found'}")
    opts = ", ".join(f"{k}={v or 'no'}" for k, v in rep["optional_packages"].items())
    print(f"  Optional Packages   : {opts}")
    print(f"  Active Engine Tier  : {st.green(rep['recommended_backend'])}")
    if "release_readiness" in rep:
        rr = rep["release_readiness"]
        loc_tag = st.green("READY") if rr["local_ready"] else st.yellow("INCOMPLETE")
        rem_tag = (
            "skipped (pass --check-remote)"
            if rr["remote_ready"] is None
            else (st.green("REACHABLE") if rr["remote_ready"] else st.yellow("UNPUBLISHED"))
        )
        print(f"  Release Audit       : pkg={rr['package_name']} {dot} local={loc_tag} {dot} remote={rem_tag}")
        for mk, mv in rr["models"].items():
            ok_s = "OK" if (mv["local_exists"] and mv["sha256_ok"] and mv["weights_only_safe"]) else "WARN"
            print(f"    - {mk:<16}: {ok_s} (sha256={mv['sha256_ok']}, weights_only={mv['weights_only_safe']})")
    print(st.dim(rule))


def main(argv: list[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    # Alias `eval` -> `val` for backwards compatibility
    if raw_args and raw_args[0] == "eval":
        raw_args[0] = "val"
    norm_args = _normalize_argv(raw_args)

    parser = argparse.ArgumentParser(
        prog="sparrow",
        description="Sparrow: Fast, Compact Object Detection & Instance Segmentation (Apache-2.0)",
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    subs = parser.add_subparsers(dest="command", required=True)

    # 1. doctor
    p_doc = subs.add_parser("doctor", help="Inspect OS, GPU/CPU capabilities, and active inference engine tier")
    p_doc.add_argument("--device", default="auto")
    p_doc.add_argument("--release-check", action="store_true", help="Audit SHA-256 sums, safe-load checkpoints, and packaging")
    p_doc.add_argument("--check-remote", action="store_true", help="Also probe remote GitHub/HuggingFace weight mirror URLs")
    p_doc.add_argument("--json", action="store_true")

    # 2. info
    p_info = subs.add_parser("info", help="Display model architecture, parameter counts, and official presets")
    p_info.add_argument("--model", default="sparrow")
    p_info.add_argument("--classes", type=int, default=None)
    p_info.add_argument("--task", choices=["detect", "segment"], default=None)
    p_info.add_argument("--no-pretrained", action="store_true")
    p_info.add_argument("--device", default="auto")

    # 3. predict & 3b. track
    def _add_infer_args(p: argparse.ArgumentParser, *, is_track: bool = False) -> None:
        p.add_argument("--model", default="sparrow")
        p.add_argument("--source", required=True, help="Image, directory, glob, video, URL, YouTube link (youtube extra), or webcam index")
        p.add_argument("--imgsz", type=_input_size, default=640, help="Side or WIDTHxHEIGHT, e.g. 640 or 640x384")
        p.add_argument("--max-det", type=int, default=100, help="Maximum detections per image or frame")
        p.add_argument("--masks", action=argparse.BooleanOptionalAction, default=None,
                       help="Use --no-masks to skip mask decoding and return boxes only")
        p.add_argument("--conf", type=float, default=None, help="Confidence threshold (0.38 for pretrained COCO-80, 0.25 custom)")
        p.add_argument("--iou", type=float, default=0.50)
        p.add_argument("--classes", default=None, help="Optional comma-separated class names or IDs (e.g. `person,car` or `0,2`)")
        p.add_argument("--agnostic-nms", action="store_true", help="Suppress overlapping boxes across different classes")
        p.add_argument("--mode", choices=["standard", "foveated", "sliced", "multiscale"], default="standard")
        p.add_argument("--slice-size", type=int, default=640, help="Tile size when `--mode sliced` is selected")
        p.add_argument("--overlap", type=float, default=0.20, help="Tile overlap fraction when `--mode sliced` is selected")
        p.add_argument("--vid-stride", type=int, default=1)
        p.add_argument("--max-frames", type=int, default=None)
        p.add_argument("--batch", type=int, default=1,
                       help="Frames per video batch. For photos, prefetch files and batch dynamic ONNX inputs (up to 32)")
        p.add_argument("--rect", choices=["auto", "true", "false"], default="auto")
        if is_track:
            p.set_defaults(track=True)
        else:
            p.add_argument("--track", action="store_true")
        p.add_argument("--persist", action="store_true")
        p.add_argument("--tracker-buffer", type=int, default=30)
        p.add_argument("--device", default="auto")
        p.add_argument("--backend", default="auto")
        p.add_argument("--output", default="runs/predict")
        p.add_argument("--save", action=argparse.BooleanOptionalAction, default=None,
                       help="Write annotated images or video (default unless using --jsonl or --save-cutout)")
        p.add_argument("--save-json", action="store_true", help="Save JSON per image or one JSONL record per video frame")
        p.add_argument("--jsonl", action="store_true", help="Write one JSON record per image or frame to stdout")
        p.add_argument("--json-masks", action="store_true", help="Include lossless COCO RLE masks in --jsonl or --save-json")
        p.add_argument("--save-crop", action="store_true", help="Save rectangular JPEGs under crops/ by class")
        p.add_argument("--save-cutout", action="store_true", help="Save transparent PNGs under cutouts/ by class")
        p.add_argument("--no-pretrained", action="store_true")
        p.add_argument("--quiet", action="store_true")

    p_pred = subs.add_parser("predict", help="Run inference on an image, folder, glob, URL, video, or webcam")
    _add_infer_args(p_pred, is_track=False)

    p_track = subs.add_parser("track", help="Run temporally tracked ByteTrack inference on video, webcam, or frames")
    _add_infer_args(p_track, is_track=True)

    p_learn = subs.add_parser("learn", help="Train a small detector in your browser on this computer")
    p_learn.add_argument("--port", type=int, default=8853)
    p_learn.add_argument("--no-open", action="store_true", help="Print the local address without opening it")
    p_learn.add_argument("--device", default="auto")
    p_learn.add_argument("--model", default="sparrow", help="Starting preset or local training weights")
    p_learn.add_argument("--example", type=Path, help="Local copy of the original raccoon dataset ZIP")

    # 4. train
    p_train = subs.add_parser(
        "train", help="Train or fine-tune a detector or instance segmentation model",
        usage="sparrow train --data DATA [options]",
        description="Train on YOLO, COCO, Pascal VOC or LabelMe data. Use sparrow learn for the local browser.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples
  sparrow train --data data.yaml --dry-run --audit deep
  sparrow train --data data.yaml --epochs 30 --batch 16 --output runs/parts
  sparrow train --data data.yaml --resume runs/parts/weights/last_state.pt
  sparrow train --data data.yaml --jsonl > events.jsonl""",
    )
    inputs = p_train.add_argument_group("Data and checkpoints")
    inputs.add_argument("--data", required=True, help="Dataset YAML, COCO JSON or folder")
    inputs.add_argument("--model", default="sparrow", help="Starting preset or .pt file (default sparrow)")
    inputs.add_argument("--task", default="auto", choices=["auto", "detect", "segment"],
                        help="Auto uses segmentation when the training split contains masks")
    inputs.add_argument("--output", default="runs/train/exp", help="Run folder (default runs/train/exp)")
    inputs.add_argument("--resume", nargs="?", const=True, default=False, type=_resume_arg, metavar="STATE",
                        help="Resume a full state file, or last_state.pt under the output folder")
    inputs.add_argument("--no-pretrained", action="store_true", help="Initialize a preset from scratch")
    inputs.add_argument("--teacher", help="Optional detection teacher preset or .pt file")

    schedule = p_train.add_argument_group("Training")
    schedule.add_argument("--epochs", type=int, help="Total target epochs (default 30, or saved target on resume)")
    schedule.add_argument("--imgsz", type=int, help="Input side length in pixels (default 640)")
    schedule.add_argument("--batch", type=int, help="Images per batch (default 16)")
    schedule.add_argument("--accumulate", type=int, help="Batches per optimizer update")
    schedule.add_argument("--lr", type=float, help="Peak learning rate (automatic by default)")
    schedule.add_argument("--weight-decay", type=float, default=0.02, help="AdamW decay (default 0.02)")
    schedule.add_argument("--warmup-epochs", type=float, help="Learning rate warmup length")
    schedule.add_argument("--mosaic", type=float, help="Mosaic probability from 0 to 1")
    schedule.add_argument("--close-mosaic", type=int, help="Final epochs with mosaic disabled")
    schedule.add_argument("--multiscale", action="store_true", default=None, help="Vary detection input size")
    schedule.add_argument("--seed", type=int, help="Random seed (default 42)")

    hardware = p_train.add_argument_group("Compute")
    hardware.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0 or mps")
    hardware.add_argument("--workers", type=int, help="Data loader workers (0 runs in the main process)")
    hardware.add_argument("--no-amp", action="store_false", dest="amp", default=None,
                          help="Disable automatic mixed precision")
    hardware.add_argument("--compile", action="store_true", help="Compile supported training operations")
    hardware.add_argument("--cache", default="auto", help="Image cache in RAM (auto, ram or false)")

    checks = p_train.add_argument_group("Checks and progress")
    checks.add_argument("--dry-run", action="store_true",
                        help="Check settings and data without fetching weights or starting a run")
    checks.add_argument("--audit", choices=("off", "quick", "deep"), default="quick",
                        help="Check labels (quick) or also compare train and validation photos (deep)")
    checks.add_argument("--previews", type=int, default=6, help="Photos in the local dataset report (0 for none)")
    checks.add_argument("--limit-train", type=int, help="Limit training to this many photos")
    checks.add_argument("--limit-val", type=int, help="Limit validation to this many photos")
    checks.add_argument("--val-every", type=int, help="Validate every N epochs and at the end")
    checks.add_argument("--quiet", action="store_true", help="Hide the terminal table")
    checks.add_argument("--jsonl", action="store_true", help="Write one JSON record per event to stdout")

    # 5. val
    p_val = subs.add_parser("val", help="Evaluate Sparrow under COCO, YOLO-style, and F1@0.5 protocols")
    p_val.add_argument("--model", default="sparrow")
    p_val.add_argument("--data", required=True)
    p_val.add_argument("--split", default="val", choices=["train", "val", "test"])
    p_val.add_argument("--imgsz", type=int, default=640)
    p_val.add_argument("--conf", type=float, default=0.001)
    p_val.add_argument("--iou", type=float, default=None)
    p_val.add_argument("--max-det", type=int, default=100)
    p_val.add_argument("--mode", choices=["standard", "foveated", "sliced", "multiscale"], default="standard")
    p_val.add_argument("--protocol", choices=["all", "coco", "yolo", "f1", "auto"], default="all")
    p_val.add_argument("--scorer", choices=["v1", "v2", "v3", "v4", "v5", "runtime"], default="v5")
    p_val.add_argument("--target-precision", type=float, help="Find a box confidence threshold on this split, e.g. 0.90")
    p_val.add_argument("--review", help="Save an offline .html review of missed and extra boxes")
    p_val.add_argument("--review-conf", type=float, help="Count matches at this confidence without truncating AP")
    p_val.add_argument("--previews", type=int, default=12, help="Photos embedded in the review (0 for none)")
    p_val.add_argument("--errors", help="Write a .jsonl file of missed and extra boxes by image")
    p_val.add_argument("--device", default="auto")
    p_val.add_argument("--backend", default="auto")
    p_val.add_argument("--limit", type=int, default=None)
    p_val.add_argument("--output", default=None)
    p_val.add_argument("--quiet", action="store_true")

    # 6. export
    p_exp = subs.add_parser(
        "export",
        help="Export Sparrow to ONNX (FP32/FP16/INT8 or pure-Conv NPU/WebGPU), OpenVINO, TensorRT, CoreML, Safetensors, fused PT, or TorchScript",
    )
    p_exp.add_argument("--model", default="sparrow")
    p_exp.add_argument(
        "--format",
        choices=[
            "onnx",
            "web",
            "onnx-tta",
            "onnx-npu",
            "npu",
            "openvino",
            "ov",
            "tensorrt",
            "engine",
            "trt",
            "coreml",
            "safetensors",
            "st",
            "deployed",
            "pt",
            "torchscript",
        ],
        default="onnx",
    )
    p_exp.add_argument("--imgsz", type=_input_size, default=640)
    p_exp.add_argument("--conf", type=float, help="Set the default prediction confidence in ONNX or web metadata")
    p_exp.add_argument("--verify", metavar="PHOTOS", help="Compare an ONNX export with the source on local photos")
    p_exp.add_argument("--report", metavar="DIR", help="New verification directory (default <model>.check)")
    p_exp.add_argument("--verify-data", metavar="YAML", help="Also evaluate a labeled validation split")
    p_exp.add_argument("--verify-split", choices=("val", "test"), help="Labeled split (default val)")
    p_exp.add_argument("--numbers-only", action="store_true", help="Skip the HTML report containing photos")
    p_exp.add_argument("--opset", type=int, default=17)
    p_exp.add_argument("--max-det", type=int, default=640)
    p_exp.add_argument("--half", action="store_true", help="Export FP16 weights/precision (ONNX, OpenVINO, TensorRT, CoreML)")
    p_exp.add_argument("--int8", action="store_true", help="Quantize exported ONNX / OpenVINO graph to INT8")
    p_exp.add_argument("--dynamic", action="store_true", help="Enable dynamic batch axis on exported graph")
    p_exp.add_argument("--tta", action="store_true", help="Export self-contained 2-view horizontal-flip ensemble ONNX graph")
    p_exp.add_argument("--npu", action="store_true", help="Use the dense ONNX or Core ML graph without GridSample or TopK")
    p_exp.add_argument("--masks", action=argparse.BooleanOptionalAction, default=None, help="Include mask outputs or use --no-masks for detection")
    p_exp.add_argument("--coreml-input", choices=("tensor", "image"), default="tensor", help="Use image for CVPixelBuffer input")
    p_exp.add_argument("--coreml-class", help="Keep one class by name in a dense Core ML detector (--npu --no-masks)")
    p_exp.add_argument("--onnx-class", help="Keep one class by name in a dense ONNX detector (--format onnx-npu --no-masks)")
    p_exp.add_argument("--no-simplify", action="store_true", help="Skip onnxslim graph simplification")
    p_exp.add_argument("--data", default=None, help="Optional dataset YAML or image folder for static INT8 calibration")
    p_exp.add_argument("--no-pretrained", action="store_true")
    p_exp.add_argument("--device", default="auto")
    p_exp.add_argument("--output", default=None)

    # 7. benchmark
    p_opt = subs.add_parser("optimize", help="Compare deployment settings on labeled validation photos")
    p_opt.add_argument("--model", default="sparrow")
    p_opt.add_argument("--data", required=True, help="Dataset with a labeled val split")
    p_opt.add_argument("--device", default="cpu")
    p_opt.add_argument("--sizes", default="320,416,640", help="Comma-separated input sizes divisible by 32")
    p_opt.add_argument("--backends", default="auto,onnx,dense",
                       help="Comma-separated auto, pytorch, onnx or dense. Append -fp16 for half precision.")
    p_opt.add_argument("--target-precision", type=float, default=.90, help="Minimum box precision at IoU 0.50")
    p_opt.add_argument("--max-latency", type=float, help="Maximum p95 milliseconds per prediction")
    p_opt.add_argument("--min-mask-ap", type=float, help="Minimum validation mask AP in points (requires pycocotools)")
    p_opt.add_argument("--limit", type=int, help="Use only the first N validation images")
    p_opt.add_argument("--warmup", type=int, default=5)
    p_opt.add_argument("--runs", type=int, default=30)
    p_opt.add_argument("--output", default="runs/optimize", help="Empty folder for exports and local reports")
    p_opt.add_argument("--quiet", action="store_true")

    p_bench = subs.add_parser("benchmark", help="Measure latency & FPS on the current hardware")
    p_bench.add_argument("--model", default="sparrow")
    p_bench.add_argument("--imgsz", type=_input_size, help="Side or WIDTHxHEIGHT. Defaults to the fixed input or 640.")
    p_bench.add_argument("--batch", type=int, default=1)
    p_bench.add_argument("--warmup", type=int, default=20)
    p_bench.add_argument("--runs", type=int, default=100)
    p_bench.add_argument("--device", default="auto")
    p_bench.add_argument("--backend", default="auto")
    p_bench.add_argument("--no-pretrained", action="store_true")

    # 8. data (split | audit)
    p_data = subs.add_parser("data", help="Dataset utilities: stratified splitting & quality auditing")
    data_subs = p_data.add_subparsers(dest="data_cmd", required=True)
    p_split = data_subs.add_parser("split", help="Deterministically split dataset into stratified train/val/test")
    p_split.add_argument("--source", required=True)
    p_split.add_argument("--output", default=None)
    p_split.add_argument("--ratios", default="80,10,10", help="Comma-separated train,val,test ratios")
    p_split.add_argument("--seed", type=int, default=2026)
    p_split.add_argument("--classes", default=None, help="Optional comma-separated whitelist of class names")
    p_split.add_argument(
        "--format",
        choices=["coco", "yolo", "both"],
        default="coco",
        help="Output split layout: `coco` (zero-copy Sparrow JSON), `yolo` (Ultralytics images+labels), or `both`",
    )

    p_audit = data_subs.add_parser("audit", help="Inspect class balance, empty-image %, tiny boxes, and aspect ratios")
    p_audit.add_argument("--data", required=True)
    p_audit.add_argument("--imgsz", type=int, default=640)
    p_audit.add_argument("--deep", action="store_true", help="Compare image pixels across all splits")
    p_audit.add_argument("--splits", help="Only inspect these splits, e.g. train,val")
    p_audit.add_argument("--output", "--report", help="Write an offline HTML report to this file")
    p_audit.add_argument("--previews", type=int, default=12, help="Embedded examples (0 for none)")

    p_score = data_subs.add_parser(
        "score-coco",
        help="Score external COCO/Ultralytics predictions.json against original COCO annotations with automatic ID alignment",
    )
    p_score.add_argument("--gt", required=True, help="Ground-truth COCO JSON (e.g. annotations/test.json) or dataset.yaml")
    p_score.add_argument("--preds", required=True, help="Path to predictions.json (e.g. from `yolo val ... save_json=True`)")
    p_score.add_argument("--split", default="test", choices=["train", "val", "test"])
    p_score.add_argument("--pred-yaml", default=None, help="Optional YOLO dataset YAML for class-name mapping")
    p_score.add_argument("--yolo-json", action="store_true", help="Score Ultralytics `save_json=True` prediction exports")
    p_score.add_argument(
        "--category-indexing",
        default="auto",
        choices=["auto", "1-based", "0-based", "coco91", "gt"],
        help="Producer category_id convention ('auto', '1-based', '0-based', 'coco91', or 'gt')",
    )
    p_score.add_argument(
        "--class-map",
        default=None,
        help="Optional JSON file or inline JSON mapping producer category_id -> GT category_id/name (or list of emitted IDs)",
    )
    p_score.add_argument("--max-det", type=int, default=100)
    p_score.add_argument("--output", default=None, help="Optional JSON file path to save evaluation summary")
    p_score.add_argument("--quiet", action="store_true")

    p_rf = data_subs.add_parser("roboflow", help="Download a Roboflow dataset (`roboflow://ws/proj/ver` or Universe URL)")
    p_rf.add_argument("--source", required=True, help="Roboflow spec (`roboflow://workspace/project/version`) or URL")
    p_rf.add_argument("--api-key", default=None, help="Roboflow API key (defaults to `ROBOFLOW_API_KEY` env var)")
    p_rf.add_argument("--format", default="yolov8", help="Roboflow export format (`yolov8`, `coco`, etc.)")
    p_rf.add_argument("--output", default=None, help="Destination directory")

    # 9. autolabel
    p_auto = subs.add_parser(
        "autolabel",
        help="Auto-label raw images using `sparrow-l` (or any Sparrow model) into a ready-to-train YOLO/COCO dataset",
    )
    p_auto.add_argument("--model", default="sparrow-l")
    p_auto.add_argument("--source", required=True, help="Directory of raw unlabeled images")
    p_auto.add_argument("--output", default="runs/autolabel")
    p_auto.add_argument("--conf", type=float, default=0.35)
    p_auto.add_argument("--iou", type=float, default=0.50)
    p_auto.add_argument("--imgsz", type=int, default=640)
    p_auto.add_argument("--mode", choices=["standard", "foveated", "sliced", "multiscale"], default="standard")
    p_auto.add_argument("--task", choices=["auto", "detect", "segment"], default="auto")
    p_auto.add_argument("--classes", default=None, help="Optional comma-separated class names to filter & remap")
    p_auto.add_argument("--format", choices=["yolo", "coco"], default="yolo")
    p_auto.add_argument("--ratios", default="80,10,10")
    p_auto.add_argument("--seed", type=int, default=2026)
    p_auto.add_argument("--no-pretrained", action="store_true")
    p_auto.add_argument("--device", default="auto")
    p_auto.add_argument("--quiet", action="store_true")

    # 10. serve
    p_serve = subs.add_parser("serve", help="Start a production HTTP inference server (`FastAPI` or zero-dep stdlib HTTP)")
    p_serve.add_argument("--model", default="sparrow")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--device", default="auto")
    p_serve.add_argument("--backend", default="auto")
    p_serve.add_argument("--no-pretrained", action="store_true")
    p_serve.add_argument("--quiet", action="store_true")

    args = parser.parse_args(norm_args)

    # Help and version queries should also work before the inference stack can import.
    from .api import Sparrow, _save_image_outputs
    from .backends import doctor_report
    from .datasets import audit_dataset, split_dataset
    from .evaluator import score_coco_predictions
    from .hub import verify_release_readiness
    from .results import prediction_filename
    from .trainer import run_training
    from .workflows import is_video_or_stream_source

    if args.command == "doctor":
        rep = doctor_report(device=args.device)
        if args.release_check or args.check_remote:
            rep["release_readiness"] = verify_release_readiness(check_remote=bool(args.check_remote))
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            _print_doctor(rep)
        if "release_readiness" in rep:
            rr = rep["release_readiness"]
            if not rr.get("local_ready", False):
                return 1
            if args.check_remote and not rr.get("remote_ready", False):
                return 1
        return 0

    if args.command == "info":
        sp = Sparrow(
            args.model,
            task=args.task,
            num_classes=args.classes,
            pretrained=not args.no_pretrained,
            device=args.device,
            quiet=True,
        )
        print(json.dumps(sp.info(), indent=2))
        return 0

    if args.command in ("predict", "track"):
        if args.batch < 1 or args.max_det < 1:
            parser.error("--batch and --max-det must be positive")
        if args.json_masks and not (args.jsonl or args.save_json):
            parser.error("--json-masks requires --jsonl or --save-json")
        if args.masks is False and (args.json_masks or args.save_cutout):
            parser.error("--no-masks cannot be combined with --json-masks or --save-cutout")
        quiet = args.quiet or args.jsonl
        sp = Sparrow(args.model, pretrained=not args.no_pretrained, device=args.device, backend=args.backend, quiet=quiet)
        if (args.json_masks or args.save_cutout) and sp.task != "segment":
            parser.error("Cutouts and JSON masks require a segmentation model")
        save = args.save if args.save is not None else not (args.jsonl or args.save_cutout)
        writing = save or args.save_json or args.save_crop or args.save_cutout
        out_p = Path(args.output)
        video = is_video_or_stream_source(args.source)
        file_output = writing and not video and out_p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
        save_dir = out_p.parent if file_output else out_p
        cls_filter = None
        if args.classes:
            cls_filter = [int(c) if c.isdigit() else c for c in map(str.strip, args.classes.split(",")) if c]
        results = sp.predict(
            args.source,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            max_det=args.max_det,
            masks=args.masks,
            classes=cls_filter,
            agnostic_nms=args.agnostic_nms,
            mode=args.mode,
            slice_size=args.slice_size,
            overlap=args.overlap,
            rect=args.rect if args.rect == "auto" else args.rect == "true",
            track=args.track,
            persist=args.persist,
            tracker_buffer=args.tracker_buffer,
            vid_stride=args.vid_stride,
            max_frames=args.max_frames,
            batch=args.batch,
            stream=not file_output,
            save=save and not file_output,
            save_crop=args.save_crop and not file_output,
            save_cutout=args.save_cutout and not file_output,
            save_json=args.save_json and not file_output,
            json_masks=args.json_masks and args.save_json and not file_output,
            save_dir=save_dir,
            quiet=quiet,
        )
        used_stems: set[str] = set()
        count = tot_d = 0
        for count, result in enumerate(results, start=1):
            tot_d += len(result)
            if file_output:
                assert isinstance(results, list)
                path = out_p if len(results) == 1 else save_dir / prediction_filename(result.path, count, used_stems)
                _save_image_outputs(
                    result, path, save, args.save_json, args.save_crop,
                    save_cutout=args.save_cutout, json_masks=args.json_masks,
                )
            if args.jsonl:
                print(result.to_json(indent=None, include_masks=args.json_masks), flush=True)
        if not quiet:
            dest = f" -> {save_dir}" if writing else ""
            kind = "video frame" if video else "image"
            print(f"Processed {count} {kind}(s), {tot_d} total detections{dest}")
        return 0

    if args.command == "learn":
        from ._learn import serve

        serve(args.port, args.model, args.device, args.example, not args.no_open)
        return 0

    if args.command == "train":
        def emit(event):
            print(json.dumps(event, allow_nan=False), flush=True)

        try:
            result = run_training(
                model_or_path=args.model,
                task=args.task,
                pretrained=not args.no_pretrained,
                device=args.device,
                data=args.data,
                output_dir=args.output,
                epochs=args.epochs,
                imgsz=args.imgsz,
                batch=args.batch,
                accumulate=args.accumulate,
                lr=args.lr,
                weight_decay=args.weight_decay,
                warmup_epochs=args.warmup_epochs,
                close_mosaic=args.close_mosaic,
                mosaic=args.mosaic,
                multiscale=args.multiscale,
                teacher=args.teacher,
                workers=args.workers,
                val_every=args.val_every,
                seed=args.seed,
                amp=args.amp,
                compile_model=args.compile,
                cache=args.cache,
                resume=args.resume,
                audit=args.audit,
                previews=args.previews,
                limit_train=args.limit_train,
                limit_val=args.limit_val,
                quiet=args.quiet or args.jsonl,
                dry_run=args.dry_run,
                on_event=emit if args.jsonl else None,
            )
            if args.dry_run and not (args.quiet or args.jsonl):
                print(f"{result['task']}  {result['device']}  {result['imgsz']}px  "
                      f"batch {result['batch']} x {result['accumulate']}  "
                      f"epochs {result['start_epoch']} to {result['epochs']}")
                n_classes = len(result["classes"])
                print(f"{result['train_images']:,} train  {result['val_images']:,} validation  "
                      f"{n_classes} {'class' if n_classes == 1 else 'classes'}")
                if result.get("splits"):
                    print("Label checks across the full splits")
                for split, info in result.get("splits", {}).items():
                    print(f"  {split}  {info['instances']:,} labels  {info['empty_images']:,} empty images")
                for issue, count in result.get("issues", {}).items():
                    print(f"  {issue.replace('_', ' ')}  {count:,}")
                for tip in result.get("recommendations", []):
                    print(tip)
                print(f"Planned output  {result['output_dir']}")
        except KeyboardInterrupt:
            if args.jsonl:
                emit({"event": "interrupted"})
            return 130
        except (ValueError, FileNotFoundError) as exc:
            if args.jsonl:
                emit({"event": "error", "message": str(exc)})
                return 2
            p_train.error(str(exc))
        return 0

    if args.command == "val":
        sp = Sparrow(args.model, device=args.device, backend=args.backend, quiet=args.quiet)
        sp.val(
            data=args.data,
            split=args.split,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            max_det=args.max_det,
            mode=args.mode,
            protocol=args.protocol,
            scorer=args.scorer,
            target_precision=args.target_precision,
            review=args.review,
            review_conf=args.review_conf,
            previews=args.previews,
            errors=args.errors,
            limit=args.limit,
            output=args.output,
            quiet=args.quiet,
        )
        return 0

    if args.command == "export":
        if args.verify and args.format not in ("onnx", "web", "onnx-npu", "onnx-tta", "npu"):
            raise ValueError("--verify supports ONNX exports")
        if args.verify_split and not args.verify_data:
            raise ValueError("--verify-split requires --verify-data")
        if args.verify and args.dynamic:
            raise ValueError("--verify requires a fixed-size ONNX export")
        if not args.verify and (args.verify_data or args.report or args.numbers_only):
            raise ValueError("--report, --verify-data and --numbers-only require --verify PHOTOS")
        exp_dev = args.device if args.format in ("tensorrt", "engine", "trt") else "cpu"
        sp = Sparrow(
            args.model, pretrained=not args.no_pretrained, device=exp_dev, quiet=True,
            backend="pytorch" if args.verify else "auto",
        )
        exported = sp.export(
            format=args.format,
            output=args.output,
            imgsz=args.imgsz,
            conf=args.conf,
            opset=args.opset,
            max_det=args.max_det,
            half=args.half,
            int8=args.int8,
            simplify=not args.no_simplify,
            dynamic=args.dynamic,
            npu=bool(getattr(args, "npu", False)),
            masks=args.masks,
            coreml_input=args.coreml_input,
            coreml_class=args.coreml_class,
            onnx_class=args.onnx_class,
            tta=bool(getattr(args, "tta", False)),
            data=args.data,
        )
        print(f"Exported {args.format.upper()} artifact -> {exported}")
        if args.verify:
            from .verification import verify_export

            report_dir = Path(args.report) if args.report else Path(exported).with_suffix(".check")
            result = verify_export(
                sp, exported, args.verify, output=report_dir, data=args.verify_data, split=args.verify_split or "val",
                device="cpu" if args.device == "auto" else args.device, previews=0 if args.numbers_only else 4,
            )
            print(json.dumps(result["counts"], indent=2))
            print(f"{result['backend']} · {result['input_wh']} · confidence {result['confidence']}")
            print(f"Local report -> {report_dir.resolve()}")
        return 0

    if args.command == "optimize":
        sp = Sparrow(args.model, device=args.device, quiet=True)
        result = sp.optimize(data=args.data, sizes=args.sizes, backends=args.backends,
                             target_precision=args.target_precision, max_latency=args.max_latency,
                             min_mask_ap=args.min_mask_ap, limit=args.limit, warmup=args.warmup,
                             runs=args.runs, output=args.output, quiet=args.quiet)
        if not args.quiet:
            best = result["recommendation"]
            if best:
                point = best["point"]
                print(f"{best['backend']} at {best['imgsz']} px, conf={point['conf']!r}  "
                      f"{point['precision']:.1%} precision  {point['recall']:.1%} recall  "
                      f"{best['p95_ms']:.2f} ms p95")
            else:
                print("No candidate met all targets.")
            print(result["report"])
        return 0

    if args.command == "benchmark":
        sp = Sparrow(
            args.model,
            pretrained=not args.no_pretrained,
            device=args.device,
            backend=args.backend,
            quiet=True,
        )
        res = sp.benchmark(imgsz=args.imgsz, batch=args.batch, warmup=args.warmup, runs=args.runs)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "data":
        if args.data_cmd == "split":
            parts = [float(x.strip()) for x in args.ratios.split(",")]
            if len(parts) == 2:
                parts.append(0.0)
            if len(parts) != 3:
                raise ValueError("--ratios must be 2 or 3 comma-separated numbers, e.g. 80,10,10")
            cls_list = [c.strip() for c in args.classes.split(",") if c.strip()] if args.classes else None
            yaml_p = split_dataset(
                args.source,
                output_dir=args.output,
                ratios=(parts[0], parts[1], parts[2]),
                seed=args.seed,
                classes=cls_list,
                format=args.format,
            )
            print(f"Created stratified dataset splits -> {yaml_p}")
            return 0
        if args.data_cmd == "audit":
            rep = audit_dataset(args.data, imgsz=args.imgsz, deep=args.deep, splits=args.splits,
                                output=args.output, previews=args.previews)
            print(json.dumps(rep, indent=2))
            return 0
        if args.data_cmd == "score-coco":
            parsed_cmap = None
            if args.class_map:
                cm_p = Path(args.class_map).expanduser()
                raw_cm_txt = cm_p.read_text(encoding="utf-8") if cm_p.is_file() else args.class_map
                parsed_cmap = json.loads(raw_cm_txt)
            rep = score_coco_predictions(
                args.gt,
                args.preds,
                split=args.split,
                pred_yaml=args.pred_yaml,
                yolo_json=bool(args.yolo_json),
                category_indexing=args.category_indexing,
                class_map=parsed_cmap,
                max_det=args.max_det,
                quiet=args.quiet,
            )
            if args.output:
                Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                Path(args.output).write_text(json.dumps(rep, indent=2), encoding="utf-8")
            elif args.quiet:
                print(json.dumps(rep, indent=2))
            return 0
        if args.data_cmd == "roboflow":
            yaml_p = Sparrow.download_roboflow(
                args.source,
                api_key=args.api_key,
                format=args.format,
                output_dir=args.output,
            )
            print(f"Downloaded Roboflow dataset -> {yaml_p}")
            return 0

    if args.command == "serve":
        from .server import run_server

        run_server(
            args.model,
            host=args.host,
            port=args.port,
            device=args.device,
            backend=args.backend,
            pretrained=not args.no_pretrained,
            quiet=args.quiet,
        )
        return 0

    if args.command == "autolabel":
        sp = Sparrow(args.model, pretrained=not args.no_pretrained, device=args.device, quiet=args.quiet)
        parts = [float(x.strip()) for x in args.ratios.split(",")]
        if len(parts) == 2:
            parts.append(0.0)
        if len(parts) != 3:
            raise ValueError("--ratios must be 2 or 3 comma-separated numbers, e.g. 80,10,10")
        cls_list = [c.strip() for c in args.classes.split(",") if c.strip()] if args.classes else None
        want_m = None if args.task == "auto" else (args.task == "segment")
        rep = sp.autolabel(
            source=args.source,
            output_dir=args.output,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            mode=args.mode,
            masks=want_m,
            classes=cls_list,
            format=args.format,
            ratios=(parts[0], parts[1], parts[2]),
            seed=args.seed,
            quiet=args.quiet,
        )
        print(json.dumps(rep, indent=2))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

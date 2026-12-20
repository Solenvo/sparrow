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
  sparrow benchmark model=sparrow
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .api import Sparrow, _save_image_outputs
from .backends import doctor_report
from .datasets import audit_dataset, split_dataset
from .evaluator import score_coco_predictions
from .hub import verify_release_readiness
from .results import prediction_filename
from .trainer import run_training
from .ui import Style, supports_ansi, supports_unicode
from .workflows import is_video_or_stream_source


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
        "npu",
        "no-masks",
        "numbers-only",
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
        p.add_argument("--imgsz", type=int, default=640)
        p.add_argument("--conf", type=float, default=None, help="Confidence threshold (0.38 for pretrained COCO-80, 0.25 custom)")
        p.add_argument("--iou", type=float, default=0.50)
        p.add_argument("--classes", default=None, help="Optional comma-separated class names or IDs (e.g. `person,car` or `0,2`)")
        p.add_argument("--agnostic-nms", action="store_true", help="Suppress overlapping boxes across different classes")
        p.add_argument("--mode", choices=["standard", "foveated", "sliced", "multiscale"], default="standard")
        p.add_argument("--slice-size", type=int, default=640, help="Tile size when `--mode sliced` is selected")
        p.add_argument("--overlap", type=float, default=0.20, help="Tile overlap fraction when `--mode sliced` is selected")
        p.add_argument("--vid-stride", type=int, default=1)
        p.add_argument("--max-frames", type=int, default=None)
        p.add_argument("--batch", type=int, default=1)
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
        p.add_argument("--save", action=argparse.BooleanOptionalAction, default=True, help="Write annotated images or video")
        p.add_argument("--save-json", action="store_true", help="Save JSON per image or one JSONL record per video frame")
        p.add_argument("--save-crop", action="store_true", help="Save rectangular JPEG crops. For transparent PNGs use result.crops(mask_cutout=True, save_dir=...) in Python.")
        p.add_argument("--no-pretrained", action="store_true")
        p.add_argument("--quiet", action="store_true")

    p_pred = subs.add_parser("predict", help="Run inference on an image, folder, glob, URL, video, or webcam")
    _add_infer_args(p_pred, is_track=False)

    p_track = subs.add_parser("track", help="Run temporally tracked ByteTrack inference on video, webcam, or frames")
    _add_infer_args(p_track, is_track=True)

    # 4. train
    p_train = subs.add_parser("train", help="Train or fine-tune Sparrow on COCO, YOLO, or Pascal VOC datasets")
    p_train.add_argument("--model", default="sparrow")
    p_train.add_argument("--data", required=True)
    p_train.add_argument("--task", default="auto", choices=["auto", "detect", "segment"])
    p_train.add_argument("--output", default="runs/train/exp")
    p_train.add_argument("--epochs", type=int, help="Total target epochs (default 30, or the saved target on resume)")
    p_train.add_argument("--imgsz", type=int, help="Training resolution (default 640)")
    p_train.add_argument("--batch", type=int, help="Images per batch (default 16)")
    p_train.add_argument("--accumulate", type=int)
    p_train.add_argument("--lr", type=float, default=None)
    p_train.add_argument("--weight-decay", type=float, default=0.02)
    p_train.add_argument("--warmup-epochs", type=float)
    p_train.add_argument("--close-mosaic", type=int, default=None)
    p_train.add_argument("--mosaic", type=float)
    p_train.add_argument("--multiscale", action="store_true", default=None)
    p_train.add_argument("--no-pretrained", action="store_true")
    p_train.add_argument("--teacher", default=None, help="Optional KD teacher preset (e.g. `sparrow-l`) or `.pt`")
    p_train.add_argument("--device", default="auto")
    p_train.add_argument("--workers", type=int, default=None)
    p_train.add_argument("--val-every", type=int)
    p_train.add_argument("--seed", type=int)
    p_train.add_argument("--no-amp", action="store_false", dest="amp", default=None)
    p_train.add_argument("--compile", action="store_true")
    p_train.add_argument("--cache", default="auto", help="Dataset RAM cache mode: `auto`, `ram`, or `false`")
    p_train.add_argument("--resume", nargs="?", const=True, default=False, type=_resume_arg, metavar="STATE",
                         help="Continue from --output/weights/last_state.pt or a full checkpoint path")
    p_train.add_argument("--limit-train", type=int, default=None)
    p_train.add_argument("--limit-val", type=int, default=None)
    p_train.add_argument("--quiet", action="store_true")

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
        sp = Sparrow(args.model, pretrained=not args.no_pretrained, device=args.device, backend=args.backend, quiet=args.quiet)
        out_p = Path(args.output)
        rect_val: bool | str = args.rect if args.rect == "auto" else (args.rect == "true")
        use_track = bool(getattr(args, "track", False)) or (args.command == "track")
        cls_filter: list[int | str] | None = None
        if getattr(args, "classes", None):
            cls_filter = [
                int(tok) if tok.isdigit() else tok
                for tok in (c.strip() for c in str(args.classes).split(","))
                if tok
            ]
        if is_video_or_stream_source(args.source):
            n_frames, tot_d = 0, 0
            for r in sp.predict(
                args.source,
                conf=args.conf,
                iou=args.iou,
                imgsz=args.imgsz,
                classes=cls_filter,
                agnostic_nms=bool(getattr(args, "agnostic_nms", False)),
                mode=args.mode,
                slice_size=int(getattr(args, "slice_size", 640)),
                overlap=float(getattr(args, "overlap", 0.20)),
                save=args.save,
                save_json=args.save_json,
                save_crop=bool(getattr(args, "save_crop", False)),
                save_dir=out_p,
                stream=True,
                vid_stride=args.vid_stride,
                max_frames=args.max_frames,
                batch=args.batch,
                rect=rect_val,
                track=use_track,
                persist=bool(getattr(args, "persist", False)),
                tracker_buffer=int(getattr(args, "tracker_buffer", 30)),
                quiet=args.quiet,
            ):
                n_frames += 1
                tot_d += len(r)
            if not args.quiet:
                dest = f" -> {out_p}" if args.save or args.save_json or args.save_crop else ""
                print(f"Processed {n_frames} video frame(s), {tot_d} total detections{dest}")
            return 0

        file_output = out_p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
        save_dir = out_p.parent if file_output else out_p
        results = sp.predict(
            args.source,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            classes=cls_filter,
            agnostic_nms=bool(getattr(args, "agnostic_nms", False)),
            mode=args.mode,
            slice_size=int(getattr(args, "slice_size", 640)),
            overlap=float(getattr(args, "overlap", 0.20)),
            rect=rect_val,
            track=use_track,
            persist=bool(getattr(args, "persist", False)),
            tracker_buffer=int(getattr(args, "tracker_buffer", 30)),
            stream=not file_output,
            save=args.save and not file_output,
            save_crop=args.save_crop and not file_output,
            save_json=args.save_json and not file_output,
            save_dir=save_dir,
            quiet=args.quiet,
        )
        used_stems: set[str] = set()
        count = tot_d = 0
        for count, result in enumerate(results, start=1):
            tot_d += len(result)
            if file_output:
                assert isinstance(results, list)
                path = out_p if len(results) == 1 else save_dir / prediction_filename(result.path, count, used_stems)
                _save_image_outputs(result, path, args.save, args.save_json, args.save_crop)
        if not args.quiet:
            dest = f" -> {save_dir}" if args.save or args.save_json or args.save_crop else ""
            print(f"Processed {count} image(s), {tot_d} total detections{dest}")
        return 0

    if args.command == "train":
        try:
            run_training(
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
                limit_train=args.limit_train,
                limit_val=args.limit_val,
                quiet=args.quiet,
            )
        except KeyboardInterrupt:
            return 130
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
            limit=args.limit,
            output=args.output,
            quiet=args.quiet,
        )
        return 0

    if args.command == "export":
        if args.verify and args.format not in ("onnx", "onnx-npu", "onnx-tta", "npu"):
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
            rep = audit_dataset(args.data, imgsz=args.imgsz)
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

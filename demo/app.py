"""Interactive Gradio Demo for Sparrow (`sparrow` 2.72M & `sparrow-l` 13.67M, 100% Apache-2.0).

Run locally:
    pip install gradio sparrow-vision
    python demo/app.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Any

import gradio as gr
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent.parent
if (_REPO_ROOT / "sparrow" / "__init__.py").is_file() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sparrow import Sparrow

_LOADED_MODELS: dict[str, Sparrow] = {}


def _get_model(preset: str) -> Sparrow:
    if preset not in _LOADED_MODELS:
        _LOADED_MODELS[preset] = Sparrow(preset, device="auto", quiet=True)
    return _LOADED_MODELS[preset]


def run_sparrow_demo(
    image: Image.Image | None,
    preset_label: str,
    mode: str,
    conf_thres: float,
    iou_thres: float,
    show_masks: bool,
) -> tuple[Image.Image | None, str, list[list[Any]]]:
    if image is None:
        return None, "Upload or select an example image to run Sparrow.", []

    preset = "sparrow-l" if "sparrow-l" in preset_label else ("sparrow-scratch" if "scratch" in preset_label else "sparrow")
    model = _get_model(preset)

    t0 = time.perf_counter()
    res = model.predict(
        image,
        conf=float(conf_thres),
        iou=float(iou_thres),
        mode=mode,
        masks=bool(show_masks),
        quiet=True,
    )[0]
    wall_ms = (time.perf_counter() - t0) * 1000.0
    rendered = res.plot(masks=bool(show_masks))

    rows = [
        [d["name"], f"{d['confidence']:.2f}", f"[{d['box']['x1']:.0f}, {d['box']['y1']:.0f}, {d['box']['x2']:.0f}, {d['box']['y2']:.0f}]"]
        for d in res.summary()
    ]
    badge = (
        f"**Model:** `{preset}` • **Harness / Backend:** `{res.speed['backend']}` • "
        f"**End-to-End Time:** `{wall_ms:.1f} ms` (`{res.speed['total_ms']:.1f} ms` in-repo engine harness) • "
        f"**Detections:** `{len(res)}`"
    )
    return rendered, badge, rows


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Sparrow Vision: Fast Apache-2.0 Detection & Segmentation") as demo:
        gr.Markdown(
            """
            # Sparrow Vision (`Apache-2.0`)
            **Zero-AGPL real-time instance segmentation & object detection.**
            Compare **`sparrow`** (`2.72M` params, `40.4%` Box / `34.9%` Mask AP) and **`sparrow-l`** (`13.67M` params, `45.9%` Box / `39.8%` Mask AP, 100% pure COCO-scratch).
            """
        )
        with gr.Row():
            with gr.Column(scale=5):
                in_img = gr.Image(type="pil", label="Input Image")
                with gr.Row():
                    preset_dd = gr.Dropdown(
                        choices=[
                            "sparrow (2.72M, Ultra-Fast Flagship)",
                            "sparrow-l (13.67M, High-Accuracy Scratch)",
                            "sparrow-scratch (2.79M, Pure Scratch Nano)",
                        ],
                        value="sparrow (2.72M, Ultra-Fast Flagship)",
                        label="Model Preset",
                    )
                    mode_dd = gr.Radio(
                        choices=["standard", "foveated", "sliced", "multiscale"],
                        value="standard",
                        label="Inference Mode",
                    )
                with gr.Row():
                    conf_sl = gr.Slider(0.05, 0.90, value=0.38, step=0.02, label="Confidence Threshold")
                    iou_sl = gr.Slider(0.20, 0.85, value=0.50, step=0.05, label="NMS IoU Threshold")
                    mask_cb = gr.Checkbox(value=True, label="Render Instance Masks (2px Contours)")
                run_btn = gr.Button("Run Sparrow", variant="primary")

            with gr.Column(scale=6):
                out_img = gr.Image(type="pil", label="Sparrow Predictions")
                stats_md = gr.Markdown()
                det_table = gr.Dataframe(
                    headers=["Class", "Confidence", "Box [x1, y1, x2, y2]"],
                    datatype=["str", "str", "str"],
                    label="Detected Instances",
                )

        for trigger in (run_btn.click, in_img.change, preset_dd.change, mode_dd.change, conf_sl.release, iou_sl.release, mask_cb.change):
            trigger(
                fn=run_sparrow_demo,
                inputs=[in_img, preset_dd, mode_dd, conf_sl, iou_sl, mask_cb],
                outputs=[out_img, stats_md, det_table],
            )

        ex_dir = Path(__file__).resolve().parent / "examples"
        ex_imgs = [
            str(ex_dir / nm)
            for nm in ("street_scene.jpg", "skatepark_action.jpg", "sparrow_table.jpg")
            if (ex_dir / nm).is_file()
        ]
        if ex_imgs:
            gr.Examples(
                examples=[[p] for p in ex_imgs],
                inputs=[in_img],
                label="Quick Examples (1-Click Test)",
            )
    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch()

# Sparrow for iPhone cameras

Use a video pixel buffer to find people in a frame. The camera models take an 8-bit image, apply normalization once and return boxes in input pixels. All models use the same Sparrow checkpoint.

## Export a model

From the repository root on this branch, use Python 3.12 on macOS or Linux.

```sh
python -m pip install -e '.[coreml]'
sparrow export --model sparrow --format coreml --coreml-input image \
  --imgsz 512 --no-masks --half --npu --coreml-class person \
  --output Person512.mlpackage
```

For the refined model, omit `--npu --coreml-class person`. For all eight combinations run `python apple/tools/export_models.py`. Add `--verify` on macOS to compare Core ML and PyTorch on four photographs. Use the same input dimensions and frame for each comparison.

| Model | Output | Postprocessing |
| --- | --- | --- |
| Person | `boxes [1,N,4]` and `scores [1,N,1]` | One score per location. Apply a confidence threshold and NMS. |
| Refined | `detections [1,K,6]` | Read x1, y1, x2, y2, score and class. Keep class 0 for people and apply NMS. |

Both paths omit mask outputs. The dense Person graph removes unused class projections, TopK and grid sampling. Refined keeps Sparrow’s edge and score refinement. The `npu` flag selects the graph. Core ML decides where each operation runs.

Square inputs are 416, 512 and 640. Wide512 is 512 × 288 for a landscape 16:9 camera. It preserves the scale of a player in a 512 × 512 letterboxed frame while processing 44% fewer pixels. Padding and context change, so measure both on the same game.

Feed the `images` input a BGRA pixel buffer at the chosen dimensions. Preserve aspect ratio, round the scaled width and height independently to the nearest even tie and center the image on RGB (114, 114, 114). Divide any odd padding with the extra pixel at the right or bottom. Boxes use a top-left origin. Subtract the padding, undo each axis scale and clip to the original frame.

## Reproduce the person evaluation

Install `pycocotools` and supply the official COCO val2017 images and instance annotations.

```sh
python apple/tools/evaluate_people.py --images /path/to/val2017 \
  --annotations /path/to/annotations/instances_val2017.json
```

This measures the FP32 source graphs, with person-only NMS at 0.65 IoU. Core ML conversion and camera preprocessing can change results. Small people on COCO are a useful check, but evaluating distant players and occlusions requires labeled game footage.

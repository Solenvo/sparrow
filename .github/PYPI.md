# Sparrow Vision

Detect objects, get a separate mask for each one and save transparent cutouts. Sparrow also supports video tracking, custom training and ONNX export. The Python library and official weights use the Apache 2.0 license.

[Try a photo in your browser](https://solenvo.github.io/sparrow/#inspection) · [GitHub](https://github.com/Solenvo/sparrow) · [Model weights](https://huggingface.co/AndreiBulzan/sparrow) · [Quickstart notebook](https://colab.research.google.com/github/Solenvo/sparrow/blob/main/notebooks/01_quickstart_and_modes.ipynb)

## Install

Requires Python 3.10 or later. The distribution is `sparrow-vision`. The Python module and command are both called `sparrow`.

```bash
python -m pip install sparrow-vision
sparrow doctor
```

## Save transparent PNGs

Run this beside a file called `photo.jpg`. Sparrow downloads and verifies the default model on first use.

```python
from sparrow import Sparrow

model = Sparrow("sparrow")
result = model("photo.jpg")[0]
for item in result.crops(mask_cutout=True, save_dir="cutouts"):
    print(item["name"], item["saved_path"])
```

The default model has 2.72 million parameters and recognizes 80 COCO classes. Use `Sparrow("sparrow-l")` for the larger model or `Sparrow("sparrow-scratch")` for the compact model trained without distillation. See the [model card](https://github.com/Solenvo/sparrow/blob/v1.0.0/MODEL_CARD.md) for accuracy, deployment settings and limitations.

## Optional packages

| Install | Adds |
| --- | --- |
| `python -m pip install "sparrow-vision[video]"` | Video capture, tracking inputs and saving annotated clips |
| `python -m pip install "sparrow-vision[coco]"` | Official COCO evaluation on supported platforms |
| `python -m pip install "sparrow-vision[export]"` | ONNX export and ONNX Runtime |
| `python -m pip install "sparrow-vision[openvino]"` | OpenVINO runtime on supported platforms |

[Train on your data](https://github.com/Solenvo/sparrow/blob/v1.0.0/CUSTOM_DATA.md) · [Deploy a model](https://github.com/Solenvo/sparrow/blob/v1.0.0/DEPLOYMENT.md) · [Report an issue](https://github.com/Solenvo/sparrow/issues)

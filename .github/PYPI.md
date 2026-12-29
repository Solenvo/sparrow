# Sparrow Vision

Detect objects, get a separate mask for each one and save transparent cutouts. Sparrow also supports video tracking, custom training and ONNX export. The Python library and official weights use the Apache 2.0 license.

[GitHub and browser demo](https://github.com/Solenvo/sparrow#readme) · [Checkpoints](https://github.com/Solenvo/sparrow#models) · [Quickstart notebook](https://github.com/Solenvo/sparrow/blob/main/notebooks/01_quickstart_and_modes.ipynb)

## Install

Requires Python 3.10 or later. The distribution is `sparrow-vision`. The Python module and command are both called `sparrow`.

```bash
python -m pip install -U sparrow-vision
sparrow doctor
```

## Save transparent PNGs

Run this beside a file called `photo.jpg`. Sparrow downloads and verifies the default model on first use.

```bash
sparrow predict --source photo.jpg --save-cutout --output review
```

Sparrow puts each object in `review/cutouts/`, grouped by class. To get the paths in Python, use `save_crops`.

```python
from sparrow import Sparrow

model = Sparrow("sparrow")
result = model("photo.jpg")[0]
for path in result.save_crops("cutouts", mask_cutout=True):
    print(path)
```

The default model has 2.72 million parameters and recognizes 80 COCO classes. Use `Sparrow("sparrow-l")` for the larger model or `Sparrow("sparrow-scratch")` for the compact model trained without distillation. See the [model card](https://github.com/Solenvo/sparrow/blob/main/MODEL_CARD.md) for accuracy, deployment settings and limitations.

## Load a model from Hugging Face

The [COCO model](https://huggingface.co/Solenvo/sparrow) returns boxes and masks. The [road damage detector](https://huggingface.co/Solenvo/sparrow-rdd2022) draws boxes around cracks and potholes.

```python
from sparrow import Sparrow

roads = Sparrow.from_pretrained("Solenvo/sparrow-rdd2022")
roads("road.jpg")[0].save("detections.jpg")
```

With FiftyOne installed, use `result.to_fiftyone()` to export detections. If a mask extends beyond its predicted box, Sparrow expands the exported box to keep the full outline.

## Train and resume

For a first run, open the local training page.

```bash
sparrow learn
```

Choose **Raccoons** and click **Start training**. Sparrow learns from 25 photos. Use the slider to see how its predictions change on ten other photos. You can also draw boxes on your own photos or [import a labeled dataset](https://github.com/Solenvo/sparrow/blob/main/CUSTOM_DATA.md#bring-your-own-labels).

For a larger dataset, check the training and validation splits from the terminal. The first command checks the data without starting training. The second prints the path to `results.html`, where you can follow loss and validation scores after each epoch.

```bash
sparrow train --data dataset.yaml --dry-run --audit deep
sparrow train --data dataset.yaml --epochs 30 --output runs/train/first
```

If you stop early, run `sparrow train --data dataset.yaml --output runs/train/first --resume`. Sparrow repeats the unfinished epoch. [Checkpoint guide](https://github.com/Solenvo/sparrow/blob/main/CUSTOM_DATA.md#training-progress-and-checkpoints) · [Try training in Colab](https://colab.research.google.com/github/Solenvo/sparrow/blob/main/notebooks/02_custom_dataset_finetuning.ipynb)

## Optional packages

| Install | Adds |
| --- | --- |
| `python -m pip install -U "sparrow-vision[video]"` | Video capture, tracking inputs and saving annotated clips |
| `python -m pip install -U "sparrow-vision[youtube]"` | Stream a public YouTube video for detection or tracking |
| `python -m pip install -U "sparrow-vision[coco]"` | Official COCO evaluation and mask AP during training on supported platforms |
| `python -m pip install -U "sparrow-vision[export]"` | ONNX export and ONNX Runtime |
| `python -m pip install -U "sparrow-vision[coreml]"` | [Core ML export for iPhone camera apps](https://github.com/Solenvo/sparrow/tree/main/apple#export-a-model) |
| `python -m pip install -U "sparrow-vision[openvino]"` | OpenVINO runtime on supported platforms |

[Train on your data](https://github.com/Solenvo/sparrow/blob/main/CUSTOM_DATA.md) · [Deploy a model](https://github.com/Solenvo/sparrow/blob/main/DEPLOYMENT.md) · [Report an issue](https://github.com/Solenvo/sparrow/issues)

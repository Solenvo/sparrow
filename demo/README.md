---
title: Sparrow Vision
emoji: 🐦
colorFrom: green
colorTo: blue
sdk: gradio
app_file: app.py
license: apache-2.0
short_description: Compare three Sparrow models on your own photos
---

# Sparrow Vision on Gradio

Select a sample photo or upload your own. Choose a model, adjust the confidence threshold and inspect each detection in the table. Try **Sliced** on a scene with small, distant objects.

| Preset | Parameters | Box AP | Mask AP |
| --- | ---: | ---: | ---: |
| `sparrow` | 2.72M | 40.37 | 34.86 |
| `sparrow-l` | 13.67M | 45.92 | 39.82 |
| `sparrow-scratch` | 2.79M | 38.32 | 32.73 |

These are COCO val2017 reference scores at 640 × 640, using PyTorch v5 for `sparrow` and v4 for the others. The app reports prediction time on the machine running Gradio. [Model card](https://github.com/Solenvo/sparrow/blob/main/MODEL_CARD.md)

A hosted Gradio Space processes uploads on its server. For photos that must stay on your device, use the [browser demo linked in the README](https://github.com/Solenvo/sparrow#readme) or [Sparrow Offline](https://github.com/Solenvo/sparrow/tree/main/offline).

## Run locally

From the root of the [Sparrow repository](https://github.com/Solenvo/sparrow), use Python 3.10 or later.

```bash
python -m pip install -e . gradio
python demo/app.py
```

Open the local address printed by Gradio. The first use of each preset downloads its weights.

## Host an optional Space

After `sparrow-vision` is available on PyPI, put the contents of `demo/` at the root of a Gradio Space. Include `app.py`, `requirements.txt`, this README and `examples/`. Host the checkpoints separately in the `AndreiBulzan/sparrow` model repository.

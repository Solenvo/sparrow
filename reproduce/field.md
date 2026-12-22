# How many examples does a new class need?

For a first experiment, label 25 varied photos and keep a separate test folder. In our raccoon example, moving from 10 to 25 photos made a larger difference than moving from 25 to 100. At 25 photos the detector still missed about one in four animals. Look at those misses before deciding what to photograph next.

[Compare predictions from all eight runs](https://sparrow.solenvo.com/docs/field/#predictions) on two additional wildlife photos.

To try a separate run with validation, see [Review a detector trained on 25 photos](#review-a-detector-trained-on-25-photos).

## From annotations to a phone

We used [Dat Tran’s raccoon dataset](https://github.com/datitran/raccoon_dataset/tree/93938849301895fb73909842ba04af9b602f677a). Its original split has 160 training photos and 40 test photos with 44 labeled animals. The annotations are boxes. This example trains a detector.

From the repository root, install the checkout with the training and export dependencies. Run one budget at a time in a fresh process.

```sh
python -m pip install -e '.[coco,export,video]'
curl -fL https://codeload.github.com/datitran/raccoon_dataset/zip/93938849301895fb73909842ba04af9b602f677a -o raccoon.zip
python -m reproduce.label_budget raccoon.zip 100 --seed 42
```

[The script](label_budget.py) converts the CSV boxes, selects training filenames in SHA-256 order and rejects byte duplicates of test photos. It starts each run from the pretrained Sparrow checkpoint. The first 10 photos also appear in the 25, 50 and 100 photo sets. Each run gets 1,000 image visits, 200 updates, a batch of five, 192 × 192 inputs and no mosaic. We used the final checkpoint and kept the test set out of the training loop.

| Training photos | Box AP | Animals missed out of 44 | Extra detections | Training seconds | Peak process MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 49.30 / 43.83 | 23 / 17 | 1 / 2 | 330 / 280 | 1,428 / 1,429 |
| 25 | 56.66 / 56.77 | 12 / 10 | 3 / 2 | 307 / 248 | 1,440 / 1,459 |
| 50 | 56.14 / 52.36 | 14 / 11 | 1 / 2 | 303 / 225 | 1,484 / 1,477 |
| 100 | 58.61 / 56.95 | 14 / 16 | 1 / 1 | 321 / 230 | 1,560 / 1,539 |

Each cell gives seed 42 followed by seed 2026. Box AP uses the PyTorch v5 COCO scorer at IoU 0.50 through 0.95. We also used PyTorch for the counts, with confidence 0.25, NMS IoU 0.50 and one match per label at IoU 0.50. We measured wall time on a Core i9-13900K in WSL with one CPU thread per run and other work in progress. Memory covers the whole training process. Each run writes `summary.json` and `test.json` in its own folder.

Both seeds gave higher AP with 25 photos than with 50. At a fixed update budget each photo in the larger set gets fewer visits. This small test cannot separate that effect from the choice of photos. It also lacks empty scenes, so it cannot tell you how often a backyard camera will trigger on an empty lawn.

### Check the model before installing it

The following commands use the source checkout. The test split is for reporting only. For a real deployment, tune the confidence threshold on separate validation data.

```sh
run=runs/labels/100-42
sparrow export --model "$run/fit/weights/last.pt" --format onnx-npu --no-masks --imgsz 192 \
  --output raccoon.onnx --verify "$run/test/images" --verify-data "$run/data.yaml" --verify-split test
```

Open `raccoon.check/index.html`. In the 100-photo run with seed 42, the source and Dense export agreed on 27 detections at confidence 0.25. Four appeared only in the source. With NMS IoU fixed at 0.50 for both, box AP was 57.80 for the source and 52.30 for the export. This comparison uses a different NMS setting from the training table.

- **Android** — Copy `raccoon.onnx` into `app/src/main/assets/`. In the [ONNX example](../android/README.md#one-photo), open `SparrowDetector.open(context, "raccoon.onnx")`. The name `raccoon` is embedded in the model.
- **iPhone** — With the `coreml` extra installed, run the command below and add the package to your Xcode target. Follow the [Swift example](../apple/README.md#custom-labels-and-masks).

```sh
sparrow export --model "$run/fit/weights/last.pt" --format coreml --coreml-input image \
  --npu --half --no-masks --imgsz 192 --output Raccoon.mlpackage
```

## Review a detector trained on 25 photos

This second experiment asks a different question. If you can tolerate a few misses but want to limit false alarms, which predictions should you keep?

Use the same archive and local installation as above. Pick a fresh output directory for each run. The [script](field_review.py) trains on CPU and saves its files locally.

```sh
python -m reproduce.field_review raccoon.zip --output runs/field-review
```

The script uses the same first 25 training photos as the earlier study. It draws 52 validation photos from outside the first 100, excluding eight repeated or visually related views. The original 40 test photos stay separate. Here we pick the best validation checkpoint, then choose a cutoff on validation for at least 90% box precision. The earlier table used the last checkpoint and a fixed cutoff.

1. Open `labels.html` to check the photos and boxes. During training, open `fit/results.html` for the curves and settings.
2. Open `review.html` and lower confidence on a missed animal. Watch the extra boxes across the entire validation set. Use **Reset** to return to the saved cutoff.
3. Check `test.html` for the result at that fixed cutoff. Every test photo contains a raccoon. This experiment cannot estimate how often a camera would trigger on empty scenes.
4. Open the [batch review app](../mobile/web/README.md#review-a-batch-of-photos) and choose `raccoon.onnx`. Include photos of other animals and empty backgrounds. Flag the mistakes for your next round of labeling.

Add `--previews 0` to leave photos out of the reports. The run folder still contains the extracted dataset and two JSONL files with image names. Keep the folder private.

On one CPU run with seed 42, Sparrow found 49 of 59 labeled animals on validation with no extra boxes. Lowering confidence from about 0.173 to 0.11 recovered one animal and added six extra boxes. We kept the original validation cutoff. On the 40 test photos that gave 35 matches, nine misses and two extra boxes. Matches require box IoU of at least 0.50.

To compare deployment options on your own hardware, try the six settings below. This uses the validation set. Keep the exported model and the corresponding cutoff together, since the dense model skips refinement and can need a different threshold.

```sh
sparrow optimize --model runs/field-review/fit/weights/best.pt --data runs/field-review/data.yaml --sizes 192,320 --backends pytorch,onnx,dense --target-precision 0.90 --output runs/field-review/compare
```

In `compare/index.html`, select a row for the full settings. At 192 pixels, the two ONNX exports both found 49 animals in our validation run. The faster dense export produced four extra boxes. The refined export produced none. On a time budget, add `--max-latency` in milliseconds and use a new output directory.

## Counting people in a public video

We marked ten crossings in two stretches of [OpenCV’s pedestrian sample](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi). The line runs from (336, 100) to (336, 380). One person crossing twice counts as two events. [The evaluation script](crossings.py) includes the frame labels and verifies the video checksum.

```sh
curl -fL https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi -o vtest.avi
sparrow export --model sparrow --format onnx-npu --imgsz 416 --output Sparrow416.onnx
python -m reproduce.crossings vtest.avi --model Sparrow416.onnx
python -m reproduce.crossings vtest.avi --model sparrow.onnx
```

Use the [1.1.0 refined ONNX file](https://github.com/Solenvo/sparrow/releases/download/v1.1.0/sparrow.onnx) for the second run. The first uses the corrected Dense exporter in this checkout.

| Scene | Model | Matched | Missed | Double counts | Other false events | All extras/min | ID changes / checks | Median / p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Busy, 13 s | Dense 416 | 7 | 0 | 1 | 1 | 9.23 | 0 / 3 | 81 / 108 ms |
| Busy, 13 s | Refined 640 | 7 | 0 | 0 | 0 | 0 | 0 / 5 | 288 / 370 ms |
| Quiet, 20 s | Dense 416 | 3 | 0 | 0 | 0 | 0 | Unavailable | 79 / 117 ms |
| Quiet, 20 s | Refined 640 | 3 | 0 | 0 | 0 | 0 | 0 / 3 | 276 / 358 ms |

We start tracking at frame 250. Frames 270–399 and 400–599 are scored at 10 fps. We match crossings once by direction and nearest time within five frames. Extra events near a reference crossing count as doubles. The per-minute rate includes doubles and extrapolates from short intervals. The busy 416 result came from two actual extra events.

ID checks compare two annotated foot positions around a crossing. Each needs exactly one nearby track within 24 pixels in both frames. A missing check says nothing about identity stability. This is a small example from one camera, with one label corrected during visual review after seeing predictions. It is unsuitable for estimating general tracking accuracy.

Times cover one decoded BGR frame through detection, tracking and counting on the same desktop CPU with one ONNX Runtime thread under load. Confidence 0.38, NMS IoU 0.50, person only, masks off. The difference includes both resolution and refinement. For sports framing, use the [separate person measurements](../apple/README.md#sports-scenes-on-core-ml). A correct crossing count can still hide a missed player.

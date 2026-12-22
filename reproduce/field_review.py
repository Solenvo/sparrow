"""Train on 25 raccoon photos, choose confidence on validation, then measure on test."""

import argparse
import hashlib
from pathlib import Path

from sparrow import Sparrow

from .label_budget import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Pinned raccoon dataset ZIP from reproduce/field.md")
    parser.add_argument("--weights", default="sparrow")
    parser.add_argument("--output", type=Path, default=Path("runs/field-review"))
    parser.add_argument("--previews", type=int, default=12)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(exist_ok=False, parents=True)
    data = prepare(args.archive, root, 160)
    photos = sorted((root / "train/images").glob("*.jpg"), key=lambda p: hashlib.sha256(p.name.encode()).digest())

    # Keep the first 25 from the original study. Draw validation from outside
    # all four training budgets, excluding repeated or visually related views.
    exclude = {52, 74, 83, 98, 122, 173, 177, 180}
    val = [p for p in photos[100:] if int(p.stem.split("-")[-1]) not in exclude]
    if len(val) != 52:
        raise ValueError("Check the dataset version. Expected 52 validation images.")
    for split, files in [("fit", photos[:25]), ("val", val)]:
        (root / f"{split}.txt").write_text("".join(f"train/images/{p.name}\n" for p in files))
    data.write_text("train: fit.txt\nval: val.txt\ntest: test/images\nnames: [raccoon]\n")
    Sparrow.audit_data(data, splits=("train", "val"), imgsz=192, deep=True, previews=args.previews,
                       output=root / "labels.html")

    model = Sparrow(args.weights, device="cpu", backend="pytorch")
    model.train(data=data, task="detect", output_dir=root / "fit", imgsz=192, epochs=40, batch=5,
                warmup_epochs=2, lr=0.0005, mosaic=0, close_mosaic=0, seed=42, workers=0,
                amp=False, val_every=10, previews=args.previews)
    settings = dict(data=data, imgsz=192, conf=0.05, iou=0.50, max_det=60,
                    scorer="runtime", protocol="coco", previews=args.previews)
    metrics = model.val(**settings, target_precision=0.90, output=root / "validation.json",
                        review=root / "review.html", errors=root / "errors.jsonl")
    point = metrics["confidence"]["overall"]
    if point is None:
        raise RuntimeError("The validation target was missed. Inspect review.html before opening test.")
    graph = model.export(format="web", imgsz=192, conf=point["conf"], output=root / "raccoon.onnx")
    exported = Sparrow(graph, device="cpu")
    check = exported.val(**settings, review_conf=point["conf"], output=root / "export.json")
    if any(check["operating_point"][k] != point[k] for k in ("tp", "fp", "fn")):
        print("Counts changed after export. Compare validation.json with export.json.")
    model.val(**settings, split="test", review_conf=point["conf"], output=root / "test.json",
              review=root / "test.html", errors=root / "test-errors.jsonl")


if __name__ == "__main__":
    main()

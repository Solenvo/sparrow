"""Restore the full COCO cache from existing local archives; no network access."""

import argparse
import hashlib
import json
import shutil
import time
import zipfile
from pathlib import Path


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def prepare(archives, cache, output):
    started = time.monotonic()
    manifest = {"phase": "preparing_data", "source": "Existing local COCO 2017 ZIP archives; no downloads",
                "cache": str(cache.resolve()), "splits": {}}
    cache.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    categories, split_ids = None, {}
    with zipfile.ZipFile(archives / "annotations_trainval2017.zip") as annotations:
        # Restore validation first so evaluation can start while training data is staged.
        for split, expected in (("val", 5000), ("train", 118287)):
            payload = annotations.read(f"annotations/instances_{split}2017.json")
            data = json.loads(payload)
            images = data["images"]
            ids = {item["id"] for item in images}
            cats = sorted(data["categories"], key=lambda item: item["id"])
            if len(images) != expected or len(ids) != expected or len(cats) != 80:
                raise ValueError(f"Unexpected COCO {split} image/category counts")
            if categories is not None and cats != categories:
                raise ValueError("Train and validation class mappings differ")
            categories, split_ids[split] = cats, ids
            if len(split_ids) == 2 and split_ids["train"] & split_ids["val"]:
                raise ValueError("Train/validation image overlap")
            annotation_path = output / f"instances_{split}.json"
            temporary = annotation_path.with_suffix(".tmp")
            temporary.write_bytes(payload)
            temporary.replace(annotation_path)
            record = {"images": expected, "annotations_sha256": hashlib.sha256(payload).hexdigest(),
                      "instances": len(data["annotations"]), "restored": 0, "verified": 0}
            manifest["splits"][split] = record
            del data, payload
            target = cache / f"{split}2017"
            target.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archives / f"{split}2017.zip") as archive:
                infos = []
                for image in images:
                    name = image["file_name"]
                    if Path(name).name != name:
                        raise ValueError("Expected COCO image basenames")
                    infos.append(archive.getinfo(f"{split}2017/{name}"))
                required = sum(info.file_size for info in infos if not (target / Path(info.filename).name).exists())
                if shutil.disk_usage(cache).free < required + (8 << 30):
                    raise OSError("Insufficient cache space with 8 GiB working headroom")
                # Sequential archive offsets avoid random reads from the Windows volume.
                for index, info in enumerate(sorted(infos, key=lambda item: item.header_offset), 1):
                    destination = target / Path(info.filename).name
                    # Reading validates the ZIP CRC, including previously cached images.
                    content = archive.read(info)
                    if not destination.exists() or destination.read_bytes() != content:
                        temporary = destination.with_suffix(".restoring")
                        temporary.write_bytes(content)
                        temporary.replace(destination)
                        record["restored"] += 1
                    record["verified"] = index
                    if index % 512 == 0 or index == expected:
                        manifest.update(active_split=split, seconds=time.monotonic() - started)
                        write(output / "preparation.json", manifest)
                        print(f"{split}: {index}/{expected} CRC-verified images", flush=True)
            record["ready"] = True
            write(output / "preparation.json", manifest)
            # Evaluation needs only val; the YAML still records the eventual full training split.
            config = "\n".join(f"{name}:\n  annotations: {output.resolve()}/instances_{name}.json\n"
                               f"  images: {cache.resolve()}/{name}2017" for name in ("train", "val")) + "\n"
            (output / "dataset.yaml").write_text(config)
    manifest.update(phase="ready", active_split=None, seconds=time.monotonic() - started,
                    disjoint_train_validation=True)
    write(output / "preparation.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--archives", type=Path, default=Path("data/coco"))
    parser.add_argument("--cache", type=Path, default=Path("/tmp/sparrow-coco-full"))
    parser.add_argument("--output", type=Path, default=Path("data/coco-full"))
    args = parser.parse_args()
    try:
        result = prepare(args.archives, args.cache, args.output)
        print(json.dumps(result), flush=True)
    except Exception as error:
        write(args.output / "preparation-error.json", {"phase": "failed", "error": repr(error)})
        raise


if __name__ == "__main__":
    main()

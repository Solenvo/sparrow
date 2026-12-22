"""Small, private box datasets for the local Sparrow lesson."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import math
import shutil
import tempfile
import urllib.request
from collections import defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZIP_STORED, ZipFile

from PIL import Image, ImageOps

from .utils import default_cache_dir

_URL = "https://codeload.github.com/datitran/raccoon_dataset/zip/93938849301895fb73909842ba04af9b602f677a"
_DIGEST = "19cebde6312da2ad9a0f9af00cf6a97a72c594824ded5114e9f706a23a8daf36"
MAX_BYTES = 64 * 1024**2
MAX_IMAGES = 100


def example_path(source=None):
    if source:
        return Path(source)
    return default_cache_dir("learn") / "raccoons.zip"


def raccoons(source=None, *, review=False):
    path = example_path(source)
    if not path.is_file() and not source:
        with urllib.request.urlopen(_URL, timeout=30) as response:
            data = response.read(MAX_BYTES + 1)
        if hashlib.sha256(data).hexdigest() != _DIGEST:
            raise ValueError("The example download was incomplete or changed. Please try again.")
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            out.write(data)
        Path(out.name).replace(path)
    if path.stat().st_size > MAX_BYTES or hashlib.sha256(path.read_bytes()).hexdigest() != _DIGEST:
        raise ValueError("Use the original datitran/raccoon_dataset ZIP linked in reproduce/field.md.")
    with ZipFile(path) as archive:
        index = next(f for f in archive.namelist() if f.endswith("/data/train_labels.csv"))
        prefix = index[:-len("data/train_labels.csv")]
        groups = defaultdict(list)
        for row in csv.DictReader(io.StringIO(archive.read(index).decode())):
            w, h = int(row["width"]), int(row["height"])
            x, y, r, b = [int(row[k]) for k in ("xmin", "ymin", "xmax", "ymax")]
            groups[row["filename"]].append([0, (x+r)/(2*w), (y+b)/(2*h), (r-x)/w, (b-y)/h])
        # Follow the field study split, taking only the first ten validation
        # images. Never train on validation or draw examples from the test set.
        names = sorted(groups, key=lambda n: hashlib.sha256(n.encode()).digest())
        if review:
            # Unlabeled inputs for the next batch. Never send the CSV boxes.
            return [archive.read(prefix + "images/" + n) for n in names[25:37]]
        repeated = {52, 74, 83, 98, 122, 173, 177, 180}
        checks = [n for n in names[100:] if int(Path(n).stem.split("-")[-1]) not in repeated][:10]
        checks[0], checks[1] = checks[1], checks[0]  # Start the gallery with a landscape photo.
        return ["raccoon"], [
            ("val" if n in checks else "train", archive.read(prefix + "images/" + n), groups[n])
            for n in names[:25] + checks
        ]


def _key(filename):
    # Read a fixed structure only. Never resolve a path from another user's YAML.
    parts = PurePosixPath(filename).parts
    for i in range(len(parts) - 2):
        split, kind = parts[i:i+2]
        if split in ("images", "labels"):
            kind, split = split, kind
        if kind not in ("images", "labels"):
            continue
        if split == "test":
            return None
        if split in ("train", "val", "valid", "validation"):
            stem = PurePosixPath(*parts[i+2:]).with_suffix("").as_posix()
            return kind, ("train" if split == "train" else "val", stem)


def _contents(archive):
    files = [i for i in archive.infolist() if not i.is_dir() and "__MACOSX" not in i.filename]
    if len(files) > 1000 or sum(i.file_size for i in files) > MAX_BYTES:
        raise ValueError("Choose a small ZIP, up to 64 MB unpacked. For larger sets, use sparrow train.")
    if len({i.filename for i in files}) != len(files):
        raise ValueError("The ZIP has duplicate filenames. Export it again.")
    return files


def from_zip(data):
    import yaml

    with ZipFile(io.BytesIO(data)) as archive:
        files = _contents(archive)
        if any(i.filename == "project.json" for i in files):
            raise ValueError("For a new dataset, choose Export → Train with Sparrow in PreAnnotate. "
                             "Return a project backup through Label more photos in the original run.")
        configs = [i for i in files if Path(i.filename).name in ("data.yaml", "dataset.yaml", "data.yml")]
        if len(configs) != 1 or configs[0].file_size > 16384:
            raise ValueError("Include one small data.yaml with a names list in the ZIP.")
        config = yaml.safe_load(archive.read(configs[0]))
        names = config.get("names") if isinstance(config, dict) else None
        if isinstance(names, dict):
            names = [names.get(i, names.get(str(i))) for i in range(len(names))]
        images, labels = {}, {}
        for file in files:
            entry = _key(file.filename)
            if not entry:
                continue
            kind, key = entry
            ext = Path(file.filename).suffix.lower()
            if kind == "images" and ext in (".jpg", ".jpeg", ".png", ".webp"):
                target = images
            elif kind == "labels" and ext == ".txt":
                target = labels
            else:
                raise ValueError("Use JPG, PNG or WebP images and matching YOLO .txt labels.")
            if key in target:
                raise ValueError("Each image and label needs a unique name within its split.")
            target[key] = file
        if not images or set(images) != set(labels):
            raise ValueError("Use train/images, train/labels, val/images and val/labels. "
                             "Every photo needs a matching .txt file, empty for a background photo.")
        if len(images) > MAX_IMAGES:
            raise ValueError("Choose at most 100 training and check photos.")
        if {s for s, _ in images} != {"train", "val"}:
            raise ValueError("Include separate train and val (or valid) subsets with images and labels. "
                             "For CVAT, export the project with both subsets and include images.")
        rows = []
        for key in sorted(images):
            if labels[key].file_size > 16384:
                raise ValueError("Use at most 100 boxes per photo.")
            lines = archive.read(labels[key]).decode("utf-8-sig").splitlines()
            boxes = [line.split() for line in lines if line.strip()]
            rows.append((key[0], archive.read(images[key]), boxes))
        return names, rows


def decode_photo(value):
    return base64.b64decode(value, validate=True)


def open_photo(blob):
    with Image.open(io.BytesIO(blob), formats=["JPEG", "PNG", "WEBP"]) as image:
        if image.width * image.height > 20000000 or min(image.size) < 8:
            raise ValueError("Choose a photo between 8 pixels per side and 20 megapixels.")
        return ImageOps.exif_transpose(image).convert("RGB")


def _labels(boxes, num_classes):
    if not isinstance(boxes, list) or len(boxes) > 100:
        raise ValueError("Use at most 100 boxes per photo.")
    clean = []
    for row in boxes:
        if not isinstance(row, list) or len(row) != 5:
            raise ValueError("Use YOLO box labels (class, center x, center y, width, height). "
                             "Use sparrow train for segmentation.")
        c, x, y, w, h = map(float, row)
        if (not all(math.isfinite(v) for v in (c, x, y, w, h)) or not c.is_integer()
                or not 0 <= c < num_classes or not 0 < min(w, h) or max(w, h) > 1
                or min(x-w/2, y-h/2, 1-x-w/2, 1-y-h/2) < -1e-5):
            raise ValueError("Check class IDs and make sure all boxes fit inside their images.")
        clean.append([int(c), x, y, w, h])
    return clean


def _jpeg(image):
    image.thumbnail((1280, 1280))
    image.info.clear()
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _write_pair(root, split, i, jpeg, boxes):
    for kind in ("images", "labels"):
        (root / split / kind).mkdir(parents=True, exist_ok=True)
    stem = f"photo-{i:03d}"
    (root / split / "images" / (stem + ".jpg")).write_bytes(jpeg)
    (root / split / "labels" / (stem + ".txt")).write_text(
        "".join(" ".join(map(str, box)) + "\n" for box in boxes), encoding="ascii")
    return dict(file=stem + ".jpg", boxes=boxes)


def write_dataset(root, names, samples):
    if not isinstance(names, list) or not 1 <= len(names) <= 80 or not all(
        isinstance(n, str) and n.isprintable() and 1 <= len(n.strip()) <= 60 for n in names
    ):
        raise ValueError("Use 1 to 80 short, readable class names.")
    names = [n.strip() for n in names]
    if len(set(names)) != len(names):
        raise ValueError("Use a different name for each class.")
    if not 3 <= len(samples) <= MAX_IMAGES:
        raise ValueError("Choose 3 to 100 photos, with at least two for training and one for checking.")
    root.mkdir(parents=True, exist_ok=True)
    config = {"train": "train/images", "val": "val/images", "names": names}
    (root / "data.yaml").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    photos = {"train": [], "val": []}
    seen = set()
    for i, (split, blob, labels) in enumerate(samples):
        if split not in photos:
            raise ValueError("Each photo must be for training or checking.")
        boxes = _labels(labels, len(names))
        image = open_photo(blob)
        fingerprint = (image.size, hashlib.sha256(image.tobytes()).digest())
        if fingerprint in seen:
            raise ValueError("A photo appears twice. Remove the duplicate so the check stays independent.")
        seen.add(fingerprint)
        photos[split].append(_write_pair(root, split, i, _jpeg(image), boxes))
    if len(photos["train"]) < 2 or not photos["val"]:
        raise ValueError("Set aside at least one check photo and keep at least two for training.")
    train_ids, val_ids = ({box[0] for p in group for box in p["boxes"]} for group in photos.values())
    if not train_ids or not val_ids or val_ids - train_ids:
        raise ValueError("Draw boxes in both sets. Each class used for checking needs a training example.")
    return dict(names=names, **photos)


def dataset_zip(root):
    buf = io.BytesIO()
    with ZipFile(buf, "w", compression=ZIP_STORED) as archive:
        for pattern in ("data.yaml", "*/images/*.jpg", "*/labels/*.txt"):
            for path in sorted(root.glob(pattern)):
                archive.write(path, path.relative_to(root))
    return buf.getvalue()


def review_project(root, dataset, blobs, predict):
    """Write a PreAnnotate v1 backup. Only new photos and pending boxes leave the lesson."""
    import numpy as np

    names = dataset["names"]
    if len(set(n.lower() for n in names)) != len(names):
        raise ValueError("PreAnnotate needs class names that differ by more than capitalization.")
    remaining = MAX_IMAGES - len(dataset["train"]) - len(dataset["val"])
    if not 1 <= len(blobs) <= remaining:
        raise ValueError(f"Choose between 1 and {remaining} new photos for this run.")

    # Compare small RGB copies too. A photo selected again in the browser can
    # have a different JPEG encoding from its copy in the lesson.
    def thumbnail(image):
        return np.asarray(image.resize((48, 48), Image.Resampling.BOX), dtype=np.int16)

    seen = [thumbnail(open_photo(p.read_bytes())) for p in root.glob("*/images/*.jpg")]
    buf = io.BytesIO()
    frames, issued = [], {}
    with ZipFile(buf, "w", compression=ZIP_STORED) as archive:
        for i, blob in enumerate(blobs, 1):
            image = open_photo(blob)
            jpeg = _jpeg(image)
            image = open_photo(jpeg)
            thumb = thumbnail(image)
            if any(np.abs(thumb - prior).mean() < 1 for prior in seen):
                raise ValueError(f"Photo {i} looks like a repeat. Choose new scenes for training.")
            seen.append(thumb)
            filename = f"review-{i:03d}.jpg"
            marks = []
            for prediction in predict(image):
                label, x, y, w, h = prediction["box"]
                points = [[max(0, x-w/2), max(0, y-h/2)], [min(1, x+w/2), min(1, y+h/2)]]
                marks.append(dict(label=names[label], points=points, score=prediction["score"], pending=True))
            frames.append(dict(name=filename, width=image.width, height=image.height, checked=False, marks=marks))
            issued[hashlib.sha256(jpeg).digest()] = image.size
            archive.writestr("images/" + filename, jpeg)
        project = dict(version=1, name="Sparrow review", classes=names, frames=frames)
        archive.writestr("project.json", json.dumps(project, allow_nan=False, ensure_ascii=False))
    if buf.tell() > MAX_BYTES:
        raise ValueError("The project exceeds 64 MB. Try a smaller batch.")
    return buf.getvalue(), issued, sum(len(f["marks"]) for f in frames)


def reviewed_photos(body, dataset, issued):
    """Read only explicitly reviewed photos issued for this dataset, never a new split."""
    rows = []
    seen = set()
    names = dataset["names"]
    with ZipFile(io.BytesIO(body)) as archive:
        files = {f.filename: f for f in _contents(archive)}
        manifest = files.get("project.json")
        if not manifest or manifest.file_size > 2 * 1024**2:
            raise ValueError("Choose Export → Project backup in PreAnnotate, then open that ZIP here.")
        doc = json.loads(archive.read(manifest))
        if not isinstance(doc, dict) or doc.get("version") != 1 or not isinstance(doc.get("frames"), list):
            raise ValueError("Use a PreAnnotate project backup with box labels.")
        if doc.get("classes") != names:
            raise ValueError("Keep the original classes in this project. For new classes, start a new dataset.")
        if len(doc["frames"]) > MAX_IMAGES:
            raise ValueError("Use a project with at most 100 photos.")
        for frame in doc["frames"]:
            if frame["checked"] is not True:
                continue
            if not isinstance(frame["marks"], list) or len(frame["marks"]) > 100:
                raise ValueError("Use at most 100 boxes per photo.")
            image = files.get("images/" + frame["name"])
            if not image:
                raise ValueError("The project backup is missing a reviewed photo.")
            jpeg = archive.read(image)
            key = hashlib.sha256(jpeg).digest()
            if issued.get(key) != (frame["width"], frame["height"]) or key in seen:
                raise ValueError("Choose a backup with new photos from this run only, each included once.")
            seen.add(key)
            boxes = []
            for mark in frame["marks"]:
                if not isinstance(mark, dict) or mark.get("pending", False) is not False:
                    raise ValueError("Accept or dismiss every suggestion on a reviewed photo.")
                if mark["label"] not in names or len(mark["points"]) != 2 or "contours" in mark:
                    raise ValueError("Use boxes and the original class names in this project.")
                (x, y), (r, b) = mark["points"]
                boxes.append([names.index(mark["label"]), (x+r)/2, (y+b)/2, abs(r-x), abs(b-y)])
            rows.append((jpeg, _labels(boxes, len(names))))
    if not rows:
        raise ValueError("Mark at least one photo reviewed in PreAnnotate, then export a new project backup.")
    if len(dataset["train"]) + len(dataset["val"]) + len(rows) > MAX_IMAGES:
        raise ValueError("The combined set exceeds 100 photos. Add a smaller batch.")
    return rows, len(doc["frames"]) - len(rows)


def extend_dataset(root, original, dataset, rows):
    """Build a new workspace without resampling the original training or check photos."""
    root.mkdir(parents=True)
    shutil.copyfile(original / "data.yaml", root / "data.yaml")
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            shutil.copytree(original / split / kind, root / split / kind)
    train = list(dataset["train"])
    for jpeg, boxes in rows:
        train.append(_write_pair(root, "train", len(train) + len(dataset["val"]), jpeg, boxes))
    if sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) > MAX_BYTES:
        raise ValueError("The combined set exceeds 64 MB. Add a smaller batch.")
    return dict(dataset, train=train)

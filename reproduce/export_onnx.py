"""Build standalone release graphs from the staged, verified checkpoints."""

import hashlib
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import onnx

from examples.onnx_standalone import StandaloneSparrowOnnx
from sparrow import Sparrow


def build(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    variants = {
        "sparrow": {},
        "sparrow-fp16": {"half": True},
        "sparrow-dense": {"npu": True},
        "sparrow-person": {"npu": True, "masks": False, "onnx_class": "person"},
        "sparrow-tta": {"tta": True},
        "sparrow-l": {},
    }
    with TemporaryDirectory(dir=destination) as tmp:
        files = [Path(tmp) / "onnx_standalone.py"]
        copyfile("examples/onnx_standalone.py", files[0])
        for name, options in variants.items():
            checkpoint = "sparrow-l" if name == "sparrow-l" else "sparrow"
            model = Sparrow(Path("weights") / f"{checkpoint}.pt", device="cpu", backend="pytorch", quiet=True)
            path = model.export(output=Path(tmp) / f"{name}.onnx", **options)
            onnx.checker.check_model(str(path))
            runner = StandaloneSparrowOnnx(path, device="cpu", threads=2)
            result = runner("docs/media/scene_skate_raw.jpg", conf=0.25, iou=0.65)
            person_only = "onnx_class" in options
            expected_names = ["person"] if person_only else list(model.names.values())
            if (
                runner.class_names != expected_names
                or 0 not in result["classes"]
                or not np.isfinite(result["boxes"]).all()
                or not np.isfinite(result["scores"]).all()
                or (result["masks"] is None) != person_only
            ):
                raise RuntimeError(f"Unexpected predictions or metadata for {name}")
            del runner, model
            files.append(path)
            print(f"Verified {path.name}", flush=True)
        manifest = Path(tmp) / "ONNX-SHA256SUMS.txt"
        manifest.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files), encoding="utf-8")
        for path in [*files, manifest]:
            path.replace(destination / path.name)


if __name__ == "__main__":
    build(Path("build/onnx"))

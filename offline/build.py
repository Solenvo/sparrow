"""Build the standalone WebAssembly and WebGPU app from the repository assets."""

import argparse
import base64
import gzip
import hashlib
import html
import json
from pathlib import Path
import re
import zipfile

from compat import compatible_model

SOURCE = Path(__file__).resolve().parent
# Browser distribution of onnxruntime-web@1.22.0, MIT.
RUNTIME = {
    "ort.webgpu.min.js": "4dec2f5e74de2ec0f496d39ef55ec23762e8c6ca58cb958e691c9f2350a7b1c8",
    "ort-wasm-simd-threaded.jsep.mjs": "1cbcba8f2c769c1eecbab66a1b1e55ef11704515bf4306373e3db3c37cf6dcd8",
    "ort-wasm-simd-threaded.jsep.wasm": "b45970d0632383a057c27ca5b660b216f8e00c17cf8db9f6207b5e4abc839368",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def b64(data):
    return base64.b64encode(data).decode("ascii")


def packed(data):
    return b64(gzip.compress(data, compresslevel=9, mtime=0))


def read(name):
    return (SOURCE / name).read_text(encoding="utf-8")


def javascript(code):
    if "</script" in code.lower():
        raise ValueError("Unexpected HTML delimiter in script")
    return re.sub(r"(?m)^//# sourceMappingURL=.*$", "", code).strip()


def build(root, ort_dist, out):
    docs = root / "docs"
    media = docs / "media"
    site = (docs / "index.html").read_text(encoding="utf-8")
    runtime = {}
    for filename, digest in RUNTIME.items():
        data = (ort_dist / filename).read_bytes()
        if sha(data) != digest:
            raise ValueError(f"{filename} does not match onnxruntime-web 1.22.0")
        runtime[filename] = data

    def region(begin, end):
        start = site.index(begin)
        return site[start : site.index(end, start)]

    categories = (media / "coco-categories.js").read_text(encoding="utf-8")
    categories = json.loads(categories.split("window.sparrowCoco = ", 1)[1].strip().rstrip(";"))
    names = region("var COCO_NAMES =", "var EDITORIAL_PALETTE")
    ids = [e["id"] for e in categories]
    if len(set(ids)) != 80 or json.loads(names.split("=", 1)[1].strip().rstrip(";")) != [
        e["name"] for e in categories
    ]:
        raise ValueError("Browser and COCO categories disagree")
    # Use the site's actual preprocessing and decoder, including its thresholds.
    worker = "\n".join(
        [
            runtime["ort.webgpu.min.js"].decode(),
            region("var COCO_NAMES =", "var sparrowWebSessionPromise"),
            region("function decodeSparrowOnnx", "function canvasToObjectUrl"),
            read("inference.js"),
        ]
    )
    preprocess = "\n".join(
        [
            region("function loadImageCanvasFromFile", "function decodeSparrowOnnx"),
            "function prepare(photoCanvas){",
            region(
                "var workW = photoCanvas.width;\n      var workH = photoCanvas.height;\n      var inSize",
                "var inputName =",
            ),
            "return {inputArr,geom:{workW,workH,nw,nh,left,top}};\n}",
            names,
            "const categoryIds = " + json.dumps(ids) + ";",
        ]
    )
    original = (media / "sparrow_web.onnx").read_bytes()
    gpu, start, end = compatible_model(original)
    # Share the initializers instead of distributing a second copy of the trained weights.
    block = original[start:end]
    split = gpu.index(block)
    overlay = gpu[:split] + gpu[split + len(block) :]
    if overlay[:split] + block + overlay[split:] != gpu:
        raise ValueError("Failed to reconstruct WebGPU graph")
    variables = {
        "MARK": b64((media / "sparrow_mark.png").read_bytes()),
        "BIRD": b64((media / "scene_sparrow_raw.jpg").read_bytes()),
        "SKATE": b64((media / "scene_skate_raw.jpg").read_bytes()),
        "CSS": read("screen.css"),
        "NOTICE": html.escape(
            "\n\n".join(
                (root / f).read_text(encoding="utf-8")
                for f in ("NOTICE", "LICENSE", "docs/vendor/ort/LICENSE")
            )
        ),
        "PREP": javascript(preprocess),
        "APP": javascript(read("screen.js")),
        "MODEL_ID": sha(original),
        "GPU_ID": sha(gpu),
        "LAYOUT": json.dumps([start, end, split]),
        "WORKER": javascript(worker),
        "WASM": packed(runtime["ort-wasm-simd-threaded.jsep.wasm"]),
        "ORTMJS": javascript(runtime["ort-wasm-simd-threaded.jsep.mjs"].decode()),
        "GRAPH": packed(original),
        "GPU": packed(overlay),
    }
    text = re.sub(r"@@([A-Z_]+)@@", lambda m: variables[m.group(1)], read("page.html"))
    out.mkdir(parents=True, exist_ok=True)
    page = out / "Sparrow-Offline.html"
    page.write_bytes(text.encode("utf-8"))
    archive = page.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w") as z:
        entry = zipfile.ZipInfo(page.name)
        entry.external_attr = 0o100644 << 16
        z.writestr(entry, page.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    manifest = "".join(f"{sha(p.read_bytes())}  {p.name}\n" for p in (page, archive))
    (out / "Sparrow-Offline.sha256").write_text(manifest, encoding="utf-8")
    print(manifest, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=SOURCE.parent)
    parser.add_argument("--ort-dist", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("build/offline"))
    args = parser.parse_args()
    build(args.root, args.ort_dist, args.out)

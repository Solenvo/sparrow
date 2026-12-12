"""Offline release smoke test. Requires Playwright Chromium, Sparrow, Pillow,
NumPy, and pycocotools. This script is optional. The HTML has no such dependencies.
"""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from sparrow.datasets import _decode_coco_rle_to_bool, resolve_dataset


def verify(pg, app, extra_photo=None, device="cpu"):
    """Run on a blank Chromium page in an offline context."""
    app = Path(app)
    urls, errors = [], []
    pg.on("request", lambda r: urls.append(r.url.split(":", 1)[0]))
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.set_default_timeout(12000)

    def wait(fallback=False):
        for _ in range(600):
            if pg.evaluate("!busy"):
                note = pg.evaluate('$("note").textContent')
                if fallback:
                    assert "Using CPU" in note and pg.evaluate("current.backend") == "wasm"
                else:
                    assert not note, note
                return
            pg.wait_for_timeout(100)
        raise TimeoutError("Inference did not finish")

    def click(css):
        pg.evaluate("q=>document.querySelector(q).click()", css)

    def download(css):
        with pg.expect_download() as ev:
            click(css)
        return Path(ev.value.path()).read_bytes()

    def compare_masks(folder):
        # Obtain independent binary arrays from model probabilities before export.
        refs = pg.evaluate(
            """() => current.objects.map(o => {
          const m=Uint8Array.from(o.roiProb,v=>v>.47?1:0);
          let raw="";
          for(let i=0;i<m.length;i+=32000)
            raw+=String.fromCharCode(...m.subarray(i,i+32000));
          return [o.ix1,o.iy1,o.roiW,o.roiH,btoa(raw),o.name];
        })"""
        )
        assert refs
        click("#bundle")
        with zipfile.ZipFile(io.BytesIO(download("#downloadAll"))) as z:
            assert len(z.namelist()) == len(refs) and z.testzip() is None
            for fn, (_, _, w, h, _, name) in zip(z.namelist(), refs):
                assert fn.endswith("-" + name.replace(" ", "-") + ".png")
                with Image.open(io.BytesIO(z.read(fn))) as crop:
                    assert crop.mode == "RGBA" and crop.size == (w, h)
                    assert crop.getchannel("A").getextrema()[1] > 0
        click("#bundle")
        click("#advanced summary")
        with zipfile.ZipFile(io.BytesIO(download("#downloadZip"))) as z:
            assert z.testzip() is None
            assert set(z.namelist()) == {"dataset.yaml", "images/photo.png", "annotations/instances.json"}
            for entry in z.namelist():
                path = folder / entry
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(z.read(entry))
        dataset = resolve_dataset(folder / "dataset.yaml")
        spec = dataset.splits["train"]
        assert len(dataset.category_ids) == 80 and spec.num_instances == len(refs)
        assert spec.num_images == 1 and dataset.has_masks
        coco = COCO(str(spec.annotations_json))
        with Image.open(spec.images_dir / "photo.png") as im:
            w, h = im.size
        assert len(coco.anns) == len(refs)
        for i, (x, y, mw, mh, raw, name) in enumerate(refs, 1):
            ann = coco.anns[i]
            expected = np.zeros((h, w), np.uint8)
            expected[y : y + mh, x : x + mw] = np.frombuffer(base64.b64decode(raw), np.uint8).reshape(mh, mw)
            assert np.array_equal(expected, coco.annToMask(ann))
            assert np.array_equal(expected, _decode_coco_rle_to_bool(ann["segmentation"]))
            assert coco.cats[ann["category_id"]]["name"] == name
            assert ann["area"] == expected.sum() and ann["area"] > 0
        return len(refs)

    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        isolated = root / "Sparrow Offline.html"
        blob = app.read_bytes()
        with zipfile.ZipFile(app.with_suffix(".zip")) as z:
            assert z.namelist() == [app.name] and z.read(app.name) == blob
        isolated.write_bytes(blob)
        pg.goto(isolated.as_uri(), wait_until="load")
        assert pg.evaluate("!navigator.onLine")
        wait()
        assert pg.evaluate("current.backend") == "wasm"
        if device != "cpu":
            click("#gpu")
            wait(fallback=device == "fallback")
            if device == "webgpu":
                assert pg.evaluate("current.backend") == "webgpu"
            else:
                click("[data-source=bird]")
                wait()
        used = pg.evaluate("[current.backend, current.software]")
        counts = {}
        for case in ("bird", "skate", "film", "street"):
            if case == "street":
                if extra_photo is None:
                    continue
                pg.locator("#upload").set_input_files(
                    {"name": "street.jpg", "mimeType": "image/jpeg", "buffer": Path(extra_photo).read_bytes()}
                )
            elif case != "bird":
                click("[data-source=" + case + "]")
            wait()
            assert pg.evaluate("current.stem") == case
            assert pg.evaluate("current.backend") == used[0]
            counts[case] = compare_masks(root / case)
            if case == "film":
                with Image.open(io.BytesIO(download("#save"))) as im:
                    assert im.size == (1080, 1350)
                click("#clean")
                with Image.open(io.BytesIO(download("#save"))) as im:
                    assert im.mode == "RGBA" and im.getchannel("A").getextrema() == (0, 255)
                    rgba_hash = hashlib.sha256(im.tobytes()).hexdigest()
                    size = im.size

        if device == "webgpu":
            # Simulate device loss after a completed inference. The current photo
            # should run again on CPU, with an explicit notice and working controls.
            assert len(pg.workers) == 1
            previous = pg.evaluate("current.stem")
            pg.workers[0].evaluate("device.destroy()")
            for _ in range(120):
                if pg.evaluate('backend==="wasm"'):
                    break
                pg.wait_for_timeout(50)
            wait(fallback=True)
            assert pg.evaluate("current.stem") == previous

        empty = io.BytesIO()
        Image.new("RGB", (300, 400)).save(empty, "PNG")
        pg.locator("#upload").set_input_files(
            {"name": "blank.png", "mimeType": "image/png", "buffer": empty.getvalue()}
        )
        wait()
        assert pg.evaluate(
            'current.stem==="blank" && current.objects.length===0 && $("save").disabled && $("bundle").disabled'
        )
        assert set(urls).issubset({"file", "blob", "data"}), urls
        assert not errors, errors
        return {
            "html_sha256": hashlib.sha256(blob).hexdigest(),
            "backend": used[0],
            "software_adapter": used[1],
            "fallback_checked": device != "cpu",
            "zip_validated": True,
            "protocols_seen": sorted(set(urls)),
            "browser": pg.context.browser.version,
            "network_offline": pg.evaluate("!navigator.onLine"),
            "mask_counts_verified_by_both_decoders": counts,
            "film_cutout_rgba_size": size,
            "film_cutout_rgba_sha256": rgba_hash,
            "empty_export_disabled": True,
        }


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path)
    parser.add_argument("--photo", type=Path)
    parser.add_argument("--device", choices=["cpu", "webgpu", "fallback"], default="cpu")
    parser.add_argument("--headed", action="store_true")
    args = parser.parse_args()
    with sync_playwright() as p:
        flags = ["--disable-gpu", "--disable-software-rasterizer"] if args.device == "fallback" else []
        browser = p.chromium.launch(headless=not args.headed, args=flags)
        try:
            page = browser.new_page(offline=True)
            result = verify(page, args.html, args.photo, args.device)
            print(json.dumps(result, indent=2))
        finally:
            browser.close()

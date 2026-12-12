"""Rebuild the tiny, offline data file for the presentation's wing experiment.

Run python -m reproduce.build_wing_field from the repo root with Sparrow,
onnxruntime, opencv-python-headless and scikit-image installed.
"""
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
from skimage.measure import approximate_polygon, find_contours

from sparrow.onnx_runtime import letterbox_numpy, nms_and_decode_onnx_numpy


MEDIA = Path(__file__).resolve().parents[1] / "docs" / "media"
GRAPH = MEDIA / "sparrow_web.onnx"
SCENE = MEDIA / "scene_sparrow_raw.jpg"
THRESHOLD = math.log(0.47 / 0.53)
BIRD = 14
PAN_STEPS = 96


def bird_field(net, tensor, transform, size):
    det, coef, proto = net.run(None, {"images": tensor})
    boxes, _, classes, masks = nms_and_decode_onnx_numpy(
        det, coef, proto, transform, size, conf_thres=0.25, iou_thres=0.65
    )
    index = np.flatnonzero(classes == BIRD)[0]
    # Recover the unthresholded logits for the highest-scoring bird. Mirror
    # the runtime's mask coefficient voting and verify against its actual ROI.
    select = (det[0, :, 4] >= 0.05) & (det[0, :, 5] == BIRD)
    rows = det[0, select]
    best = rows[:, 4].argmax()
    lo, hi = rows[:, :2], rows[:, 2:4]
    inter = np.maximum(0, np.minimum(hi, hi[best]) - np.maximum(lo, lo[best])).prod(1)
    areas = np.maximum(0, hi - lo).prod(1)
    iou = inter / np.maximum(1e-6, areas + areas[best] - inter)
    votes = np.where(iou >= 0.75, (rows[:, 4] / rows[best, 4]) ** 6, 0)
    logits = proto[0].transpose(1, 2, 0) @ ((votes @ coef[0, select]) / votes.sum())
    box = boxes[index]
    yy, xx = np.indices(size[::-1], dtype=np.float32) + 0.5
    values = sample(logits, xx, yy)
    inside = (xx >= box[0]) & (xx < box[2]) & (yy >= box[1]) & (yy < box[3])
    np.testing.assert_array_equal((values > THRESHOLD) & inside, masks[index].to_full())
    return logits, box


def sample(field, x, y):
    # Stride four after 0.5x letterboxing with 92 px of top padding.
    return cv2.remap(field, x / 8 - 0.5, y / 8 + 22.5, cv2.INTER_LINEAR)


def outline(field, box):
    # Overview only. Close-ups and measurements use the original logits.
    left, top, right, bottom = map(float, box)
    y, x = np.mgrid[int(top) - 1:bottom + 2:0.5, int(left) - 1:right + 2:0.5].astype("f")
    values = sample(field, x, y)
    values[(x < left) | (x >= right) | (y < top) | (y >= bottom)] = -30
    paths = []
    for line in find_contours(values, THRESHOLD):
        points = approximate_polygon(line / 2, tolerance=0.18)
        paths.append("M" + " ".join(f"{u+x[0, 0]:.1f},{v+y[0, 0]:.1f}" for v, u in points) + "Z")
    return "".join(paths)


def leading_edge(field, box):
    # First rising crossing within the detected box on each upper-wing row.
    edges = []
    for row in range(208, 352):
        y = (row + 0.5) / 8 + 22.5
        line = field[int(y)] * (1 - y % 1) + field[int(y) + 1] * (y % 1)
        idx = np.flatnonzero((line[:-1] <= THRESHOLD) & (line[1:] > THRESHOLD))
        frac = (THRESHOLD - line[idx]) / (line[idx + 1] - line[idx])
        xs = 8 * (idx + 0.5 + frac)
        edges.append(xs[(xs >= box[0]) & (xs < box[2])][0])
    return np.array(edges)


def measure_pan(net, tensor, tfm, size, base, box):
    """Run each frame independently. Only four logits per frame reach the browser."""
    shifts = np.arange(PAN_STEPS + 1) / PAN_STEPS
    fields, edges = [], []
    for dx in shifts:
        if dx == 0:
            field, bounds = base, box
        else:
            # One source pixel spans half a model pixel. Shift from the original
            # each time to avoid accumulating interpolation blur across frames.
            f = float(dx * tfm[0])
            shifted = tensor.copy()
            shifted[..., 1:] = (1 - f) * tensor[..., 1:] + f * tensor[..., :-1]
            field, bounds = bird_field(net, shifted, tfm, size)
        edge = leading_edge(field, bounds)
        edges.append(edge)
        # This one bilinear cell spans x=852..860 and y=244..252. Check
        # the seven visible rows against the full-field decoder in every frame.
        cell = field[53:55, 106:108].astype(float).round(6)
        y = (np.arange(245, 252)[:, None] + 0.5 - 244) / 8
        left, right = (cell[0] * (1 - y) + cell[1] * y).T
        assert np.all((left < THRESHOLD) & (right > THRESHOLD))
        local = 852 + 8 * (THRESHOLD - left) / (right - left)
        np.testing.assert_allclose(local, edge[37:44], atol=1e-5, rtol=0)
        np.testing.assert_array_equal(np.rint(local), np.rint(edge[37:44]))
        fields.append(cell.ravel().tolist())

    positions = np.stack(edges)
    whole = np.rint(positions)
    traced_delta = positions[1:] - positions[0]
    whole_delta = whole[1:] - whole[0]
    # Compare horizontal motion to the known input shift at every row and
    # every nonzero step. The unshifted frame supplies the starting positions.
    traced_mae = float(np.mean(abs(traced_delta - shifts[1:, None])))
    whole_mae = float(np.mean(abs(whole_delta - shifts[1:, None])))
    print("Mean absolute motion error, traced / whole", traced_mae, whole_mae)
    print("Row 248, one-pixel jumps at input shifts", shifts[1:][np.diff(whole[:, 40]) != 0])
    assert (round(traced_mae, 2), round(whole_mae, 2)) == (0.09, 0.34)
    assert np.count_nonzero(np.diff(whole[:, 40])) == 1
    return fields, positions


def main():
    tensor, tfm, size = letterbox_numpy(Image.open(SCENE))
    assert size == (1280, 910) and tuple(tfm) == (0.5, 0.5, 0, 92)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    net = ort.InferenceSession(str(GRAPH), sess_options=options, providers=["CPUExecutionProvider"])
    base, box = bird_field(net, tensor, tfm, size)
    cells, positions = measure_pan(net, tensor, tfm, size, base, box)
    a, b = positions[0], positions[PAN_STEPS // 2]
    print("Row 248 crossings", a[40], b[40], "displacement", (b - a)[40])
    print("144 rows, median movement", np.median(b - a), "median absolute error", np.median(abs(b - a - 0.5)))
    print("Unchanged binary edges", (np.rint(a) == np.rint(b)).sum())
    # Check the displayed figures before updating the payload.
    np.testing.assert_allclose([a[40], b[40], np.median(b - a)], [856.884, 857.369, 0.409], atol=0.001, rtol=0)
    assert (np.rint(a) == np.rint(b)).sum() == 77
    data = {
        "graph": hashlib.sha256(GRAPH.read_bytes()).hexdigest(),
        "scene": hashlib.sha256(SCENE.read_bytes()).hexdigest(),
        "outline": outline(base, box),
        "origin": [796, 180],
        "stride": 8,
        "field": np.round(base[45:62, 99:115].astype(float), 6).tolist(),
        "pan": {"origin": [852, 244], "cells": cells},
    }
    (MEDIA / "wing-field.js").write_text(
        "// Generated with python -m reproduce.build_wing_field\n"
        + "window.sparrowWing = " + json.dumps(data, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

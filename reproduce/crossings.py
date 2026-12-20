"""Score people crossing a gate in the public OpenCV vtest.avi sample."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from sparrow import LineCounter, Sparrow

SHA256 = "45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf"
# Manual annotations, zero-based frames. Each event has two spot checks for ID continuity.
# Crossing frame, direction, (frame, approximate bottom center x, y) before and after.
EVENTS = [
    (286, "left", (280, 372, 224), (292, 300, 218)),
    (298, "left", (292, 362, 302), (304, 316, 280)),
    (305, "right", (300, 308, 228), (310, 366, 222)),
    (324, "right", (316, 292, 236), (332, 388, 244)),
    (337, "right", (332, 312, 284), (344, 372, 300)),
    (342, "right", (336, 306, 242), (348, 374, 246)),
    (372, "left", (364, 372, 240), (380, 296, 246)),
    (454, "right", (448, 314, 283), (460, 368, 296)),
    (497, "left", (492, 366, 268), (504, 300, 264)),
    (573, "left", (564, 382, 228), (580, 296, 212)),
]


def evaluate(first, end, predictions, tracks, times):
    events = [e for e in EVENTS if first <= e[0] < end]
    guesses = [p for p in predictions if first <= p[0] < end]
    candidates = sorted(
        (abs(t - f), i, j)
        for i, (t, d, *_) in enumerate(events)
        for j, (f, direction) in enumerate(guesses)
        if d == direction and abs(t - f) <= 5
    )
    matched, used = set(), set()
    for _, i, j in candidates:
        if i not in matched and j not in used:
            matched.add(i)
            used.add(j)
    dupes = len({j for _, _, j in candidates} - used)

    def closest(check):
        frame, x, y = check
        nearby = sorted((np.hypot(u - x, v - y), tid) for u, v, tid in tracks.get(frame, []))
        if nearby and nearby[0][0] <= 24 and (len(nearby) == 1 or nearby[1][0] > 24):
            return nearby[0][1]
        return None

    pairs = [(closest(a), closest(b)) for _, _, a, b in events]
    checked = [(a, b) for a, b in pairs if None not in (a, b)]
    extras = len(guesses) - len(used)
    latency = times[first:end]
    return dict(
        crossings=len(events),
        matched=len(used),
        missed=len(events) - len(used),
        doubles=dupes,
        other_false=extras - dupes,
        false_per_min=round(600 * extras / (end - first), 2),
        id_pairs_checked=len(checked),
        id_changes=sum(a != b for a, b in checked),
        p50_ms=round(float(np.median(latency)), 2),
        p95_ms=round(float(np.percentile(latency, 95)), 2),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", default="sparrow")
    args = parser.parse_args()
    if hashlib.sha256(args.video.read_bytes()).hexdigest() != SHA256:
        parser.error("Use the original OpenCV vtest.avi. The labels require the exact frame sequence.")
    model = Sparrow(args.model, device="cpu", quiet=True)
    gate = LineCounter((336, 100), (336, 380), classes=["person"])
    events, tracks, times = [], {}, [0.0] * 250
    checks = {a[0] for _, _, *points in EVENTS for a in points}
    video = cv2.VideoCapture(str(args.video))
    try:
        for i in range(600):
            ok, frame = video.read()
            if not ok:
                raise RuntimeError(f"Cannot read frame {i}")
            if i < 250:
                continue
            start = time.perf_counter()
            r = model.track(
                frame, bgr=True, persist=True, classes=["person"], conf=0.38, iou=0.5, masks=False, rect=False
            )[0]
            left, right = gate.trigger(r)
            times.append((time.perf_counter() - start) * 1000)
            events.extend((i, "left") for _ in left)
            events.extend((i, "right") for _ in right)
            if i in checks and r.boxes.id is not None:
                tracks[i] = [
                    ((a + c) / 2, d, int(k)) for (a, _, c, d), k in zip(r.boxes.xyxy, r.boxes.id) if k >= 0
                ]
    finally:
        video.release()
    summary = {"backend": model.engine.active_tier, "events": events}
    for name, a, b in (("busy", 270, 400), ("quiet", 400, 600)):
        summary[name] = evaluate(a, b, events, tracks, times)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

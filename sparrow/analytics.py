"""Zero-Dependency Spatial Video Analytics: `PolygonZone` Occupancy/Dwell & `LineCounter` Gate Crossings.

Works out-of-the-box with `Sparrow.predict(...)` and `Sparrow.track(...)` results (`PredictionResult`):
    >>> from sparrow import Sparrow, PolygonZone, LineCounter
    >>> model = Sparrow("sparrow")
    >>> zone = PolygonZone([(100, 200), (600, 200), (600, 700), (100, 700)], name="Lobby")
    >>> gate = LineCounter((100, 450), (600, 450), name="Entrance")
    >>> for res in model.track("video.mp4", classes=["person"], stream=True):
    ...     in_zone = zone.trigger(res)
    ...     gate.trigger(res)
    ...     frame_bgr = zone.annotate_bgr(gate.annotate_bgr(res.plot_bgr()))
"""

from __future__ import annotations

import collections
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw

from .results import PredictionResult, _get_label_font, _try_cv2


def _extract_anchor_points(xyxy: np.ndarray, anchor: str = "bottom_center") -> np.ndarray:
    """Compute `[N, 2]` `(x, y)` anchor points from `[N, 4]` `xyxy` boxes."""
    if len(xyxy) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    a = anchor.strip().lower()
    x1, y1, x2, y2 = xyxy[:, 0], xyxy[:, 1], xyxy[:, 2], xyxy[:, 3]
    if a in ("center", "centroid"):
        return np.stack((0.5 * (x1 + x2), 0.5 * (y1 + y2)), axis=-1)
    if a in ("top_center", "top"):
        return np.stack((0.5 * (x1 + x2), y1), axis=-1)
    if a in ("bottom_left",):
        return np.stack((x1, y2), axis=-1)
    if a in ("bottom_right",):
        return np.stack((x2, y2), axis=-1)
    # Default: bottom_center (feet / tire contact point on ground plane)
    return np.stack((0.5 * (x1 + x2), y2), axis=-1)


def points_in_polygon(points_xy: np.ndarray, polygon_xy: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon test (`[N, 2]` points vs `[V, 2]` polygon -> `[N]` bool)."""
    n = len(points_xy)
    if n == 0 or len(polygon_xy) < 3:
        return np.zeros((n,), dtype=bool)
    px = points_xy[:, 0].astype(np.float64)
    py = points_xy[:, 1].astype(np.float64)
    vx = polygon_xy[:, 0].astype(np.float64)
    vy = polygon_xy[:, 1].astype(np.float64)
    inside = np.zeros((n,), dtype=bool)
    v_cnt = len(vx)
    j = v_cnt - 1
    for i in range(v_cnt):
        xi, yi = vx[i], vy[i]
        xj, yj = vx[j], vy[j]
        # Include boundary hits cleanly and cast horizontal +x ray
        cond_y = (yi > py) != (yj > py)
        denom = np.where(np.abs(yj - yi) < 1e-12, 1e-12, yj - yi)
        x_int = (xj - xi) * (py - yi) / denom + xi
        inside ^= cond_y & (px <= x_int)
        j = i
    return inside


def _match_allowed_classes(res: PredictionResult, classes: set[int | str] | None) -> np.ndarray:
    n = len(res.boxes)
    if classes is None or n == 0:
        return np.ones((n,), dtype=bool)
    inv = {nm.lower(): cid for cid, nm in res.names.items()}
    allowed_ids: set[int] = set()
    for c in classes:
        if isinstance(c, (int, np.integer)):
            allowed_ids.add(int(c))
        else:
            s = str(c).strip().lower()
            if s in inv:
                allowed_ids.add(inv[s])
            elif s.isdigit():
                allowed_ids.add(int(s))
    return np.isin(res.boxes.cls, np.fromiter(allowed_ids, dtype=np.int64))


class PolygonZone:
    """Count objects, unique tracked IDs, per-class occupancy, and dwell time inside any 2D polygon."""

    def __init__(
        self,
        polygon: Sequence[Sequence[float]] | np.ndarray,
        *,
        triggering_anchor: str = "bottom_center",
        classes: Sequence[int | str] | None = None,
        name: str = "Zone",
        color_rgb: tuple[int, int, int] = (16, 185, 129),
    ) -> None:
        arr = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        if len(arr) < 3:
            raise ValueError("PolygonZone requires at least 3 `(x, y)` vertices.")
        self.polygon = arr
        self.triggering_anchor = triggering_anchor
        self.classes: set[int | str] | None = set(classes) if classes is not None else None
        self.name = str(name)
        self.color_rgb = color_rgb

        self.current_count: int = 0
        self.peak_count: int = 0
        self.per_class_counts: dict[str, int] = {}
        self.unique_ids: set[int] = set()
        self.dwell_frames: dict[int, int] = collections.defaultdict(int)
        self.last_mask: np.ndarray = np.zeros((0,), dtype=bool)

    def reset(self) -> None:
        self.current_count = 0
        self.peak_count = 0
        self.per_class_counts.clear()
        self.unique_ids.clear()
        self.dwell_frames.clear()
        self.last_mask = np.zeros((0,), dtype=bool)

    @property
    def total_unique_count(self) -> int:
        return len(self.unique_ids)

    def dwell_seconds(self, fps: float = 30.0) -> dict[int, float]:
        f = max(1e-3, float(fps))
        return {tid: round(frames / f, 2) for tid, frames in self.dwell_frames.items()}

    def trigger(self, result: PredictionResult) -> np.ndarray:
        """Evaluate `result` against the polygon and return a boolean mask `[len(result)]`."""
        n = len(result.boxes)
        if n == 0:
            self.current_count = 0
            self.per_class_counts = {}
            self.last_mask = np.zeros((0,), dtype=bool)
            return self.last_mask

        cls_ok = _match_allowed_classes(result, self.classes)
        anchors = _extract_anchor_points(result.boxes.xyxy, self.triggering_anchor)
        if self.triggering_anchor.strip().lower() == "all_corners":
            x1, y1, x2, y2 = result.boxes.xyxy.T
            c1 = points_in_polygon(np.stack((x1, y1), axis=-1), self.polygon)
            c2 = points_in_polygon(np.stack((x2, y1), axis=-1), self.polygon)
            c3 = points_in_polygon(np.stack((x2, y2), axis=-1), self.polygon)
            c4 = points_in_polygon(np.stack((x1, y2), axis=-1), self.polygon)
            in_poly = c1 & c2 & c3 & c4
        else:
            in_poly = points_in_polygon(anchors, self.polygon)

        mask = in_poly & cls_ok
        self.last_mask = mask
        self.current_count = int(mask.sum())
        if self.current_count > self.peak_count:
            self.peak_count = self.current_count

        by_cls: dict[str, int] = collections.defaultdict(int)
        has_ids = result.boxes.id is not None and len(result.boxes.id) == n
        for idx in np.nonzero(mask)[0].tolist():
            cid = int(result.boxes.cls[idx])
            by_cls[result.names.get(cid, f"class_{cid}")] += 1
            if has_ids and result.boxes.id is not None:
                tid = int(result.boxes.id[idx])
                self.unique_ids.add(tid)
                self.dwell_frames[tid] += 1
        self.per_class_counts = dict(by_cls)
        return mask

    def annotate_bgr(self, frame_bgr: np.ndarray, *, alpha: float = 0.18) -> np.ndarray:
        """Render translucent polygon region and live count badge onto a `uint8` BGR frame."""
        out = frame_bgr.copy()
        cv2 = _try_cv2()
        pts_i32 = np.round(self.polygon).astype(np.int32)
        bgr = (int(self.color_rgb[2]), int(self.color_rgb[1]), int(self.color_rgb[0]))
        label = f"{self.name}: {self.current_count}"
        if self.unique_ids:
            label += f" (unique: {len(self.unique_ids)})"

        if cv2 is not None:
            overlay = out.copy()
            cv2.fillPoly(overlay, [pts_i32], bgr)
            cv2.addWeighted(overlay, float(np.clip(alpha, 0.0, 0.8)), out, 1.0 - float(np.clip(alpha, 0.0, 0.8)), 0.0, dst=out)
            cv2.polylines(out, [pts_i32], isClosed=True, color=bgr, thickness=2, lineType=cv2.LINE_AA)
            tx, ty = int(pts_i32[0, 0]), max(24, int(pts_i32[:, 1].min()) - 8)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
            cv2.rectangle(out, (max(0, tx - 4), max(0, ty - th - 8)), (min(out.shape[1], tx + tw + 8), min(out.shape[0], ty + 6)), bgr, -1)
            cv2.putText(out, label, (max(2, tx + 2), ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (15, 20, 28), 2, cv2.LINE_AA)
            return out

        pil = self.annotate(Image.fromarray(out[:, :, ::-1]), alpha=alpha)
        return np.ascontiguousarray(np.asarray(pil, dtype=np.uint8)[:, :, ::-1])

    def annotate(self, image: Image.Image, *, alpha: float = 0.18) -> Image.Image:
        """Render translucent polygon region and live count badge onto an RGB `PIL.Image`."""
        base = image.convert("RGBA")
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        pts = [(float(x), float(y)) for x, y in self.polygon]
        a_u8 = int(round(float(np.clip(alpha, 0.0, 0.8)) * 255.0))
        draw.polygon(pts, fill=(*self.color_rgb, a_u8), outline=(*self.color_rgb, 255))
        merged = Image.alpha_composite(base, overlay).convert("RGB")
        d2 = ImageDraw.Draw(merged)
        label = f"{self.name}: {self.current_count}" + (f" (unique: {len(self.unique_ids)})" if self.unique_ids else "")
        font = _get_label_font(15)
        tx, ty = max(4.0, float(self.polygon[0, 0])), max(4.0, float(self.polygon[:, 1].min()) - 26.0)
        d2.rectangle((tx, ty, tx + len(label) * 8 + 12, ty + 22), fill=self.color_rgb)
        d2.text((tx + 6, ty + 3), label, fill=(12, 16, 24), font=font)
        return merged


def _ccw_sign(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    """Return True iff segment `p1->p2` intersects finite gate segment `q1->q2`."""
    d1 = _ccw_sign(q1[0], q1[1], q2[0], q2[1], p1[0], p1[1])
    d2 = _ccw_sign(q1[0], q1[1], q2[0], q2[1], p2[0], p2[1])
    d3 = _ccw_sign(p1[0], p1[1], p2[0], p2[1], q1[0], q1[1])
    d4 = _ccw_sign(p1[0], p1[1], p2[0], p2[1], q2[0], q2[1])
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return True
    return False


class LineCounter:
    """Directional finite-segment line-crossing counter (`in_count` & `out_count`) for tracked streams."""

    def __init__(
        self,
        start: Sequence[float],
        end: Sequence[float],
        *,
        triggering_anchor: str = "bottom_center",
        classes: Sequence[int | str] | None = None,
        name: str = "Line",
        color_rgb: tuple[int, int, int] = (56, 189, 248),
    ) -> None:
        self.start = (float(start[0]), float(start[1]))
        self.end = (float(end[0]), float(end[1]))
        if abs(self.end[0] - self.start[0]) + abs(self.end[1] - self.start[1]) < 1e-3:
            raise ValueError("LineCounter `start` and `end` points must be distinct.")
        self.triggering_anchor = triggering_anchor
        self.classes: set[int | str] | None = set(classes) if classes is not None else None
        self.name = str(name)
        self.color_rgb = color_rgb

        self.in_count: int = 0
        self.out_count: int = 0
        self.per_class_in: dict[str, int] = collections.defaultdict(int)
        self.per_class_out: dict[str, int] = collections.defaultdict(int)
        self._prev_anchors: dict[int, tuple[float, float]] = {}

    @property
    def net_count(self) -> int:
        return self.in_count - self.out_count

    def reset(self) -> None:
        self.in_count = 0
        self.out_count = 0
        self.per_class_in.clear()
        self.per_class_out.clear()
        self._prev_anchors.clear()

    def trigger(self, result: PredictionResult) -> tuple[list[int], list[int]]:
        """Update crossing counts from a tracked `PredictionResult`; returns `(crossed_in_ids, crossed_out_ids)`."""
        crossed_in: list[int] = []
        crossed_out: list[int] = []
        n = len(result.boxes)
        if n == 0 or result.boxes.id is None or len(result.boxes.id) != n:
            return crossed_in, crossed_out

        cls_ok = _match_allowed_classes(result, self.classes)
        anchors = _extract_anchor_points(result.boxes.xyxy, self.triggering_anchor)
        sx, sy = self.start
        ex, ey = self.end

        for i in range(n):
            if not cls_ok[i]:
                continue
            tid = int(result.boxes.id[i])
            cur_pt = (float(anchors[i, 0]), float(anchors[i, 1]))
            prev_pt = self._prev_anchors.get(tid)
            self._prev_anchors[tid] = cur_pt
            if prev_pt is None:
                continue
            if not _segments_intersect(prev_pt, cur_pt, self.start, self.end):
                continue
            prev_sign = _ccw_sign(sx, sy, ex, ey, prev_pt[0], prev_pt[1])
            cur_sign = _ccw_sign(sx, sy, ex, ey, cur_pt[0], cur_pt[1])
            cid = int(result.boxes.cls[i])
            cname = result.names.get(cid, f"class_{cid}")
            if prev_sign < 0.0 and cur_sign > 0.0:
                self.in_count += 1
                self.per_class_in[cname] += 1
                crossed_in.append(tid)
            elif prev_sign > 0.0 and cur_sign < 0.0:
                self.out_count += 1
                self.per_class_out[cname] += 1
                crossed_out.append(tid)

        # Bound state dictionary on long 24/7 RTSP streams
        if len(self._prev_anchors) > 4096:
            active = {int(t) for t in result.boxes.id.tolist()}
            self._prev_anchors = {k: v for k, v in self._prev_anchors.items() if k in active}
        return crossed_in, crossed_out

    def annotate_bgr(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Render gate line and `IN / OUT` counter pill onto a `uint8` BGR frame."""
        out = frame_bgr.copy()
        cv2 = _try_cv2()
        bgr = (int(self.color_rgb[2]), int(self.color_rgb[1]), int(self.color_rgb[0]))
        p1 = (int(round(self.start[0])), int(round(self.start[1])))
        p2 = (int(round(self.end[0])), int(round(self.end[1])))
        mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
        label = f"{self.name}  IN: {self.in_count} | OUT: {self.out_count}"

        if cv2 is not None:
            cv2.line(out, p1, p2, bgr, thickness=3, lineType=cv2.LINE_AA)
            cv2.circle(out, p1, 5, bgr, -1, lineType=cv2.LINE_AA)
            cv2.circle(out, p2, 5, bgr, -1, lineType=cv2.LINE_AA)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.60, 2)
            bx0 = max(2, min(out.shape[1] - tw - 12, mx - tw // 2))
            by0 = max(th + 10, my - 10)
            cv2.rectangle(out, (bx0 - 4, by0 - th - 8), (bx0 + tw + 8, by0 + 6), bgr, -1)
            cv2.putText(out, label, (bx0 + 2, by0 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (12, 18, 28), 2, cv2.LINE_AA)
            return out

        pil = self.annotate(Image.fromarray(out[:, :, ::-1]))
        return np.ascontiguousarray(np.asarray(pil, dtype=np.uint8)[:, :, ::-1])

    def annotate(self, image: Image.Image) -> Image.Image:
        """Render gate line and `IN / OUT` counter pill onto an RGB `PIL.Image`."""
        im = image.convert("RGB").copy()
        draw = ImageDraw.Draw(im)
        draw.line([self.start, self.end], fill=self.color_rgb, width=3)
        mx = 0.5 * (self.start[0] + self.end[0])
        my = 0.5 * (self.start[1] + self.end[1])
        label = f"{self.name}  IN: {self.in_count} | OUT: {self.out_count}"
        font = _get_label_font(15)
        bx0 = max(4.0, mx - len(label) * 4.0)
        by0 = max(4.0, my - 26.0)
        draw.rectangle((bx0, by0, bx0 + len(label) * 8 + 12, by0 + 22), fill=self.color_rgb)
        draw.text((bx0 + 6, by0 + 3), label, fill=(12, 16, 24), font=font)
        return im

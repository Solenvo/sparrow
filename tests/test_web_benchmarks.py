"""Keep the data behind Section 05 consistent with the published COCO evaluation."""

import json
from pathlib import Path
from statistics import mean

import pytest

from sparrow.hub import COCO80_CATEGORY_IDS, COCO80_NAMES


def test_category_chart_reproduces_coco_metrics():
    source = Path(__file__).resolve().parents[1] / "docs" / "media" / "coco-categories.js"
    payload = source.read_text(encoding="utf-8").split("window.sparrowCoco = ", 1)[1]
    categories = json.loads(payload.strip().removesuffix(";"))
    assert [c["id"] for c in categories] == COCO80_CATEGORY_IDS
    assert [c["name"] for c in categories] == COCO80_NAMES

    for c in categories:
        assert 0 < c["im"] <= min(c["n"], 5000)
        assert c["src"] > 0 and c["d"].startswith("M") and c["d"].endswith("Z")

    # Sparrow v5, YOLO26n-seg with NMS and YOLO26n-seg without NMS, in chart order.
    for task, expected_ap, expected_wins in [
        ("segm", [34.86, 34.32, 33.65], [52, 58]),
        ("bbox", [40.37, 40.36, 39.43], [42, 59]),
    ]:
        rows = [c[task] for c in categories]
        for models in rows:
            assert len(models) == 3
            for overall, *thresholds in models:
                assert len(thresholds) == 10 and all(0 <= v <= 100 for v in thresholds)
                assert overall == pytest.approx(mean(thresholds), abs=1e-8)
        assert [round(mean(m[i][0] for m in rows), 2) for i in range(3)] == expected_ap
        assert [sum(m[0][0] > m[i][0] for m in rows) for i in (1, 2)] == expected_wins

    # The adjacent localization figure reports mask AP at IoU 0.85.
    assert [round(mean(c["segm"][i][8] for c in categories), 2) for i in (0, 1)] == [23.25, 21.57]

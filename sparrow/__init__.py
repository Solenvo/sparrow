"""Sparrow (`sparrow-vision`): Fast, Compact Object Detection & Instance Segmentation (Apache-2.0).

Install via `pip install sparrow-vision` (imported as `import sparrow`; not the unrelated `sparrow` RDF package on PyPI).

Quickstart:
    >>> from sparrow import Sparrow
    >>> model = Sparrow()                      # Flagship 2.72M model (`sparrow-l` for 13.67M high-accuracy)
    >>> results = model("photo.jpg")
    >>> model.train(data="dataset.yaml", epochs=30)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

__version__ = "1.0.1.dev0"
__all__ = [
    "Sparrow",
    "SparrowTracker",
    "PolygonZone",
    "LineCounter",
    "NextConfig",
    "SparrowNext",
    "PredictionResult",
    "Boxes",
    "Masks",
    "split_dataset",
    "audit_dataset",
    "score_coco_predictions",
    "download_roboflow_dataset",
    "upload_to_roboflow",
    "create_sahi_detection_model",
    "doctor_report",
    "verify_release_readiness",
]

if TYPE_CHECKING:
    from .analytics import LineCounter, PolygonZone
    from .api import Sparrow
    from .backends import doctor_report
    from .datasets import audit_dataset, split_dataset
    from .evaluator import score_coco_predictions
    from .hub import verify_release_readiness
    from .integrations import create_sahi_detection_model, download_roboflow_dataset, upload_to_roboflow
    from .next_model import NextConfig, SparrowNext
    from .results import Boxes, Masks, PredictionResult
    from .tracker import SparrowTracker


def __getattr__(name: str):
    if name == "Sparrow":
        from .api import Sparrow

        return Sparrow
    if name == "SparrowTracker":
        from .tracker import SparrowTracker

        return SparrowTracker
    if name in ("PolygonZone", "LineCounter"):
        from . import analytics

        return getattr(analytics, name)
    if name in ("download_roboflow_dataset", "upload_to_roboflow", "create_sahi_detection_model"):
        from . import integrations

        return getattr(integrations, name)
    if name in ("NextConfig", "SparrowNext"):
        from . import next_model

        return getattr(next_model, name)
    if name in ("PredictionResult", "Boxes", "Masks"):
        from . import results

        return getattr(results, name)
    if name in ("split_dataset", "audit_dataset"):
        from . import datasets

        return getattr(datasets, name)
    if name == "score_coco_predictions":
        from .evaluator import score_coco_predictions

        return score_coco_predictions
    if name == "doctor_report":
        from .backends import doctor_report

        return doctor_report
    if name == "verify_release_readiness":
        from .hub import verify_release_readiness

        return verify_release_readiness
    raise AttributeError(f"module 'sparrow' has no attribute {name!r}")

"""Multimodal BBox IoU Grounder: IoU, GIoU, center-distance, and mAP@0.5 evaluation."""
from .core import (
    BBox,
    BBoxGroundingEvaluator,
    BoxMatch,
    DatasetEvalReport,
    ImageEvalResult,
    compute_center_distance,
    compute_giou,
    compute_iou,
)

__version__ = "0.1.0"
__all__ = [
    "BBox",
    "BBoxGroundingEvaluator",
    "BoxMatch",
    "DatasetEvalReport",
    "ImageEvalResult",
    "compute_center_distance",
    "compute_giou",
    "compute_iou",
]

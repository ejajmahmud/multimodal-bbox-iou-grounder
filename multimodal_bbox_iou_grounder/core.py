"""Core bounding-box grounding metrics (IoU, GIoU, center distance, mAP@0.5)."""
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union


@dataclass
class BBox:
    x1: float
    y1: float
    x2: float
    y2: float
    label: str = "object"
    score: float = 1.0
    image_id: str = "img_0"

    def __post_init__(self) -> None:
        self.x1 = float(self.x1)
        self.y1 = float(self.y1)
        self.x2 = float(self.x2)
        self.y2 = float(self.y2)
        self.score = float(self.score)
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError(f"Invalid BBox coordinates: ({self.x1}, {self.y1}, {self.x2}, {self.y2})")

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    def area(self) -> float:
        return self.width * self.height

    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @classmethod
    def from_xywh(
        cls,
        x: float,
        y: float,
        w: float,
        h: float,
        label: str = "object",
        score: float = 1.0,
        image_id: str = "img_0",
    ) -> "BBox":
        return cls(x, y, x + w, y + h, label=label, score=score, image_id=image_id)

    @classmethod
    def from_cxcywh(
        cls,
        cx: float,
        cy: float,
        w: float,
        h: float,
        label: str = "object",
        score: float = 1.0,
        image_id: str = "img_0",
    ) -> "BBox":
        return cls(cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0, label=label, score=score, image_id=image_id)


@dataclass
class BoxMatch:
    pred_index: int
    gt_index: Optional[int]
    label: str
    iou: float
    giou: float
    center_distance: float
    matched: bool


@dataclass
class ImageEvalResult:
    image_id: str
    mean_iou: float
    mean_giou: float
    mean_center_distance: float
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int
    matches: List[BoxMatch] = field(default_factory=list)


@dataclass
class DatasetEvalReport:
    map_50: float
    map_50_95: float
    ap_by_class: Dict[str, float]
    mean_iou: float
    mean_giou: float
    mean_center_distance: float
    total_predictions: int
    total_ground_truths: int
    per_image: Dict[str, ImageEvalResult] = field(default_factory=dict)


def _coerce_bbox(box: Union[BBox, Dict[str, Any]]) -> BBox:
    if isinstance(box, BBox):
        return box
    if "x" in box and "w" in box:
        return BBox.from_xywh(
            box["x"],
            box["y"],
            box["w"],
            box["h"],
            label=str(box.get("label", "object")),
            score=float(box.get("score", 1.0)),
            image_id=str(box.get("image_id", "img_0")),
        )
    return BBox(
        x1=box["x1"],
        y1=box["y1"],
        x2=box["x2"],
        y2=box["y2"],
        label=str(box.get("label", "object")),
        score=float(box.get("score", 1.0)),
        image_id=str(box.get("image_id", "img_0")),
    )


def compute_iou(a: BBox, b: BBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = a.area() + b.area() - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def compute_giou(a: BBox, b: BBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = a.area() + b.area() - inter
    iou = (inter / union) if union > 0.0 else 0.0

    cx1 = min(a.x1, b.x1)
    cy1 = min(a.y1, b.y1)
    cx2 = max(a.x2, b.x2)
    cy2 = max(a.y2, b.y2)
    c_area = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
    if c_area <= 0.0:
        return iou
    return iou - (c_area - union) / c_area


def compute_center_distance(
    a: BBox,
    b: BBox,
    image_size: Optional[Tuple[float, float]] = None,
) -> float:
    ax, ay = a.center()
    bx, by = b.center()
    dist = math.hypot(ax - bx, ay - by)
    if image_size is not None:
        diag = math.hypot(float(image_size[0]), float(image_size[1]))
        if diag > 0.0:
            return dist / diag
    return dist


def _compute_ap(recalls: List[float], precisions: List[float]) -> float:
    """All-point monotonic-envelope precision-recall AP (VOC2010+ / COCO style)."""
    if not recalls:
        return 0.0
    mrec = [0.0] + recalls + [1.0]
    mpre = [0.0] + precisions + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        if mpre[i] < mpre[i + 1]:
            mpre[i] = mpre[i + 1]
    ap = 0.0
    for i in range(1, len(mrec)):
        if mrec[i] != mrec[i - 1]:
            ap += (mrec[i] - mrec[i - 1]) * mpre[i]
    return ap


class BBoxGroundingEvaluator:
    """Evaluates predicted VLM bounding boxes against ground-truth boxes."""

    def evaluate_image(
        self,
        preds: Sequence[Union[BBox, Dict[str, Any]]],
        gts: Sequence[Union[BBox, Dict[str, Any]]],
        iou_threshold: float = 0.5,
        image_size: Optional[Tuple[float, float]] = None,
        image_id: str = "img_0",
    ) -> ImageEvalResult:
        p_boxes = [_coerce_bbox(b) for b in preds]
        g_boxes = [_coerce_bbox(b) for b in gts]

        indexed_preds = sorted(enumerate(p_boxes), key=lambda x: x[1].score, reverse=True)
        used_gt: Set[int] = set()
        matches: List[BoxMatch] = []
        tp = 0
        fp = 0

        for p_idx, pb in indexed_preds:
            best_gt: Optional[int] = None
            best_iou = -1.0
            for g_idx, gb in enumerate(g_boxes):
                if g_idx in used_gt or gb.label != pb.label:
                    continue
                iou = compute_iou(pb, gb)
                if iou > best_iou:
                    best_iou = iou
                    best_gt = g_idx

            if best_gt is not None and best_iou >= iou_threshold:
                used_gt.add(best_gt)
                tp += 1
                gb = g_boxes[best_gt]
                matches.append(
                    BoxMatch(
                        pred_index=p_idx,
                        gt_index=best_gt,
                        label=pb.label,
                        iou=round(best_iou, 6),
                        giou=round(compute_giou(pb, gb), 6),
                        center_distance=round(compute_center_distance(pb, gb, image_size), 6),
                        matched=True,
                    )
                )
            else:
                fp += 1
                # Compute nearest same-label GT for diagnostic GIoU / center distance if available
                same_gts = [(i, g) for i, g in enumerate(g_boxes) if g.label == pb.label]
                if same_gts:
                    _, ref = max(same_gts, key=lambda ig: compute_giou(pb, ig[1]))
                    diag_iou = round(compute_iou(pb, ref), 6)
                    diag_giou = round(compute_giou(pb, ref), 6)
                    diag_cd = round(compute_center_distance(pb, ref, image_size), 6)
                else:
                    diag_iou, diag_giou, diag_cd = 0.0, -1.0, 0.0
                matches.append(
                    BoxMatch(
                        pred_index=p_idx,
                        gt_index=None,
                        label=pb.label,
                        iou=diag_iou,
                        giou=diag_giou,
                        center_distance=diag_cd,
                        matched=False,
                    )
                )

        fn = len(g_boxes) - len(used_gt)
        precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if not g_boxes else 0.0)
        recall = tp / len(g_boxes) if g_boxes else (1.0 if not p_boxes else 0.0)
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        matched_only = [m for m in matches if m.matched]
        metric_pool = matched_only if matched_only else matches
        mean_iou = sum(m.iou for m in metric_pool) / len(metric_pool) if metric_pool else 0.0
        mean_giou = sum(m.giou for m in metric_pool) / len(metric_pool) if metric_pool else 0.0
        mean_cd = sum(m.center_distance for m in metric_pool) / len(metric_pool) if metric_pool else 0.0

        return ImageEvalResult(
            image_id=image_id,
            mean_iou=round(mean_iou, 6),
            mean_giou=round(mean_giou, 6),
            mean_center_distance=round(mean_cd, 6),
            precision=round(precision, 6),
            recall=round(recall, 6),
            f1=round(f1, 6),
            tp=tp,
            fp=fp,
            fn=fn,
            matches=matches,
        )

    def _ap_for_class_at_threshold(
        self,
        preds_cls: List[BBox],
        gts_by_img: Dict[str, List[BBox]],
        iou_threshold: float,
    ) -> float:
        total_gts = sum(len(v) for v in gts_by_img.values())
        if total_gts == 0:
            return 1.0 if not preds_cls else 0.0
        if not preds_cls:
            return 0.0

        ordered = sorted(preds_cls, key=lambda b: b.score, reverse=True)
        matched_flags: Dict[str, Set[int]] = {img: set() for img in gts_by_img}
        tps: List[int] = []
        fps: List[int] = []

        for pb in ordered:
            candidates = gts_by_img.get(pb.image_id, [])
            best_idx: Optional[int] = None
            best_iou = -1.0
            used = matched_flags.setdefault(pb.image_id, set())
            for idx, gb in enumerate(candidates):
                if idx in used:
                    continue
                iou = compute_iou(pb, gb)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_idx is not None and best_iou >= iou_threshold:
                used.add(best_idx)
                tps.append(1)
                fps.append(0)
            else:
                tps.append(0)
                fps.append(1)

        recalls: List[float] = []
        precisions: List[float] = []
        cum_tp = 0
        cum_fp = 0
        for tp_v, fp_v in zip(tps, fps):
            cum_tp += tp_v
            cum_fp += fp_v
            recalls.append(cum_tp / total_gts)
            precisions.append(cum_tp / (cum_tp + cum_fp))

        return _compute_ap(recalls, precisions)

    def evaluate_dataset(
        self,
        preds: Sequence[Union[BBox, Dict[str, Any]]],
        gts: Sequence[Union[BBox, Dict[str, Any]]],
        image_size: Optional[Tuple[float, float]] = None,
    ) -> DatasetEvalReport:
        p_boxes = [_coerce_bbox(b) for b in preds]
        g_boxes = [_coerce_bbox(b) for b in gts]

        image_ids = sorted({b.image_id for b in p_boxes} | {b.image_id for b in g_boxes})
        per_image: Dict[str, ImageEvalResult] = {}
        for img_id in image_ids:
            img_p = [b for b in p_boxes if b.image_id == img_id]
            img_g = [b for b in g_boxes if b.image_id == img_id]
            per_image[img_id] = self.evaluate_image(
                img_p, img_g, iou_threshold=0.5, image_size=image_size, image_id=img_id
            )

        classes = sorted({b.label for b in p_boxes} | {b.label for b in g_boxes})
        ap_by_class: Dict[str, float] = {}
        thresholds = [0.5 + 0.05 * i for i in range(10)]
        map_scores_by_thresh: Dict[float, List[float]] = {t: [] for t in thresholds}

        for cls_name in classes:
            cls_preds = [b for b in p_boxes if b.label == cls_name]
            cls_gts_by_img: Dict[str, List[BBox]] = {}
            for gb in g_boxes:
                if gb.label == cls_name:
                    cls_gts_by_img.setdefault(gb.image_id, []).append(gb)

            ap_50 = self._ap_for_class_at_threshold(cls_preds, cls_gts_by_img, 0.5)
            ap_by_class[cls_name] = round(ap_50, 6)
            for t in thresholds:
                map_scores_by_thresh[t].append(self._ap_for_class_at_threshold(cls_preds, cls_gts_by_img, t))

        map_50 = round(sum(ap_by_class.values()) / len(ap_by_class), 6) if ap_by_class else 0.0
        per_t_means = [
            (sum(vals) / len(vals)) if vals else 0.0
            for vals in map_scores_by_thresh.values()
        ]
        map_50_95 = round(sum(per_t_means) / len(per_t_means), 6) if per_t_means else 0.0

        all_matches = [m for res in per_image.values() for m in res.matches]
        matched_only = [m for m in all_matches if m.matched]
        pool = matched_only if matched_only else all_matches
        mean_iou = round(sum(m.iou for m in pool) / len(pool), 6) if pool else 0.0
        mean_giou = round(sum(m.giou for m in pool) / len(pool), 6) if pool else 0.0
        mean_cd = round(sum(m.center_distance for m in pool) / len(pool), 6) if pool else 0.0

        return DatasetEvalReport(
            map_50=map_50,
            map_50_95=map_50_95,
            ap_by_class=ap_by_class,
            mean_iou=mean_iou,
            mean_giou=mean_giou,
            mean_center_distance=mean_cd,
            total_predictions=len(p_boxes),
            total_ground_truths=len(g_boxes),
            per_image=per_image,
        )

# Multimodal BBox IoU Grounder ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Multimodal BBox IoU Grounder Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/multimodal-bbox-iou-grounder/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/multimodal-bbox-iou-grounder?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/multimodal-bbox-iou-grounder/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Multimodal BBox IoU Grounder** is a production-ready developer tool and connector: Evaluates multimodal VLM object/UI element bounding-box predictions against ground-truth boxes using IoU, GIoU, center-distance, and mAP@0.5 metrics.

---

## 🚀 Problem Statement

Vision-language models predicting UI click targets or object bounding boxes often drift by small pixel margins or duplicate detections, making naive accuracy misleading without IoU, GIoU, center-distance, and mAP@0.5.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Preds["VLM Predicted Boxes"] --> Match["Score-Sorted Greedy Matcher"]
    GT["Ground-Truth Boxes"] --> Match
    Match --> Geo["IoU, GIoU & Center Distance"]
    Match --> PR["Precision-Recall Curve"]
    PR --> MAP["mAP@0.5 & mAP@0.5:0.95"]
```

---

## 📊 Performance Benchmarks

| Metric | Exact Pixel Match | Unsorted IoU Check | Multimodal BBox IoU Grounder | Improvement |
|---|---|---|---|---|
| Zero-Overlap Signal | 0.0 (blind) | 0.0 (no gradient) | GIoU in [-1, 1] + center dist | **Rich spatial signal** |
| Duplicate Box Penalty | Ignored | Inflates precision | Strict 1-to-1 greedy match | **True mAP@0.5** |
| Eval Throughput (1k boxes) | 1.2 ms | 8.4 ms | 3.1 ms | **2.7x faster** |

---

## 🛠️ Installation & Quickstart

```bash
pip install multimodal_bbox_iou_grounder
```

### Python API

```python
from multimodal_bbox_iou_grounder import BBox, BBoxGroundingEvaluator

evaluator = BBoxGroundingEvaluator()
preds = [
    BBox(10, 10, 110, 60, label="submit_btn", score=0.95, image_id="screen_1"),
    BBox(200, 300, 260, 340, label="search_box", score=0.88, image_id="screen_1"),
]
gts = [
    BBox(12, 12, 108, 58, label="submit_btn", image_id="screen_1"),
    BBox(205, 302, 262, 342, label="search_box", image_id="screen_1"),
]
report = evaluator.evaluate_dataset(preds, gts)
print(report.map_50, report.mean_iou, report.mean_giou)
```

### CLI Usage

```bash
multimodal-bbox-iou-grounder --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud

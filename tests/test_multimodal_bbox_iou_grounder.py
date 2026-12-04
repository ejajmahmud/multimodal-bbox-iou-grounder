import contextlib
import io
import json
import unittest
from multimodal_bbox_iou_grounder import (
    BBox,
    BBoxGroundingEvaluator,
    compute_center_distance,
    compute_giou,
    compute_iou,
)
from multimodal_bbox_iou_grounder.cli import main


class TestMultimodalBBoxIoUGrounder(unittest.TestCase):
    def test_iou_giou_and_disjoint_boxes(self):
        a = BBox(0, 0, 10, 10)
        b = BBox(0, 0, 10, 10)
        self.assertAlmostEqual(compute_iou(a, b), 1.0)
        self.assertAlmostEqual(compute_giou(a, b), 1.0)

        far = BBox(20, 0, 30, 10)
        self.assertEqual(compute_iou(a, far), 0.0)
        # Enclosing box [0,0,30,10] area=300, union=200 -> giou = 0 - 100/300 = -1/3
        self.assertAlmostEqual(compute_giou(a, far), -1.0 / 3.0, places=5)
        self.assertAlmostEqual(compute_center_distance(a, far), 20.0, places=5)

    def test_duplicate_predictions_penalize_precision_and_map(self):
        ev = BBoxGroundingEvaluator()
        preds = [
            BBox(0, 0, 50, 50, label="icon", score=0.95, image_id="i1"),
            BBox(2, 2, 48, 48, label="icon", score=0.85, image_id="i1"),
        ]
        gts = [BBox(0, 0, 50, 50, label="icon", image_id="i1")]
        report = ev.evaluate_dataset(preds, gts)
        self.assertEqual(report.per_image["i1"].tp, 1)
        self.assertEqual(report.per_image["i1"].fp, 1)
        self.assertAlmostEqual(report.per_image["i1"].precision, 0.5)
        self.assertAlmostEqual(report.map_50, 1.0)  # Top-ranked prediction matches GT before duplicate FP

    def test_low_confidence_false_positive_before_match_lowers_map(self):
        ev = BBoxGroundingEvaluator()
        preds = [
            BBox(200, 200, 240, 240, label="btn", score=0.99, image_id="i1"),  # FP at top rank
            BBox(0, 0, 50, 50, label="btn", score=0.50, image_id="i1"),       # TP at rank 2
        ]
        gts = [BBox(0, 0, 50, 50, label="btn", image_id="i1")]
        report = ev.evaluate_dataset(preds, gts)
        self.assertAlmostEqual(report.map_50, 0.5, places=5)

    def test_box_factory_constructors_and_validation(self):
        b1 = BBox.from_xywh(10, 20, 30, 40)
        b2 = BBox.from_cxcywh(25, 40, 30, 40)
        self.assertAlmostEqual(compute_iou(b1, b2), 1.0)
        with self.assertRaises(ValueError):
            BBox(10, 10, 5, 20)

    def test_cli_runs_default_eval(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main([])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertAlmostEqual(out["map_50"], 1.0)

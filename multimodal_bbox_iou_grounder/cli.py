"""CLI for Multimodal BBox IoU Grounder."""
import argparse
import json
from dataclasses import asdict
from typing import List, Optional
from .core import BBoxGroundingEvaluator


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate multimodal VLM bounding-box predictions")
    parser.add_argument("--input-json", help="Path to JSON object with 'predictions' and 'ground_truths' arrays")
    args = parser.parse_args(argv)

    if args.input_json:
        with open(args.input_json, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        preds = data["predictions"]
        gts = data["ground_truths"]
    else:
        preds = [
            {"x1": 20, "y1": 30, "x2": 140, "y2": 80, "label": "button", "score": 0.96, "image_id": "ui_1"},
            {"x1": 200, "y1": 100, "x2": 360, "y2": 145, "label": "input", "score": 0.91, "image_id": "ui_1"},
        ]
        gts = [
            {"x1": 22, "y1": 32, "x2": 138, "y2": 78, "label": "button", "image_id": "ui_1"},
            {"x1": 202, "y1": 102, "x2": 358, "y2": 144, "label": "input", "image_id": "ui_1"},
        ]

    report = BBoxGroundingEvaluator().evaluate_dataset(preds, gts)
    print(json.dumps(asdict(report), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Evaluate selective ImageNet classification with a frozen ResNet-50."""

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean


WEIGHT_NAME = "IMAGENET1K_V1"


@dataclass(frozen=True)
class Sample:
    image: Path
    class_index: int


@dataclass(frozen=True)
class Prediction:
    confidence: float
    score: float
    correct: bool
    views: int


def read_manifest(path, image_root=None):
    root = path.parent if image_root is None else image_root
    groups = {"calibration": [], "test": []}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        if not {"path", "class_index", "split"}.issubset(rows.fieldnames or ()):
            raise ValueError("Manifest must contain path, class_index, and split columns.")
        for row in rows:
            split = (row["split"] or "").strip()
            entry = (row["path"] or "").strip()
            if split not in groups or not entry:
                raise ValueError(f"Line {rows.line_num}: missing path or invalid split.")
            try:
                label = int(row["class_index"] or "")
            except ValueError:
                raise ValueError(f"Line {rows.line_num}: class_index must be an integer.") from None
            if not 0 <= label < 1000:
                raise ValueError(f"Line {rows.line_num}: class_index must be in [0, 999].")
            image = (root / entry).resolve()
            if image in seen:
                raise ValueError(f"Line {rows.line_num}: image appears more than once.")
            if not image.is_file():
                raise ValueError(f"Line {rows.line_num}: image does not exist: {image}")
            seen.add(image)
            groups[split].append(Sample(image, label))
    if not all(groups.values()):
        raise ValueError("Both calibration and test splits must contain images.")
    return groups


def local_views(image):
    width, height = image.size
    crop_width = max(1, int(width * 0.8))
    crop_height = max(1, int(height * 0.8))
    return [
        image.crop((0, 0, crop_width, crop_height)),
        image.crop((width - crop_width, height - crop_height, width, height)),
    ]


class ResNet50Scorer:
    def __init__(self, device):
        import torch
        import torchvision
        from PIL import Image, ImageOps
        from torchvision.models import ResNet50_Weights, resnet50

        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Run with --device cpu instead.")
        weights = ResNet50_Weights[WEIGHT_NAME]
        self.transform = weights.transforms()
        self.torch = torch
        self.Image = Image
        self.ImageOps = ImageOps
        self.device = device
        self.model = resnet50(weights=weights).to(device).eval()
        self.environment = {
            "weights": f"ResNet50_Weights.{WEIGHT_NAME}",
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "device": device,
        }
        if device == "cuda":
            self.environment["gpu"] = torch.cuda.get_device_name()

    def predict(self, images):
        inputs = self.torch.stack([self.transform(image) for image in images]).to(self.device)
        with self.torch.inference_mode():
            return self.model(inputs).softmax(dim=1).cpu()

    def __call__(self, sample, review_below):
        with self.Image.open(sample.image) as source:
            image = self.ImageOps.exif_transpose(source).convert("RGB")
        probabilities = self.predict([image])[0]
        category = int(probabilities.argmax())
        confidence = float(probabilities[category])
        correct = category == sample.class_index
        if review_below is None or confidence > review_below:
            return Prediction(confidence, confidence, correct, 1)

        views = local_views(image)
        support = float(self.predict(views)[:, category].mean())
        return Prediction(confidence, min(confidence, support), correct, 1 + len(views))


def risk_summary(predictions, cutoff):
    accepted = [prediction for prediction in predictions if prediction.score >= cutoff]
    errors = sum(not prediction.correct for prediction in accepted)
    return {
        "accepted": len(accepted),
        "errors_among_accepted": errors,
        "coverage": len(accepted) / len(predictions),
        "selective_risk": errors / len(accepted) if accepted else None,
        "review_rate": mean(prediction.views > 1 for prediction in predictions),
        "mean_views": mean(prediction.views for prediction in predictions),
    }


def benchmark(groups, scorer, coverage, review_fraction):
    # Reuse the all-view scores on calibration only. Each test policy runs independently.
    calibration = [scorer(sample, 1.0) for sample in groups["calibration"]]
    confidence = [prediction.confidence for prediction in calibration]
    reviewed_scores = [prediction.score for prediction in calibration]
    route_count = math.ceil(review_fraction * len(calibration))
    route_cutoff = sorted(confidence)[route_count - 1]
    staged_scores = [
        prediction.score if prediction.confidence <= route_cutoff else prediction.confidence
        for prediction in calibration
    ]
    policies = (
        ("confidence_only", confidence, None),
        ("always_review", reviewed_scores, 1.0),
        ("staged_review", staged_scores, route_cutoff),
    )
    results = {}
    # This held-out rank diagnostic uses the same acceptance count for every policy.
    test_count = len(groups["test"])
    matched_count = math.ceil(coverage * test_count)
    accept_count = math.ceil(coverage * len(calibration))
    for name, scores, review_below in policies:
        accept_cutoff = sorted(scores, reverse=True)[accept_count - 1]
        predictions = [scorer(sample, review_below) for sample in groups["test"]]
        ranked = sorted(predictions, key=lambda prediction: prediction.score, reverse=True)
        matched_errors = sum(not prediction.correct for prediction in ranked[:matched_count])
        results[name] = {
            "matched_test_risk": matched_errors / matched_count,
            "acceptance_cutoff": accept_cutoff,
            "calibration_coverage": sum(score >= accept_cutoff for score in scores) / len(scores),
            **risk_summary(predictions, accept_cutoff),
        }
    return {
        "calibration_samples": len(calibration),
        "test_samples": test_count,
        "matched_test_accepted": matched_count,
        "matched_test_coverage": matched_count / test_count,
        "target_coverage": coverage,
        "target_review_fraction": review_fraction,
        "routing_cutoff": route_cutoff,
        "policies": results,
    }


def fraction(value):
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a number in (0, 1]") from None
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError("expected a number in (0, 1]")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="CSV with path, class_index, and split columns")
    parser.add_argument("--image-root", type=Path, help="base for relative image paths")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--coverage", type=fraction, default=0.95)
    parser.add_argument("--review-fraction", type=fraction, default=0.30)
    args = parser.parse_args()

    try:
        groups = read_manifest(args.manifest, args.image_root)
        scorer = ResNet50Scorer(args.device)
    except (OSError, ValueError, ImportError) as error:
        parser.error(str(error))
    report = benchmark(groups, scorer, args.coverage, args.review_fraction)
    print(json.dumps({"environment": scorer.environment, **report}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

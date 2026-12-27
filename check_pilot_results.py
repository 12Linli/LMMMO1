"""Check the recorded ResNet-50 pilot results against its manifest.

Offline, standard-library-only integrity check. It does not re-run the
model, download weights or images, or reconstruct per-image predictions:
the aggregate JSON cannot support that. It verifies that the manifest
splits and the recorded counts, coverages, risks, and view counts are
internally consistent.
"""

import argparse
import csv
import json
import math
import posixpath
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "results" / "resnet50_imagenet_pilot.json"
DEFAULT_MANIFEST = ROOT / "results" / "resnet50_imagenet_pilot_manifest.csv"
POLICIES = ("confidence_only", "always_review", "staged_review")
TOLERANCE = 1e-9


def _fail(message):
    raise ValueError(message)


def _require(mapping, field, where):
    if not isinstance(mapping, dict) or field not in mapping:
        _fail(f"{where}: missing field {field!r}.")
    return mapping[field]


def _count(value, field, where):
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(f"{where}: {field} must be an integer count, got {value!r}.")
    return value


def _number(value, field, where):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{where}: {field} must be a number, got {value!r}.")
    if not math.isfinite(value):
        _fail(f"{where}: {field} must be finite, got {value!r}.")
    return float(value)


def _close(actual, expected, field, where):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=TOLERANCE):
        _fail(f"{where}: {field} is {actual!r}, expected {expected!r}.")


def _integer_product(rate, total, field, where):
    """Return round(rate * total), failing unless it is a whole count."""
    product = rate * total
    rounded = round(product)
    if abs(product - rounded) > 1e-6:
        _fail(
            f"{where}: {field}={rate!r} over {total} samples does not "
            f"imply an integer count (got {product!r})."
        )
    return rounded


def read_manifest(manifest_path):
    """Return {'calibration': n, 'test': n} after validating every row."""
    counts = {"calibration": 0, "test": 0}
    seen = {}
    with Path(manifest_path).open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        if not {"path", "class_index", "split"}.issubset(rows.fieldnames or ()):
            _fail("manifest: must contain path, class_index, and split columns.")
        for row in rows:
            line = rows.line_num
            entry = (row["path"] or "").strip()
            split = (row["split"] or "").strip()
            if not entry:
                _fail(f"manifest line {line}: path is empty.")
            if split not in counts:
                _fail(f"manifest line {line}: invalid split {split!r}.")
            try:
                label = int((row["class_index"] or "").strip())
            except ValueError:
                _fail(f"manifest line {line}: class_index must be an integer.")
            if not 0 <= label < 1000:
                _fail(
                    f"manifest line {line}: class_index must be in "
                    f"[0, 999], got {label}."
                )
            normalized = posixpath.normpath(entry.replace("\\", "/"))
            if normalized in seen:
                previous = seen[normalized]
                if previous != split:
                    _fail(
                        f"manifest line {line}: path {entry!r} appears in "
                        f"both {previous} and {split} splits; splits must "
                        "be independent."
                    )
                _fail(f"manifest line {line}: duplicate path {entry!r}.")
            seen[normalized] = split
            counts[split] += 1
    if not all(counts.values()):
        _fail("manifest: both calibration and test splits must be non-empty.")
    return counts


def check_results(results_path=DEFAULT_RESULTS, manifest_path=DEFAULT_MANIFEST):
    """Validate the pilot JSON against the manifest; return a summary."""
    with Path(results_path).open(encoding="utf-8") as source:
        report = json.load(source)
    if not isinstance(report, dict):
        _fail("results: top level must be a JSON object.")

    calibration = _count(
        _require(report, "calibration_samples", "results"),
        "calibration_samples", "results")
    test = _count(
        _require(report, "test_samples", "results"), "test_samples", "results")
    if calibration <= 0 or test <= 0:
        _fail("results: calibration_samples and test_samples must be positive.")

    counts = read_manifest(manifest_path)
    if counts["calibration"] != calibration:
        _fail(
            f"manifest: {counts['calibration']} calibration rows, but "
            f"results record calibration_samples={calibration}."
        )
    if counts["test"] != test:
        _fail(
            f"manifest: {counts['test']} test rows, but results record "
            f"test_samples={test}."
        )

    target_coverage = _number(
        _require(report, "target_coverage", "results"),
        "target_coverage", "results")
    if not 0 < target_coverage <= 1:
        _fail("results: target_coverage must be in (0, 1].")
    target_review = _number(
        _require(report, "target_review_fraction", "results"),
        "target_review_fraction", "results")
    if not 0 < target_review <= 1:
        _fail("results: target_review_fraction must be in (0, 1].")
    routing_cutoff = _number(
        _require(report, "routing_cutoff", "results"),
        "routing_cutoff", "results")
    if not 0 <= routing_cutoff <= 1:
        _fail("results: routing_cutoff must be in [0, 1].")

    matched = _count(
        _require(report, "matched_test_accepted", "results"),
        "matched_test_accepted", "results")
    if not 0 < matched <= test:
        _fail("results: matched_test_accepted must be in [1, test_samples].")
    expected_matched = math.ceil(target_coverage * test)
    if matched != expected_matched:
        _fail(
            f"results: matched_test_accepted is {matched}, expected "
            f"ceil(target_coverage * test_samples) = {expected_matched}."
        )
    matched_coverage = _number(
        _require(report, "matched_test_coverage", "results"),
        "matched_test_coverage", "results")
    _close(matched_coverage, matched / test, "matched_test_coverage", "results")

    policies = _require(report, "policies", "results")
    if not isinstance(policies, dict):
        _fail("results: policies must be a JSON object.")
    summary = {}
    min_calibration_accepted = math.ceil(target_coverage * calibration)
    for name in POLICIES:
        where = f"policy {name}"
        policy = _require(policies, name, "results")
        if not isinstance(policy, dict):
            _fail(f"{where}: must be a JSON object.")

        accepted = _count(_require(policy, "accepted", where), "accepted", where)
        if not 0 <= accepted <= test:
            _fail(f"{where}: accepted must be in [0, test_samples].")
        errors = _count(
            _require(policy, "errors_among_accepted", where),
            "errors_among_accepted", where)
        if not 0 <= errors <= accepted:
            _fail(
                f"{where}: errors_among_accepted must be in "
                f"[0, accepted={accepted}], got {errors}."
            )

        coverage = _number(_require(policy, "coverage", where), "coverage", where)
        _close(coverage, accepted / test, "coverage", where)

        selective_risk = _require(policy, "selective_risk", where)
        if accepted == 0:
            if selective_risk is not None:
                _fail(f"{where}: selective_risk must be null when accepted is 0.")
        else:
            selective_risk = _number(selective_risk, "selective_risk", where)
            _close(selective_risk, errors / accepted, "selective_risk", where)

        review_rate = _number(
            _require(policy, "review_rate", where), "review_rate", where)
        if not 0 <= review_rate <= 1:
            _fail(f"{where}: review_rate must be in [0, 1].")
        reviewed = _integer_product(review_rate, test, "review_rate", where)
        if name == "confidence_only" and reviewed != 0:
            _fail(f"{where}: review_rate must be 0.")
        if name == "always_review" and reviewed != test:
            _fail(f"{where}: review_rate must be 1.")
        mean_views = _number(
            _require(policy, "mean_views", where), "mean_views", where)
        # Review adds two fixed crops, so each reviewed sample uses 3 views.
        _close(mean_views, 1 + 2 * review_rate, "mean_views", where)

        acceptance_cutoff = _number(
            _require(policy, "acceptance_cutoff", where),
            "acceptance_cutoff", where)
        if not 0 <= acceptance_cutoff <= 1:
            _fail(f"{where}: acceptance_cutoff must be in [0, 1].")
        calibration_coverage = _number(
            _require(policy, "calibration_coverage", where),
            "calibration_coverage", where)
        calibration_accepted = _integer_product(
            calibration_coverage, calibration, "calibration_coverage", where)
        if not min_calibration_accepted <= calibration_accepted <= calibration:
            _fail(
                f"{where}: calibration_coverage implies "
                f"{calibration_accepted} accepted calibration samples, "
                f"below the target minimum {min_calibration_accepted} "
                "or above the calibration size."
            )

        matched_risk = _number(
            _require(policy, "matched_test_risk", where),
            "matched_test_risk", where)
        if not 0 <= matched_risk <= 1:
            _fail(f"{where}: matched_test_risk must be in [0, 1].")
        matched_errors = _integer_product(
            matched_risk, matched, "matched_test_risk", where)
        if not 0 <= matched_errors <= matched:
            _fail(f"{where}: matched errors out of range.")

        summary[name] = {
            "accepted": accepted,
            "errors_among_accepted": errors,
            "matched_errors": matched_errors,
            "reviewed": reviewed,
        }

    return {
        "calibration_samples": calibration,
        "test_samples": test,
        "matched_test_accepted": matched,
        "policies": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS,
                        help="pilot results JSON (default: %(default)s)")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                        help="pilot manifest CSV (default: %(default)s)")
    args = parser.parse_args()
    try:
        summary = check_results(args.results, args.manifest)
    except (OSError, ValueError) as error:
        parser.exit(1, f"check_pilot_results: {error}\n")
    print(
        f"manifest: {summary['calibration_samples']} calibration + "
        f"{summary['test_samples']} test, no duplicate paths"
    )
    for name in POLICIES:
        policy = summary["policies"][name]
        print(
            f"{name}: accepted {policy['accepted']}/"
            f"{summary['test_samples']} at the calibrated threshold, "
            f"{policy['errors_among_accepted']} errors among accepted; "
            f"matched-coverage errors {policy['matched_errors']}/"
            f"{summary['matched_test_accepted']}"
        )
    print("pilot results are internally consistent")


if __name__ == "__main__":
    main()

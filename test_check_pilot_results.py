import copy
import csv
import json
import tempfile
from pathlib import Path
from unittest import TestCase

from check_pilot_results import check_results


def valid_report():
    return {
        "calibration_samples": 4,
        "test_samples": 4,
        "matched_test_accepted": 3,
        "matched_test_coverage": 0.75,
        "target_coverage": 0.75,
        "target_review_fraction": 0.5,
        "routing_cutoff": 0.5,
        "policies": {
            "confidence_only": {
                "matched_test_risk": 1 / 3,
                "acceptance_cutoff": 0.4,
                "calibration_coverage": 0.75,
                "accepted": 3,
                "errors_among_accepted": 1,
                "coverage": 0.75,
                "selective_risk": 1 / 3,
                "review_rate": 0,
                "mean_views": 1,
            },
            "always_review": {
                "matched_test_risk": 1 / 3,
                "acceptance_cutoff": 0.3,
                "calibration_coverage": 1.0,
                "accepted": 4,
                "errors_among_accepted": 2,
                "coverage": 1.0,
                "selective_risk": 0.5,
                "review_rate": 1,
                "mean_views": 3,
            },
            "staged_review": {
                "matched_test_risk": 0.0,
                "acceptance_cutoff": 0.35,
                "calibration_coverage": 0.75,
                "accepted": 3,
                "errors_among_accepted": 1,
                "coverage": 0.75,
                "selective_risk": 1 / 3,
                "review_rate": 0.5,
                "mean_views": 2.0,
            },
        },
    }


def valid_rows():
    return [
        ("val/a/1.JPEG", 1, "calibration"),
        ("val/a/2.JPEG", 1, "test"),
        ("val/b/1.JPEG", 2, "calibration"),
        ("val/b/2.JPEG", 2, "test"),
        ("val/c/1.JPEG", 3, "calibration"),
        ("val/c/2.JPEG", 3, "test"),
        ("val/d/1.JPEG", 4, "calibration"),
        ("val/d/2.JPEG", 4, "test"),
    ]


class CheckPilotResultsTests(TestCase):
    def run_check(self, report=None, rows=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        results = root / "pilot.json"
        manifest = root / "manifest.csv"
        results.write_text(json.dumps(valid_report() if report is None else report),
                           encoding="utf-8")
        with manifest.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["path", "class_index", "split"])
            writer.writerows(valid_rows() if rows is None else rows)
        return check_results(results, manifest)

    def test_committed_pilot_records_are_consistent(self):
        summary = check_results()
        self.assertEqual(summary["calibration_samples"], 256)
        self.assertEqual(summary["test_samples"], 256)
        self.assertEqual(
            [summary["policies"][name]["accepted"] for name in
             ("confidence_only", "always_review", "staged_review")],
            [251, 252, 252],
        )
        self.assertEqual(summary["matched_test_accepted"], 244)
        self.assertEqual(
            [summary["policies"][name]["matched_errors"] for name in
             ("confidence_only", "always_review", "staged_review")],
            [44, 44, 43],
        )

    def test_valid_temporary_fixture_passes(self):
        summary = self.run_check()
        self.assertEqual(summary["policies"]["staged_review"]["matched_errors"], 0)

    def test_duplicate_path_across_splits_fails(self):
        rows = valid_rows()
        rows[1] = (rows[0][0], 1, "test")
        with self.assertRaisesRegex(ValueError, "duplicate|both"):
            self.run_check(rows=rows)

    def test_label_out_of_range_fails(self):
        rows = valid_rows()
        rows[0] = (rows[0][0], 1000, "calibration")
        with self.assertRaisesRegex(ValueError, "class_index"):
            self.run_check(rows=rows)

    def test_split_count_mismatch_fails(self):
        report = valid_report()
        report["test_samples"] = 5
        with self.assertRaisesRegex(ValueError, "test"):
            self.run_check(report=report)

    def test_coverage_formula_mismatch_fails(self):
        report = valid_report()
        report["policies"]["staged_review"]["coverage"] = 0.5
        with self.assertRaisesRegex(ValueError, "coverage"):
            self.run_check(report=report)

    def test_selective_risk_formula_mismatch_fails(self):
        report = valid_report()
        report["policies"]["staged_review"]["selective_risk"] = 0.25
        with self.assertRaisesRegex(ValueError, "selective_risk"):
            self.run_check(report=report)

    def test_mean_views_formula_mismatch_fails(self):
        report = valid_report()
        report["policies"]["staged_review"]["mean_views"] = 1.5
        with self.assertRaisesRegex(ValueError, "mean_views"):
            self.run_check(report=report)

    def test_missing_field_fails(self):
        report = valid_report()
        del report["policies"]["always_review"]["accepted"]
        with self.assertRaisesRegex(ValueError, "accepted"):
            self.run_check(report=report)

    def test_errors_above_accepted_fails(self):
        report = copy.deepcopy(valid_report())
        policy = report["policies"]["confidence_only"]
        policy["errors_among_accepted"] = 4
        policy["selective_risk"] = 4 / 3
        with self.assertRaisesRegex(ValueError, "errors_among_accepted"):
            self.run_check(report=report)

    def test_matched_risk_must_imply_integer_errors(self):
        report = valid_report()
        report["policies"]["staged_review"]["matched_test_risk"] = 0.5
        with self.assertRaisesRegex(ValueError, "matched"):
            self.run_check(report=report)

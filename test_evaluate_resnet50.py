from unittest import TestCase

from evaluate_resnet50 import Prediction, benchmark, risk_summary


class SelectiveClassificationTests(TestCase):
    def test_freezes_thresholds_and_runs_only_requested_test_views(self):
        # The low-confidence calibration example sets the routing threshold.
        # The first test example triggers staged review and the second skips it.
        samples = {
            "calibration": [(0.4, 0.2, False), (0.9, 0.8, True)],
            "test": [(0.3, 0.1, False), (0.8, 0.2, True)],
        }
        calls = []

        def score(sample, review_below):
            confidence, reviewed_score, correct = sample
            review = review_below is not None and confidence <= review_below
            calls.append((sample, review))
            return Prediction(confidence, reviewed_score if review else confidence, correct, 3 if review else 1)

        report = benchmark(samples, score, coverage=0.5, review_fraction=0.5)
        policies = report["policies"]
        self.assertEqual(report["routing_cutoff"], 0.4)
        self.assertEqual(report["matched_test_accepted"], 1)
        self.assertEqual(policies["staged_review"]["matched_test_risk"], 0)
        self.assertEqual(policies["staged_review"]["acceptance_cutoff"], 0.9)
        self.assertEqual(policies["confidence_only"]["mean_views"], 1)
        self.assertEqual(policies["always_review"]["mean_views"], 3)
        self.assertEqual(policies["staged_review"]["mean_views"], 2)
        self.assertEqual(calls[-2:], [(samples["test"][0], True), (samples["test"][1], False)])

    def test_tied_scores_are_accepted_and_risk_is_conditional_on_acceptance(self):
        summaries = risk_summary([
            Prediction(0.75, 0.5, True, 3),
            Prediction(0.65, 0.5, False, 3),
            Prediction(0.25, 0.25, False, 1),
        ], cutoff=0.5)
        self.assertEqual(summaries["accepted"], 2)
        self.assertEqual(summaries["errors_among_accepted"], 1)
        self.assertAlmostEqual(summaries["coverage"], 2 / 3)
        self.assertEqual(summaries["selective_risk"], 0.5)

    def test_empty_accepted_set_has_undefined_risk(self):
        summaries = risk_summary([Prediction(0.1, 0.1, False, 1)], cutoff=0.5)
        self.assertEqual(summaries["coverage"], 0)
        self.assertIsNone(summaries["selective_risk"])

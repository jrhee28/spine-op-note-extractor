"""Tests for the learned review flag, flag explanations and the ask-one-question step."""

import unittest
from collections import Counter

from spinecode.flagging import (FEATURES, LogisticFlagger, OUT_OF_SET, area_under_curve, auroc, coverage_curve,
                                leave_one_out, note_features)
from spinecode.pipeline import explain, run_note


class TestFlagging(unittest.TestCase):
    def test_auroc(self):
        self.assertEqual(auroc([0.9, 0.8, 0.1, 0.2], [True, True, False, False]), 1.0)
        self.assertEqual(auroc([0.1, 0.2, 0.9, 0.8], [True, True, False, False]), 0.0)

    def test_coverage_curve_drops_riskiest_first(self):
        curve = coverage_curve([0.9, 0.1, 0.2], [False, True, True])
        self.assertEqual(curve[0], (1.0, 2 / 3))
        self.assertEqual(curve[1], (2 / 3, 1.0))
        self.assertGreater(area_under_curve(curve), 0.8)

    def test_learns_an_obvious_signal(self):
        X = [[m, 0, 0, 0, 0, 1, 0] for m in (-0.1, -0.2, -5, -6, -0.3, -7, -8, -0.15)]
        y = [1.0 if x[0] > -1 else 0.0 for x in X]
        model = LogisticFlagger().fit(X, y)
        self.assertGreater(model.risk([-0.1, 0, 0, 0, 0, 1, 0]), model.risk([-9, 0, 0, 0, 0, 1, 0]))
        self.assertEqual(len(leave_one_out(X, y)), len(X))

    def test_features(self):
        f = note_features({"margin": "0.5", "run_agreement": "0.6", "n_runs": "5", "n_edits": "10",
                           "n_uncertain": "2", "codes": "22551; 22845"}, "C5-C6 ACDF with corpectomy at C5")
        self.assertEqual(set(f), set(FEATURES))
        self.assertEqual(f["out_of_set_terms"], 1.0)
        self.assertAlmostEqual(f["disagreement"], 0.4)

    def test_trigger_ignores_benign_mentions(self):
        self.assertFalse(OUT_OF_SET.search("No hematoma was seen. Local bone graft was used instead of iliac crest."))


class TestExplain(unittest.TestCase):
    def test_explanation_names_the_choice(self):
        text = explain(Counter({"22551": 1, "22853": 1}), Counter({"22551": 1}), 0.4, 3, 5, ["interbody_device C5-C6 0.60"])
        self.assertIn("chose 22853 over nothing", text)
        self.assertIn("2 of 5", text)
        self.assertIn("interbody_device C5-C6", text)

    def test_disagreeing_runs_explained(self):
        base = {"SpineLevels": "C5 | C6", "AnyFusion": "C5 | C6", "SurgicalApproachAnterior": "C5 | C6",
                "ACDF": "C5 | C6", "AnteriorPlate": "C5 | C6", "PatientPositionSupine": "YES"}
        runs = [dict(base, InterbodyDevice="C5 | C6"), dict(base), dict(base, InterbodyDevice="C5 | C6"), dict(base)]
        result = run_note("x", runs)
        self.assertTrue(result.flagged)
        self.assertIn("22853", result.flag_reason)
        self.assertLess(result.run_agreement, 1.0)


if __name__ == "__main__":
    unittest.main()


class TestQuestions(unittest.TestCase):
    def worlds(self):
        from spinecode.codes import facts_to_codes
        from spinecode.facts import Facts
        a = Facts(acdf={"C5-C6"}, interbody_device={"C5-C6"}, anterior_plate={"C5", "C6"})
        b = Facts(acdf={"C5-C6"}, anterior_plate={"C5", "C6"})
        return [(a, facts_to_codes(a))] * 5 + [(b, facts_to_codes(b))] * 5

    def test_picks_the_question_that_splits_the_worlds(self):
        from spinecode.questions import best_question
        q, value = best_question(self.worlds())
        self.assertEqual(q, ("interbody_device", "C5-C6"))
        self.assertAlmostEqual(value, 0.5)

    def test_answer_conditions_the_worlds(self):
        from spinecode.questions import apply_answer, decide
        worlds = apply_answer(self.worlds(), ("interbody_device", "C5-C6"), False)
        codes, _ = decide(worlds)
        self.assertNotIn("22853", codes)

    def test_unexpected_answer_sets_the_fact(self):
        from spinecode.questions import apply_answer, decide
        worlds = apply_answer(self.worlds(), ("decompression_full", "L4-L5"), True)
        codes, _ = decide(worlds)
        self.assertIn("63047", codes)

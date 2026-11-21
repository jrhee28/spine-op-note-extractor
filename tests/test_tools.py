"""Tests for the label tools (agreement) and the held-out / stress-test builders' outputs."""

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from label_agreement import agreement, cohens_kappa  # noqa: E402


class TestAgreement(unittest.TestCase):
    def test_kappa(self):
        self.assertAlmostEqual(cohens_kappa([1, 1, 0, 0], [1, 1, 0, 0]), 1.0)
        self.assertAlmostEqual(cohens_kappa([1, 0, 1, 0], [0, 1, 0, 1]), -1.0)

    def test_agreement_lists_disagreements(self):
        a = pd.DataFrame([{"uid": "x", "gold_codes": "22551; 22853", "acdf": "C5-C6"}]).fillna("")
        b = pd.DataFrame([{"uid": "x", "gold_codes": "22551", "acdf": "C5-C6"}]).fillna("")
        summary, diffs = agreement(a, b)
        self.assertEqual(summary["code set exact agreement"], 0.0)
        self.assertTrue(any("codes" in d for d in diffs))


class TestDataFiles(unittest.TestCase):
    def test_stress_test_matches_generator(self):
        from spinecode.synthetic import MESSINESS, generate
        notes = pd.read_csv(ROOT / "data" / "stress_test.csv")
        regenerated = generate(len(notes), 2026, "test", MESSINESS, prefix="stress")
        self.assertEqual(list(notes["op_note"]), [n.text for n in regenerated])

    def test_heldout_labels_cover_every_note(self):
        notes = pd.read_csv(ROOT / "data" / "heldout_set.csv")
        labels = pd.read_csv(ROOT / "data" / "heldout_labels.csv")
        self.assertEqual(set(notes["uid"]), set(labels["uid"]))
        self.assertFalse(labels["gold_codes"].isna().any())


if __name__ == "__main__":
    unittest.main()

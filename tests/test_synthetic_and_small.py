"""Tests for the synthetic note generator and the small trained extractor (no API key needed)."""

import unittest

from spinecode.codes import facts_to_codes, format_codes, rule_violations
from spinecode.facts import Facts
from spinecode.small_extractor import SmallExtractor, segments, training_examples, vertebrae_in
from spinecode.synthetic import MESSINESS, PHRASES, generate, to_frames


class TestGenerator(unittest.TestCase):
    def test_deterministic(self):
        a = [n.text for n in generate(20, 5, "test", MESSINESS)]
        b = [n.text for n in generate(20, 5, "test", MESSINESS)]
        self.assertEqual(a, b)

    def test_gold_codes_obey_rules(self):
        for n in generate(200, 3, "train"):
            self.assertEqual(rule_violations(facts_to_codes(n.facts)), [], n.text)

    def test_ambiguous_notes_never_name_the_interspace(self):
        for n in generate(60, 11, "test", ["lone_vertebra_ambiguous"]):
            truth = n.facts.decompression_full | n.facts.decompression_partial
            for space in truth:
                self.assertNotIn(space, n.text)
            self.assertTrue(n.ambiguous)

    def test_recoverable_notes_name_the_interspace(self):
        for n in generate(30, 12, "test", ["lone_vertebra_recoverable"]):
            truth = n.facts.decompression_full | n.facts.decompression_partial
            self.assertTrue(any(space in n.text for space in truth), n.text)

    def test_contradiction_overstates_the_list(self):
        for n in generate(30, 13, "test", ["contradiction"]):
            listed = n.text.split("ANESTHESIA")[0].split("PROCEDURES PERFORMED:")[1]
            self.assertGreater(len(vertebrae_in(listed)), len(set().union(*[
                {v for s in sp for v in s.split("-")} for sp in (n.facts.fused(), n.facts.decompression_full) if sp])) - 1)

    def test_phrase_pools_are_disjoint(self):
        for key, pool in PHRASES.items():
            self.assertFalse(set(pool[0::2]) & set(pool[1::2]), key)

    def test_frames(self):
        notes, labels = to_frames(generate(9, 1, "test", MESSINESS))
        self.assertEqual(list(notes.columns[:2]), ["uid", "op_note"])
        self.assertIn("gold_codes", labels)


class TestSmallExtractor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = SmallExtractor().fit(training_examples(generate(400, 7, "train")), epochs=4)

    def test_segments_track_sections(self):
        segs = segments("PROCEDURE PERFORMED:\nL4-L5 TLIF.\nDESCRIPTION OF PROCEDURE:\nScrews were placed at L4 and L5.")
        self.assertEqual(segs, [("procedure", "L4-L5 TLIF."), ("narrative", "Screws were placed at L4 and L5.")])

    def test_vertebrae_in_handles_shorthand_and_ranges(self):
        self.assertEqual(vertebrae_in("C5/6"), {"C5", "C6"})
        self.assertEqual(vertebrae_in("L4 through S1"), {"L4", "L5", "S1"})

    def test_reads_a_simple_tlif_note(self):
        note = ("PROCEDURES PERFORMED:\n1. L4-L5 transforaminal lumbar interbody fusion.\n"
                "2. Pedicle screw fixation, L4 and L5.\nDESCRIPTION OF PROCEDURE:\nThe patient was placed prone.")
        row = self.model.extract(note)
        self.assertIn("L4", row.get("TLIF", ""))
        self.assertIn("L5", row.get("InstrumentedFusion", ""))

    def test_save_and_load(self):
        import os
        import tempfile

        path = os.path.join(tempfile.mkdtemp(), "m.json")
        self.model.save(path)
        loaded = SmallExtractor.load(path)
        note = "PROCEDURE:\nC5-C6 anterior cervical discectomy and fusion."
        self.assertEqual(loaded.extract(note).get("ACDF"), self.model.extract(note).get("ACDF"))


if __name__ == "__main__":
    unittest.main()

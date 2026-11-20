"""Unit tests for the reasoning layer (no API key needed).

    python -m unittest discover tests
"""

import math
import unittest
from collections import Counter

from spinecode import coding_csp
from spinecode.codes import facts_to_codes, format_codes, parse_codes, rule_violations
from spinecode.consistency import repair
from spinecode.csp import WeightedCSP, solve
from spinecode.facts import Facts, parse_interspaces, vertebra_count
from spinecode.interspaces import (DECOMPRESSION_PARAMS, V1_FUSION_PARAMS, interspace_joint, interspace_posteriors,
                                    naive_interspace_posteriors)
from spinecode.keywords import extract
from spinecode.levels import adjacent_interspaces, contiguous_interspaces
from spinecode.pipeline import PipelineConfig, run_note

TLIF_NOTE = """PREOPERATIVE DIAGNOSIS: L4-L5 and L5-S1 degenerative disk disease.
PROCEDURE:
1. Left L4-L5 and L5-S1 Transforaminal Lumbar Interbody Fusion (TLIF).
2. L4 to S1 fixation (Danek M8 system).
3. Right posterolateral L4 to S1 fusion.
4. Placement of intervertebral prosthetic device (Danek Capstone spacers L4-L5 and L5-S1).
INDICATIONS: The patient is a 37-year-old male..."""


class TestLevels(unittest.TestCase):
    def test_contiguous(self):
        self.assertEqual(contiguous_interspaces({"L4", "L5", "S1"}), ["L4-L5", "L5-S1"])

    def test_adjacent(self):
        self.assertEqual(adjacent_interspaces({"L4"}), ["L3-L4", "L4-L5"])

    def test_parse_interspaces(self):
        self.assertEqual(parse_interspaces("L4-5, L5-S1 | C5-C6"), {"L4-L5", "L5-S1", "C5-C6"})

    def test_vertebra_count_skips_l6(self):
        self.assertEqual(vertebra_count({"L4", "S1"}), 3)


class TestCodes(unittest.TestCase):
    def test_two_level_tlif_with_plf(self):
        f = Facts(posterior_interbody={"L4-L5", "L5-S1"}, posterolateral={"L4-L5", "L5-S1"},
                  interbody_device={"L4-L5", "L5-S1"}, posterior_instrumented={"L4", "L5", "S1"},
                  decompression_partial={"L4-L5", "L5-S1"})
        self.assertEqual(format_codes(facts_to_codes(f)), "22633; 22634; 22842; 22853 x2")

    def test_plf_with_decompression(self):
        f = Facts(posterolateral={"L4-L5"}, decompression_full={"L4-L5"})
        self.assertEqual(format_codes(facts_to_codes(f)), "22612; 63047")

    def test_two_level_acdf_with_plate(self):
        f = Facts(acdf={"C5-C6", "C6-C7"}, interbody_device={"C5-C6", "C6-C7"}, anterior_plate={"C5", "C6", "C7"})
        self.assertEqual(format_codes(facts_to_codes(f)), "22551; 22552; 22845; 22853 x2")

    def test_rule_violations(self):
        self.assertTrue(rule_violations(parse_codes("22634; 22853 x3")))
        self.assertEqual(rule_violations(parse_codes("22633; 22634; 22853 x2")), [])

    def test_parse_codes(self):
        self.assertEqual(parse_codes("+22614, 63047-51; 22853 X 2"), Counter({"22614": 1, "63047": 1, "22853": 2}))


class TestCodeSetV2(unittest.TestCase):
    """Codes added after the first full run (the four notes the first code set could not express)."""

    def test_transpedicular(self):
        self.assertEqual(format_codes(facts_to_codes(Facts(transpedicular_decompression={"L3-L4"}))), "63056")

    def test_reexploration_replaces_laminotomy(self):
        f = Facts(reexploration_decompression={"L4-L5"}, decompression_partial={"L4-L5"})
        self.assertEqual(format_codes(facts_to_codes(f)), "63042")

    def test_cervical_arthroplasty_two_levels(self):
        f = Facts(cervical_arthroplasty={"C5-C6", "C6-C7"})
        self.assertEqual(format_codes(facts_to_codes(f)), "22856; 22858")

    def test_hardware_removal_with_acdf(self):
        f = Facts(acdf={"C2-C3", "C3-C4"}, anterior_plate={"C2", "C3", "C4"}, anterior_hardware_removal={"C4", "C5"})
        self.assertEqual(format_codes(facts_to_codes(f)), "22551; 22552; 22845; 22855")

    def test_new_addons_need_primaries(self):
        self.assertEqual(len(rule_violations(parse_codes("63057; 63044; 22858"))), 3)


class TestCSP(unittest.TestCase):
    def test_solver_finds_best_and_second(self):
        csp = WeightedCSP()
        csp.add_variable("a", [0, 1])
        csp.add_variable("b", [0, 1])
        csp.add_factor(["a"], lambda a: 0.0 if a else 2.0)
        csp.add_factor(["a", "b"], lambda a, b: math.inf if a and not b else 0.0)
        results = solve(csp, k=2)
        self.assertEqual(results[0][1], {"a": 1, "b": 1})
        self.assertAlmostEqual(results[1][0], 2.0)

    def test_coding_csp_fixes_orphan_addon(self):
        # Marginals say 22634 likely but 22633 unlikely: the CSP must not output 22634 alone.
        marginals = {"22633": Counter({0: 0.6, 1: 0.4}), "22634": Counter({1: 0.9, 0: 0.1})}
        codes, margin = coding_csp.decide(marginals)
        self.assertEqual(rule_violations(codes), [])

    def test_repair_code_set_removes_violations(self):
        fixed = coding_csp.repair_code_set(parse_codes("22634; 22853 x3; 22842; 22845; 99999"))
        self.assertEqual(rule_violations(fixed), [])
        clean = parse_codes("22633; 22634; 22842; 22853 x2")
        self.assertEqual(coding_csp.repair_code_set(clean), clean)


class TestRepair(unittest.TestCase):
    def test_tlif_level_added_to_fusion(self):
        fixed, edits = repair({"TLIF": "L4 | L5", "AnyFusion": "L4", "SpineLevels": "L4 | L5",
                               "SurgicalApproachPosterior": "L4 | L5", "PatientPositionProne": "YES"})
        self.assertIn("L5", fixed["AnyFusion"])
        self.assertEqual(edits, ["added L5 to AnyFusion"])

    def test_acdf_cannot_be_lumbar(self):
        fixed, _ = repair({"ACDF": "L4", "SpineLevels": "L4", "PatientPositionSupine": "YES"})
        self.assertEqual(fixed["ACDF"], "")


class TestBayesNet(unittest.TestCase):
    def test_fusion_vertebrae_to_interspaces(self):
        post = interspace_posteriors([{"L4", "L5", "S1"}] * 3)
        self.assertGreater(post["L4-L5"], 0.9)
        self.assertGreater(post["L5-S1"], 0.9)
        self.assertLess(post["L3-L4"], 0.1)

    def test_single_vertebra_decompression_is_ambiguous(self):
        post = interspace_posteriors([{"L4"}], DECOMPRESSION_PARAMS)
        self.assertAlmostEqual(post["L3-L4"], post["L4-L5"], delta=0.05)
        self.assertGreater(post["L3-L4"], 0.25)

    def test_contiguous_block_prior_keeps_the_middle_level(self):
        # four listed vertebrae are three fused interspaces, not two separate fusions
        post = interspace_posteriors([{"C3", "C4", "C5", "C6"}])
        self.assertGreater(post["C4-C5"], 0.9)
        v1 = interspace_posteriors([{"C3", "C4", "C5", "C6"}], V1_FUSION_PARAMS)
        self.assertLess(v1["C4-C5"], 0.5)

    def test_joint_keeps_a_lone_vertebra_to_one_interspace(self):
        joint = dict(interspace_joint([{"L4"}], DECOMPRESSION_PARAMS))
        self.assertLess(joint.get(frozenset({"L3-L4", "L4-L5"}), 0.0), 0.1)

    def test_naive_reading_takes_the_interspace_below(self):
        self.assertEqual(naive_interspace_posteriors([{"L4"}, {"L4", "L5"}]), {"L4-L5": 1.0})
        self.assertEqual(naive_interspace_posteriors([{"L4", "L5", "S1"}, set()]), {"L4-L5": 0.5, "L5-S1": 0.5})


class TestLearning(unittest.TestCase):
    def test_fit_recovers_clean_reporting(self):
        from spinecode.learn import add, fit, note_statistics
        run = {"ACDF": "C5 | C6", "SurgicalApproachAnterior": "C5 | C6", "AnyFusion": "C5 | C6", "SpineLevels": "C5 | C6"}
        gold = {"acdf": "C5-C6"}
        stats = note_statistics([run] * 5, gold)
        fusion, _ = fit(add(stats, stats))
        self.assertGreater(fusion.q, 0.8)
        self.assertLess(fusion.leak, 0.05)

    def test_anterior_plate_is_not_posterior_hardware(self):
        # the extractor put an anterior plate under posterior instrumentation; repair removes it
        run = {"ACDF": "C5 | C6", "SurgicalApproachAnterior": "C5 | C6", "AnyFusion": "C5 | C6", "SpineLevels": "C5 | C6",
               "InstrumentedFusion": "C5 | C6", "AnteriorPlate": "C5 | C6", "AnyDecompression": "C5 | C6",
               "PatientPositionSupine": "YES"}
        result = run_note("x", [run] * 5)
        self.assertEqual(format_codes(result.codes), "22551; 22845")
        self.assertFalse(result.flagged)


class TestKeywordBaseline(unittest.TestCase):
    def test_tlif_note(self):
        self.assertEqual(format_codes(facts_to_codes(extract(TLIF_NOTE))), "22633; 22634; 22842; 22853 x2")


class TestPipeline(unittest.TestCase):
    def run_like(self, **fields):
        base = {"SpineLevels": "L4 | L5 | S1", "AnyFusion": "L4 | L5 | S1", "SurgicalApproachPosterior": "L4 | L5 | S1",
                "TLIF": "L4 | L5 | S1", "PosterolateralFusion": "L4 | L5 | S1", "InterbodyDevice": "L4 | L5 | S1",
                "InstrumentedFusion": "L4 | L5 | S1", "PatientPositionProne": "YES"}
        base.update(fields)
        return base

    def test_agreeing_runs(self):
        result = run_note("x", [self.run_like() for _ in range(5)])
        self.assertEqual(format_codes(result.codes), "22633; 22634; 22842; 22853 x2")
        self.assertFalse(result.flagged)

    def test_disagreeing_runs_get_flagged(self):
        runs = [self.run_like(), self.run_like(PosterolateralFusion=""),
                self.run_like(), self.run_like(PosterolateralFusion=""), self.run_like(PosterolateralFusion="")]
        result = run_note("x", runs)
        self.assertEqual(rule_violations(result.codes), [])
        self.assertTrue(result.flagged)

    def test_no_bayes_net_ablation_runs(self):
        result = run_note("x", [self.run_like() for _ in range(3)], PipelineConfig(use_bayes_net=False))
        self.assertEqual(format_codes(result.codes), "22633; 22634; 22842; 22853 x2")


if __name__ == "__main__":
    unittest.main()

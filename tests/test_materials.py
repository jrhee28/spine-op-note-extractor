"""The device-or-bone-graft check on the note's own words."""

import unittest

from spinecode.materials import drop_graft_devices, implant_material
from spinecode.pipeline import run_note


class MaterialTest(unittest.TestCase):
    def test_classifies_implants(self):
        self.assertEqual(implant_material("ACDF C5-C6 with an 8 mm corticocancellous allograft spacer."), "graft")
        self.assertEqual(implant_material("A #7 machine bone implant was tapped into the disk space."), "graft")
        self.assertEqual(implant_material("TLIF L4-L5 with a PEEK cage packed with allograft."), "synthetic")
        self.assertEqual(implant_material("TLIF L4-5 with Tritanium spacer and allograft."), "synthetic")
        self.assertEqual(implant_material("Placement of intervertebral prosthetic device (Capstone spacers)."), "synthetic")
        self.assertEqual(implant_material("Posterolateral fusion with local bone graft."), "none")   # no spacer: not an interbody implant
        self.assertEqual(implant_material("The patient was placed prone."), "none")
        self.assertEqual(implant_material("A 10 mm spacer was placed in the disc space."), "unknown")

    def test_billing_lines_are_ignored(self):
        note = ("CPT code 22851: Application of prosthetic interbody fusion device, C5-C6.\n"
                "The structural allograft was two pieces of pre-machined corticocancellous bone placed in the disc space.")
        self.assertEqual(implant_material(note), "graft")

    def test_pipeline_drops_device_only_for_grafts(self):
        run = {"ACDF": "C5 | C6", "AnyFusion": "C5 | C6", "InterbodyDevice": "C5 | C6", "AnteriorPlate": "C5 | C6",
               "SurgicalApproachAnterior": "C5 | C6", "SpineLevels": "C5 | C6", "PatientPositionSupine": "YES"}
        graft = "ACDF C5-C6 with a corticocancellous allograft spacer and an anterior plate."
        cage = "ACDF C5-C6 with a PEEK cage and an anterior plate."
        self.assertNotIn("22853", run_note("g", [run] * 3, note=graft).codes)
        self.assertIn("22853", run_note("c", [run] * 3, note=cage).codes)
        self.assertIn("22853", run_note("n", [run] * 3).codes)            # no note text: trust the extractor
        self.assertNotIn("22853", run_note("x", [run] * 3, note="Anterior diskectomy and fusion at C5-C6 with a plate.").codes)
        _, edits = drop_graft_devices([run], graft)
        self.assertIn("bone graft spacer", edits[0])


if __name__ == "__main__":
    unittest.main()

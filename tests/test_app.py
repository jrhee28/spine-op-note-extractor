"""The web app: coding a note with the local reader, answering a question, logging a review."""

import unittest
from collections import Counter

from fastapi.testclient import TestClient

from app import explain, server
from spinecode.facts import Facts


class AppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(server.app)
        cls.examples = cls.client.get("/api/examples").json()

    def test_page_and_examples(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertTrue(self.examples and all(e["note"] for e in self.examples))

    def test_code_with_local_reader(self):
        note = next(e for e in self.examples if e["id"] == "mts-0277")["note"]
        r = self.client.post("/api/code", json={"note": note, "reader": "local"}).json()
        self.assertIn(r["status"], {"ready", "review"})
        self.assertNotEqual(r["confidence"]["level"], "high")  # one local read never claims high confidence
        for row in r["codes"]:
            self.assertTrue(row["description"])

    def test_short_note_rejected(self):
        self.assertEqual(self.client.post("/api/code", json={"note": "too short", "reader": "local"}).status_code, 422)

    def test_answer_needs_open_question(self):
        self.assertEqual(self.client.post("/api/answer", json={"session": "nope", "answer": True}).status_code, 404)

    def test_source_sentence_and_flag_reason(self):
        note = "PROCEDURE: 1. Left L4-L5 TLIF. 2. Placement of PEEK cage at L4-L5.\nThe wound was closed."
        self.assertIn("cage", explain.source_sentence(note, "interbody_device", {"L4-L5"}))
        reason = explain.flag_reason(Counter({"22551": 1, "22853": 1}), Counter({"22551": 1}))
        self.assertIn("22853", reason)

    def test_rows_explain_each_code(self):
        facts = Facts(acdf={"C5-C6"}, anterior_plate={"C5", "C6"})
        rows = explain.code_rows(Counter({"22551": 1, "22845": 1}), facts, "Anterior cervical discectomy and fusion C5-C6 with plate.")
        self.assertIn("ACDF at C5-C6", rows[0]["basis"])
        self.assertTrue(rows[1]["description"][0].isupper())


if __name__ == "__main__":
    unittest.main()

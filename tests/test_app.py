"""The web app: sign-in, coding a note, caps, the budget, the usage page, and that note text is never stored.

Runs on a temporary SQLite file. To run the same tests on Postgres: TEST_DATABASE_URL=postgresql://... python -m unittest tests.test_app
"""

import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path

_tmp = tempfile.mkdtemp()
os.environ.update(DATA_DIR=_tmp, APP_SECRET="test-secret-for-unit-tests", ADMIN_CODE="ADM-TESTTEST")
os.environ["DATABASE_URL"] = os.environ.get("TEST_DATABASE_URL", "")   # set TEST_DATABASE_URL to run on Postgres

from fastapi.testclient import TestClient  # noqa: E402

from app import auth, config, explain, server, store, usage  # noqa: E402
from spinecode.facts import Facts  # noqa: E402

config.reload()
auth.ensure_admin()
NOTE = ("PROCEDURE: 1. Left L4-L5 transforaminal lumbar interbody fusion (TLIF). 2. Placement of PEEK cage at L4-L5. "
        "3. Pedicle screw fixation L4 to L5.\nThe patient was placed prone. UNIQUE-MARKER-TEXT appears in this note only.")
FAKE_ROW = {"TLIF": "L4 | L5", "InterbodyDevice": "L4 | L5", "InstrumentedFusion": "L4 | L5", "AnyFusion": "L4 | L5",
            "SurgicalApproachPosterior": "L4 | L5", "SpineLevels": "L4 | L5"}


def client(code=None):
    c = TestClient(server.app)
    if code:
        assert c.post("/api/login", json={"code": code}).status_code == 200
    return c


def run(c, reader="cloud", note=NOTE):
    with c.stream("POST", "/api/code", json={"note": note, "reader": reader}) as res:
        if res.status_code != 200:
            res.read()
            return res.status_code, res.json()
        events = [json.loads(line) for line in res.iter_lines() if line]
    return 200, events


class AppTest(unittest.TestCase):
    def setUp(self):
        self.proxy = {"spend": 5.0, "max_budget": 60.0}
        usage.fetch_proxy_info = lambda: self.proxy
        usage._cache.update(at=0.0, value=None)
        server._read_once = lambda text: (dict(FAKE_ROW), "fake-model", 1000, 200)
        server._busy.clear()
        auth._tries.clear()
        for table in ("notes", "llm_calls", "reviews", "meta", "study"):
            store.run(f"DELETE FROM {table}")
        store.run("DELETE FROM access_codes WHERE is_admin = 0")
        _, self.code = auth.create_code("Tester", daily_cap=2, total_cap=3)

    # ---- access ----
    def test_pages_need_a_code(self):
        c = client()
        self.assertEqual(c.get("/", follow_redirects=False).status_code, 303)
        self.assertEqual(c.get("/admin", follow_redirects=False).status_code, 303)
        for url in ("/api/me", "/api/examples", "/api/codeset", "/api/admin/summary"):
            self.assertEqual(c.get(url).status_code, 401)
        self.assertEqual(c.post("/api/code", json={"note": NOTE}).status_code, 401)

    def test_login_good_bad_disabled(self):
        self.assertEqual(client().post("/api/login", json={"code": "NOPE-0000"}).status_code, 401)
        c = client(self.code.lower().replace("-", " "))            # case and separators do not matter
        self.assertEqual(c.get("/api/me").json()["label"], "Tester")
        self.assertEqual(c.get("/api/admin/summary").status_code, 403)
        store.set_code_active(store.one("SELECT id FROM access_codes WHERE label = 'Tester'")["id"], False)
        self.assertEqual(c.get("/api/me").status_code, 401)        # an open session ends when the code is turned off
        self.assertEqual(client().post("/api/login", json={"code": self.code}).status_code, 401)

    def test_login_rate_limit_and_tampered_cookie(self):
        c = client()
        codes = [c.post("/api/login", json={"code": "NOPE-0000"}).status_code for _ in range(12)]
        self.assertEqual(codes[-1], 429)
        self.assertIsNone(auth.read_token("1.9999999999.deadbeef"))
        self.assertIsNone(auth.read_token(auth.make_token(1)[:-1] + "0x"))

    def test_code_is_stored_hashed(self):
        dump = json.dumps(store.rows("SELECT * FROM access_codes"))
        self.assertNotIn(auth.normalize(self.code), dump.replace("-", ""))
        self.assertNotIn("ADMTESTTEST", dump)

    # ---- coding ----
    def test_code_review_and_privacy(self):
        c = client(self.code)
        status, events = run(c)
        self.assertEqual([e["step"] for e in events][-2:], ["deciding", "result"])
        r = events[-1]["result"]
        self.assertEqual(r["code_string"], "22630; 22840; 22853")
        self.assertTrue(r["marks"] and all(NOTE[m["start"]:m["end"]] for m in r["marks"]))
        self.assertEqual(store.scalar("SELECT COUNT(*) FROM llm_calls"), 3)
        done = c.post("/api/review", json={"session": r["session"], "codes": {"22630": 1, "22840": 1}, "seconds": 12.5,
                                           "actions": [{"action": "remove", "code": "22853"}]}).json()
        self.assertEqual(done["final"], "22630; 22840")
        # feedback attaches to the tester's own review, and shows up for the admin and in the study log
        self.assertEqual(c.post("/api/feedback", json={"review": done["review"], "evidence": "", "comment": " "}).status_code, 422)
        self.assertEqual(c.post("/api/feedback", json={"review": done["review"], "evidence": "maybe"}).status_code, 422)
        self.assertEqual(client("ADM-TESTTEST").post("/api/feedback", json={"review": done["review"], "evidence": "no"}).status_code, 404)
        self.assertEqual(c.post("/api/feedback", json={"review": done["review"], "evidence": "partly", "comment": "The cage was clear."}).status_code, 200)
        admin = client("ADM-TESTTEST")
        self.assertEqual(admin.get("/api/admin/summary").json()["feedback"][0]["comment"], "The cage was clear.")
        self.assertIn("partly,The cage was clear.", admin.get("/api/admin/study.csv").text)
        review = store.one("SELECT * FROM reviews")
        self.assertEqual((review["edited"], review["seconds"]), (1, 12.5))
        # the note's text is nowhere in the database file
        if store.is_postgres():
            raw = json.dumps([store.rows(f"SELECT * FROM {t}") for t in ("notes", "reviews", "llm_calls", "meta")], default=str)
        else:
            raw = (Path(_tmp) / "app.db").read_bytes().decode("latin-1")
        self.assertNotIn("UNIQUE-MARKER-TEXT", raw)
        self.assertEqual(c.post("/api/review", json={"session": r["session"], "codes": {}, "seconds": 1}).status_code, 404)

    def test_bad_notes_and_other_testers_sessions(self):
        c = client(self.code)
        self.assertEqual(c.post("/api/code", json={"note": "too short"}).status_code, 422)
        self.assertEqual(c.post("/api/code", json={"note": "x" * 40000}).status_code, 422)
        _, events = run(c, "local")
        other = client("ADM-TESTTEST")
        self.assertEqual(other.post("/api/review", json={"session": events[-1]["result"]["session"], "codes": {}, "seconds": 1}).status_code, 404)

    def test_rule_check(self):
        c = client(self.code)
        self.assertTrue(c.post("/api/check", json={"codes": {"22634": 1}}).json()["problems"])
        self.assertEqual(c.post("/api/check", json={"codes": {"22551": 1, "99999": 1}}).json(), {"problems": [], "code_string": "22551"})

    # ---- caps ----
    def test_daily_and_total_caps_leave_local_open(self):
        c = client(self.code)
        self.assertEqual(run(c)[0], 200)
        self.assertEqual(run(c)[0], 200)
        status, body = run(c)
        self.assertEqual((status, body["limit"]), (429, "daily"))
        self.assertEqual(run(c, "local")[0], 200)                  # the local model is never capped
        store.run("UPDATE notes SET day = '2000-01-01'")           # a new day: one note left of the total of 3
        self.assertEqual(run(c)[0], 200)
        self.assertEqual(run(c)[1]["limit"], "total")

    def test_global_daily_cap(self):
        os.environ["CAP_NOTES_PER_DAY"] = "1"; config.reload()
        try:
            c = client(self.code)
            self.assertEqual(run(c)[0], 200)
            self.assertEqual(run(c)[1]["limit"], "global")
        finally:
            del os.environ["CAP_NOTES_PER_DAY"]; config.reload()

    def test_budget_uses_proxy_spend_and_fails_closed(self):
        c = client(self.code)
        self.assertEqual(usage.spend()["spent"], 0.0)              # the first reading sets the baseline
        self.proxy = {"spend": 5.0 + config.settings().budget_usd, "max_budget": 60.0}
        usage._cache.update(at=0.0)
        self.assertEqual(run(c)[1]["limit"], "budget")
        # proxy unreachable: the app's own ledger decides, so an outage does not lift the cap
        usage.fetch_proxy_info = lambda: None
        usage._cache.update(at=0.0)
        self.assertEqual(usage.spend()["source"], "estimate")
        self.assertEqual(run(c)[0], 200)
        store.add_call(1, None, "fake", 0, 0, config.settings().budget_usd)
        self.assertEqual(run(c)[1]["limit"], "budget")

    def test_one_note_at_a_time(self):
        c = client(self.code)
        server._busy[store.one("SELECT id FROM access_codes WHERE label = 'Tester'")["id"]] = __import__("time").time()
        self.assertEqual(c.post("/api/code", json={"note": NOTE}).status_code, 409)

    # ---- usage page ----
    def test_admin_summary_codes_and_log(self):
        tester = client(self.code)
        _, events = run(tester)
        tester.post("/api/review", json={"session": events[-1]["result"]["session"], "codes": {"22630": 1}, "seconds": 3})
        admin = client("ADM-TESTTEST")
        s = admin.get("/api/admin/summary").json()
        row = next(c for c in s["codes"] if c["label"] == "Tester")
        self.assertEqual((row["today"], row["total"], s["today"]["notes"], s["totals"]["reviews"]), (1, 1, 1, 1))
        self.assertGreater(row["est_usd"], 0)
        new = admin.post("/api/admin/codes", json={"label": "Tester B", "daily_cap": 5}).json()
        self.assertEqual(client(new["code"]).get("/api/me").json()["daily_cap"], 5)
        admin.post(f"/api/admin/codes/{new['id']}", json={"active": False})
        self.assertEqual(client().post("/api/login", json={"code": new["code"]}).status_code, 401)
        log = admin.get("/api/admin/study.csv").text
        self.assertIn("22630", log); self.assertNotIn("UNIQUE-MARKER-TEXT", log)

    # ---- study ----
    def test_study_alternates_and_scores(self):
        from app import study
        c = client(self.code)
        n = c.get("/api/study").json()
        total, seen = n["total"], []
        while not n["finished"]:
            self.assertEqual(n["condition"], study.condition(store.one("SELECT id FROM access_codes WHERE label = 'Tester'")["id"], n["index"]))
            seen.append(n["condition"])
            if n["condition"] == "tool":
                self.assertIn("codes", n["result"])
                codes = {r["code"]: r["units"] for r in n["result"]["codes"] if not r["pending"]}
            else:
                self.assertNotIn("result", n)
                codes = {}
            self.assertEqual(c.post("/api/review", json={"session": n["session"], "codes": codes, "seconds": 30}).status_code, 200)
            n = c.get("/api/study").json()
        self.assertEqual(len(seen), total)
        self.assertEqual(set(seen), {"tool", "manual"})
        self.assertEqual(sum(x["n"] for x in n["summary"]["conditions"]), total)
        self.assertEqual(store.scalar("SELECT COUNT(*) FROM notes WHERE reader = 'cloud'"), 0)   # the study never spends the budget
        admin = client("ADM-TESTTEST")
        r = admin.get("/api/admin/study_results").json()
        self.assertEqual(r["testers"][0]["done"], total)
        self.assertIn("gold_codes", admin.get("/api/admin/study_results.csv").text)

    # ---- explanations ----
    def test_evidence_and_headlines(self):
        spans = explain.evidence_spans(NOTE, "interbody_device", {"L4-L5"})
        self.assertIn("cage", NOTE[spans[0][0]:spans[0][1]])
        r = explain.build_response(Counter({"22551": 1}), Counter({"22551": 1, "22853": 1}), 0.3, True, 2 / 3, 3,
                                   Facts(acdf={"C5-C6"}), "ACDF C5-C6 with PEEK cage at C5-C6.", ("interbody_device", "C5-C6"))
        self.assertEqual(r["headline"], "One code. One question.")
        pending = next(c for c in r["codes"] if c["code"] == "22853")
        self.assertTrue(pending["pending"]); self.assertEqual(r["code_string"], "22551")
        self.assertEqual(explain.headline(0, False, False, False), "No codes found.")


if __name__ == "__main__":
    unittest.main()

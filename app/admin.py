"""Manage access codes and check usage from the command line.

    python -m app.admin add "Tester A"            # prints the new code once
    python -m app.admin add "Tester B" --daily 10 --total 60
    python -m app.admin list
    python -m app.admin disable 3                 # by id from `list`; `enable 3` turns it back on
    python -m app.admin usage
    python -m app.admin baseline                  # restart the budget count from the key's spend right now
"""

import argparse

from dotenv import load_dotenv

from .config import ROOT, settings

load_dotenv(ROOT / ".env")

from . import auth, store, usage  # noqa: E402  (after .env is loaded)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add"); add.add_argument("label"); add.add_argument("--daily", type=int); add.add_argument("--total", type=int)
    sub.add_parser("list"); sub.add_parser("usage"); sub.add_parser("baseline")
    for name in ("disable", "enable"):
        sub.add_parser(name).add_argument("id", type=int)
    args = ap.parse_args()
    settings().check()
    auth.ensure_admin()

    if args.cmd == "add":
        code_id, code = auth.create_code(args.label, args.daily, args.total)
        print(f"Access code for {args.label}: {code}   (id {code_id}; shown once, it is stored hashed)")
    elif args.cmd in ("disable", "enable"):
        store.set_code_active(args.id, args.cmd == "enable")
        print(f"Code {args.id} {args.cmd}d.")
    elif args.cmd == "baseline":
        info = usage.fetch_proxy_info()
        if not info:
            raise SystemExit("Could not read the course key's spend.")
        store.set_meta("spend_baseline", info["spend"]); store.set_meta("spend_baseline_at", store.now()); store.set_meta("warned_at", 0)
        print(f"Budget now counts from ${info['spend']:.2f} of key spend.")
    else:
        s = usage.summary()
        sp = s["spend"]
        if args.cmd == "usage":
            print(f"App spend: ${sp['spent']:.2f} of ${sp['budget']:.2f} ({sp['percent']}%), from the {sp['source']}."
                  + (f" Course key in total: ${sp['key_spend']:.2f} of ${sp['key_budget']:.0f}." if sp["key_spend"] is not None else ""))
            print(f"Course LLM notes today: {s['today']['notes']} of {s['today']['cap']}. In total: {s['totals']['notes']}. Reviews: {s['totals']['reviews']}.")
        print(f"{'id':>3}  {'label':<20} {'code':<10} {'today':>9} {'total':>9} {'est. $':>8}  status")
        for c in s["codes"]:
            print(f"{c['id']:>3}  {c['label'][:20]:<20} {c['hint']:<10} {c['today']:>4}/{c['daily_cap']:<4} {c['total']:>4}/{c['total_cap']:<4} {c['est_usd']:>8.3f}  "
                  f"{'admin' if c['is_admin'] else 'active' if c['active'] else 'disabled'}")


if __name__ == "__main__":
    main()

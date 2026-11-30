"""Turn the prediction files in outputs/ into the tables and figures for the report.

    python scripts/analyze_results.py                 # reads outputs/, writes results/

Writes (all in results/):
    results_table.md / .csv     every method: exact match (with 95% interval), code P/R/F1, rule violations
    coverage_curve.csv / .png   pipeline accuracy as the review threshold moves (accuracy vs. coverage)
    calibration.csv / .png      do facts the pipeline calls 90% likely come out right 90% of the time?
    error_analysis.csv          every pipeline miss tagged: extraction error, coding error, or outside code set
    methods.png                 bar chart of exact match per method

Methods whose prediction file is missing are skipped, so this can be rerun as runs finish.
"""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from spinecode.codes import CODE_TABLE, format_codes, parse_codes, rule_violations  # noqa: E402
from spinecode.coding_csp import repair_code_set  # noqa: E402
from spinecode.facts import FACT_COLUMNS, INTERSPACE_FACTS, parse_interspaces  # noqa: E402
from spinecode.levels import parse_levels  # noqa: E402
from spinecode.metrics import evaluate  # noqa: E402

# (group, label, prediction file in outputs/, codes column)
METHODS = [
    ("Baselines", "Keyword rules (no LLM)", "keyword.csv", "codes"),
    ("Baselines", "LLM gives codes, gpt-oss-120b", "llm_codes_gptoss120b.csv", "codes"),
    ("Baselines", "LLM gives codes + code list, gpt-oss-120b", "llm_codes_candidates_gptoss120b.csv", "codes"),
    ("Baselines", "LLM gives codes, DeepSeek-V4-Pro", "llm_codes_deepseekv4pro.csv", "codes"),
    ("Baselines", "LLM gives codes + code list, DeepSeek-V4-Pro", "llm_codes_candidates_deepseekv4pro.csv", "codes"),
    ("Hybrid", "LLM codes + code list -> coding CSP, gpt-oss-120b", "hybrid_gptoss120b.csv", "codes"),
    ("Hybrid", "LLM codes + code list -> coding CSP, DeepSeek-V4-Pro", "hybrid_deepseekv4pro.csv", "codes"),
    ("Ours", "Full pipeline, gpt-oss-120b extractor", "pipeline.csv", "codes"),
    ("Ours", "Full pipeline, DeepSeek-V4-Pro extractor", "pipeline_deepseek.csv", "codes"),
    ("Ablations", "no material check (device vs bone graft)", "pipeline_no_material_check.csv", "codes"),
    ("Ablations", "no coding CSP (rules on most likely facts)", "pipeline.csv", "rules_codes"),
    ("Ablations", "no repair CSP", "pipeline_no_repair.csv", "codes"),
    ("Ablations", "no Bayes net (deterministic levels)", "pipeline_no_bayes_net.csv", "codes"),
    ("Ablations", "Bayes net with learned parameters (not hand-set)", "pipeline_learned.csv", "codes"),
    ("Ablations", "soft coding rules (cost 5)", "pipeline_soft_rules.csv", "codes"),
    ("Ablations", "one extractor run (no agreement signal)", "pipeline_first_run_only.csv", "codes"),
    ("Ablations", "front-only decompressions counted", "pipeline_front_decompressions.csv", "codes"),
    ("First version", "Pipeline as first run, before error analysis", "v1/pipeline.csv", "codes"),
    ("First version", "first version, no Bayes net", "v1/pipeline_no_bayes_net.csv", "codes"),
    ("Oracle", "Oracle (gold facts -> rules)", "oracle.csv", "codes"),
]
HYBRIDS = [("llm_codes_candidates_gptoss120b.csv", "hybrid_gptoss120b.csv"),
           ("llm_codes_candidates_deepseekv4pro.csv", "hybrid_deepseekv4pro.csv")]

# Chart colors: validated categorical slots 1-2, neutral inks for all text
BLUE, ORANGE, INK, INK2, GRID, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion (honest about n = 44)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def in_scope(gold: pd.DataFrame) -> pd.Series:
    """Notes whose gold codes are all inside the supported code set."""
    return gold["gold_codes"].map(lambda t: all(c in CODE_TABLE for c in parse_codes(t)))


def make_hybrids(outputs: Path):
    """LLM code sets passed through the coding CSP, which removes rule violations with the fewest changes."""
    for source, target in HYBRIDS:
        path = outputs / source
        if not path.exists():
            continue
        df = pd.read_csv(path, dtype=str).fillna("")
        df["llm_codes"] = df["codes"]
        df["codes"] = df["llm_codes"].map(lambda t: format_codes(repair_code_set(parse_codes(t))))
        df.to_csv(outputs / target, index=False)


def results_table(outputs: Path, gold: pd.DataFrame) -> pd.DataFrame:
    scope = gold[in_scope(gold)]
    rows = []
    for group, label, filename, column in METHODS:
        path = outputs / filename
        if not path.exists():
            continue
        pred = pd.read_csv(path, dtype=str).fillna("")
        if column not in pred:
            continue
        failed = int((pred.get("error", pd.Series(dtype=str)).fillna("") != "").sum()) if "error" in pred else 0
        if "flagged" in pred:
            pred["flagged"] = pred["flagged"].str.lower().eq("true")
        s_all, per_note = evaluate(pred, gold, pred_codes=column)
        s_in, _ = evaluate(pred, scope, pred_codes=column)
        n, k = s_all["notes"], int(per_note["exact"].sum())
        lo, hi = wilson(k, n)
        row = {
            "group": group, "method": label, "notes": n,
            "exact_match": s_all["code_set_exact_match"], "exact_lo": lo, "exact_hi": hi,
            "code_precision": s_all["code_precision"], "code_recall": s_all["code_recall"], "code_f1": s_all["code_f1"],
            "rule_violation_rate": s_all["notes_with_rule_violations"],
            "exact_match_in_scope": s_in["code_set_exact_match"], "notes_in_scope": s_in["notes"],
            "failed_calls": failed,
        }
        if column == "codes" and "flagged_rate" in s_all:
            row["flagged_rate"] = s_all["flagged_rate"]
            row["exact_match_unflagged"] = s_all["exact_match_on_unflagged"]
        rows.append(row)
    return pd.DataFrame(rows)


def table_markdown(table: pd.DataFrame) -> str:
    pct = lambda x: "" if pd.isna(x) else f"{100 * x:.0f}%"
    lines = [
        "| Method | Exact match (95% interval) | Code P | Code R | Code F1 | Notes with rule violations | "
        "Exact match, in-scope notes | Flagged | Exact match on unflagged |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    group = None
    for _, r in table.iterrows():
        if r["group"] != group:
            group = r["group"]
            lines.append(f"| **{group}** | | | | | | | | |")
        lines.append(
            f"| {r['method']} | {pct(r['exact_match'])} ({pct(r['exact_lo'])} to {pct(r['exact_hi'])}) | "
            f"{r['code_precision']:.2f} | {r['code_recall']:.2f} | {r['code_f1']:.2f} | {pct(r['rule_violation_rate'])} | "
            f"{pct(r['exact_match_in_scope'])} | {pct(r.get('flagged_rate'))} | {pct(r.get('exact_match_unflagged'))} |"
        )
    return "\n".join(lines) + "\n"


def coverage_curve(pipeline: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    """Keep the k most confident notes (largest margin) and score only those."""
    merged = gold.merge(pipeline, on="uid")
    merged["exact"] = [parse_codes(p) == parse_codes(g) for p, g in zip(merged["codes"], merged["gold_codes"])]
    merged["margin_value"] = merged["margin"].map(lambda m: math.inf if str(m) == "inf" else float(m))
    merged = merged.sort_values("margin_value", ascending=False, kind="stable").reset_index(drop=True)
    rows = []
    for k in range(1, len(merged) + 1):
        kept = merged.iloc[:k]
        rows.append({"kept_notes": k, "coverage": k / len(merged), "accuracy_on_kept": kept["exact"].mean(),
                     "smallest_margin_kept": kept["margin_value"].iloc[-1]})
    return pd.DataFrame(rows)


def calibration(pipeline: pd.DataFrame, gold: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    """Compare each fact probability with whether the fact is in the gold labels."""
    points = []
    for _, r in gold.merge(pipeline, on="uid", suffixes=("_gold", "_pred")).iterrows():
        probs = json.loads(r["fact_probs"]) if r.get("fact_probs") else {}
        for column in INTERSPACE_FACTS:
            truth = parse_interspaces(r[f"{column}_gold"])
            predicted = probs.get(column, {})
            for space in set(predicted) | truth:
                points.append((predicted.get(space, 0.0), int(space in truth)))
    df = pd.DataFrame(points, columns=["p", "y"])
    edges = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001]
    df["bin"] = pd.cut(df["p"], edges, right=False, labels=["0-0.1", "0.1-0.3", "0.3-0.5", "0.5-0.7", "0.7-0.9", "0.9-1"])
    table = df.groupby("bin", observed=True).agg(n=("y", "size"), mean_probability=("p", "mean"),
                                                 fraction_true=("y", "mean")).reset_index()
    ece = float((table["n"] * (table["mean_probability"] - table["fraction_true"]).abs()).sum() / len(df))
    brier = float(((df["p"] - df["y"]) ** 2).mean())
    return table, ece, brier


def error_analysis(pipeline: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    """Tag every note: correct, or why it is wrong (using the oracle gap)."""
    rows = []
    for _, r in gold.merge(pipeline, on="uid", suffixes=("_gold", "_pred")).iterrows():
        g, p = parse_codes(r["gold_codes"]), parse_codes(r["codes"])
        wrong_facts = []
        for column in FACT_COLUMNS:
            parse = parse_interspaces if column in INTERSPACE_FACTS else parse_levels
            if parse(r[f"{column}_gold"]) != parse(r[f"{column}_pred"]):
                wrong_facts.append(column)
        if p == g:
            category = "correct"
        elif any(c not in CODE_TABLE for c in g):
            category = "outside code set"
        elif wrong_facts:
            category = "extraction error"
        else:
            category = "coding error (facts right)"
        rows.append({
            "uid": r["uid"], "sample_name": r.get("sample_name", ""), "category": category,
            "flagged": str(r["flagged"]).lower() == "true", "margin": r["margin"],
            "gold": r["gold_codes"], "pred": r["codes"],
            "missing": "; ".join(sorted((g - p).elements())), "extra": "; ".join(sorted((p - g).elements())),
            "wrong_facts": ", ".join(wrong_facts), "label_confidence": r.get("confidence", ""),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures ----
def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, length=0, labelsize=9)
    ax.grid(axis="both", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_methods(table: pd.DataFrame, path: Path):
    import matplotlib.pyplot as plt

    t = table[table["group"].isin(["Baselines", "Hybrid", "Ours", "Oracle"]) | table["method"].str.startswith("Pipeline as first run")].iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(t) + 1.1), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="y", visible=False)
    colors = [ORANGE if g == "Ours" else BLUE for g in t["group"]]
    ax.barh(t["method"], 100 * t["exact_match"], height=0.55, color=colors)
    ax.errorbar(100 * t["exact_match"], t["method"], fmt="none", ecolor=INK2, elinewidth=0.9, capsize=2,
                xerr=[(100 * (t["exact_match"] - t["exact_lo"])).clip(lower=0), (100 * (t["exact_hi"] - t["exact_match"])).clip(lower=0)])
    for y, (v, hi) in enumerate(zip(t["exact_match"], t["exact_hi"])):
        ax.text(100 * hi + 1.5, y, f"{100 * v:.0f}%", va="center", ha="left", fontsize=9, color=INK)
    ax.set_xlim(0, 112)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Notes with exactly the right code set (%). Whiskers: 95% interval.", color=INK2, fontsize=9)
    fig.suptitle("Exact match on the 44 test notes (orange: our pipeline)", x=0.02, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def plot_coverage(curve: pd.DataFrame, path: Path, flag_margin: float):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.6, 3.6), facecolor=SURFACE)
    _style(ax)
    ax.plot(100 * curve["coverage"], 100 * curve["accuracy_on_kept"], color=BLUE, linewidth=2)
    overall = 100 * curve["accuracy_on_kept"].iloc[-1]
    ax.axhline(overall, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(1, overall - 2, f"no flagging: {overall:.0f}%", color=INK2, fontsize=8.5, va="top", ha="left")
    kept = curve[curve["smallest_margin_kept"] >= flag_margin]
    if len(kept):
        point = kept.iloc[-1]
        ax.plot([100 * point["coverage"]], [100 * point["accuracy_on_kept"]], "o", color=BLUE, markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=2)
        ax.annotate(f"review threshold {flag_margin:g}:\n{100 * point['accuracy_on_kept']:.0f}% right on the "
                    f"{100 * point['coverage']:.0f}% kept",
                    (100 * point["coverage"], 100 * point["accuracy_on_kept"]), textcoords="offset points",
                    xytext=(-150, -42), fontsize=8.5, color=INK,
                    arrowprops={"arrowstyle": "-", "color": INK2, "linewidth": 0.8})
    ax.set_xlim(0, 101)
    ax.set_ylim(0, 104)
    ax.set_xlabel("Notes coded automatically (%), most confident first", color=INK2, fontsize=9)
    ax.set_ylabel("Exact match on those notes (%)", color=INK2, fontsize=9)
    ax.set_title("Accuracy vs. coverage as the review threshold moves", loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def plot_calibration(table: pd.DataFrame, ece: float, path: Path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.2, 4.0), facecolor=SURFACE)
    _style(ax)
    ax.plot([0, 1], [0, 1], color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(0.60, 0.53, "perfectly calibrated", color=INK2, fontsize=8.5, rotation=45, rotation_mode="anchor")
    # points only: the middle bins hold a handful of facts each, and a line through them would invent a trend
    ax.scatter(table["mean_probability"], table["fraction_true"], s=30 + 12 * table["n"] ** 0.5, color=BLUE,
               edgecolors=SURFACE, linewidths=2, zorder=3)
    for _, r in table.iterrows():
        ax.annotate(f"n={int(r['n'])}", (r["mean_probability"], r["fraction_true"]), textcoords="offset points",
                    xytext=(9, 7), fontsize=8, color=INK2)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Probability the pipeline gave the fact", color=INK2, fontsize=9)
    ax.set_ylabel("Fraction of those facts in the gold labels", color=INK2, fontsize=9)
    ax.set_title("Are the fact probabilities honest?", loc="left", color=INK, fontsize=11)
    ax.text(0.0, 0.93, f"expected calibration error {ece:.2f}", color=INK2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    ap.add_argument("--gold", default=str(ROOT / "data" / "labels.csv"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--flag-margin", type=float, default=1.0)
    args = ap.parse_args()

    outputs, results = Path(args.outputs), Path(args.results)
    results.mkdir(parents=True, exist_ok=True)
    gold = pd.read_csv(args.gold, dtype=str).fillna("")
    gold = gold[gold["gold_codes"].str.strip() != ""]

    make_hybrids(outputs)
    table = results_table(outputs, gold)
    table.to_csv(results / "results_table.csv", index=False)
    (results / "results_table.md").write_text(table_markdown(table))
    print(table_markdown(table))
    print(f"{len(gold)} labeled notes, {int(in_scope(gold).sum())} with every gold code inside the code set\n")
    plot_methods(table, results / "methods.png")

    path = outputs / "pipeline.csv"
    if path.exists():
        pipeline = pd.read_csv(path, dtype=str).fillna("")
        curve = coverage_curve(pipeline, gold)
        curve.to_csv(results / "coverage_curve.csv", index=False)
        plot_coverage(curve, results / "coverage_curve.png", args.flag_margin)

        if "fact_probs" in pipeline:
            cal, ece, brier = calibration(pipeline, gold)
            cal.to_csv(results / "calibration.csv", index=False)
            plot_calibration(cal, ece, results / "calibration.png")
            print("Calibration of fact probabilities")
            print(cal.to_string(index=False))
            print(f"expected calibration error {ece:.3f}   Brier score {brier:.3f}\n")

        errors = error_analysis(pipeline, gold)
        errors.to_csv(results / "error_analysis.csv", index=False)
        print("Pipeline outcome per note")
        print(errors["category"].value_counts().to_string())
        wrong = errors[errors["category"] != "correct"]
        right = errors[errors["category"] == "correct"]
        print(f"\nflagged: {int(wrong['flagged'].sum())} of {len(wrong)} wrong notes, "
              f"{int(right['flagged'].sum())} of {len(right)} correct notes")
        fact_counts = Counter(f for cell in wrong["wrong_facts"] for f in cell.split(", ") if f)
        print("wrong fact columns among missed notes:", dict(fact_counts.most_common()))
    print(f"\nwrote tables and figures to {results}")


if __name__ == "__main__":
    main()

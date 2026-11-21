"""Turn a pipeline result into what a coder reads: plain descriptions, the facts behind each code,
the sentence in the note it came from, a plain confidence level, and the flag in words."""

import re
from collections import Counter, defaultdict

from spinecode import coding_csp
from spinecode.codes import CODE_TABLE, rule_violations
from spinecode.facts import INTERSPACE_FACTS, Facts
from spinecode.levels import format_levels, sort_interspaces

# Which facts each code is billed from
CODE_FACTS = {
    "22551": ["acdf"], "22552": ["acdf"],
    "22558": ["anterior_interbody"], "22585": ["anterior_interbody"],
    "22600": ["posterolateral"], "22612": ["posterolateral"], "22614": ["posterolateral"],
    "22630": ["posterior_interbody"], "22632": ["posterior_interbody"],
    "22633": ["posterior_interbody", "posterolateral"], "22634": ["posterior_interbody", "posterolateral"],
    "22853": ["interbody_device"],
    "22840": ["posterior_instrumented"], "22842": ["posterior_instrumented"],
    "22843": ["posterior_instrumented"], "22844": ["posterior_instrumented"],
    "22845": ["anterior_plate"], "22846": ["anterior_plate"], "22847": ["anterior_plate"],
    "63020": ["decompression_partial"], "63030": ["decompression_partial"], "63035": ["decompression_partial"],
    "63045": ["decompression_full"], "63047": ["decompression_full"], "63048": ["decompression_full"],
    "63056": ["transpedicular_decompression"], "63057": ["transpedicular_decompression"],
    "63040": ["reexploration_decompression"], "63043": ["reexploration_decompression"],
    "63042": ["reexploration_decompression"], "63044": ["reexploration_decompression"],
    "22856": ["cervical_arthroplasty"], "22858": ["cervical_arthroplasty"],
    "22855": ["anterior_hardware_removal"],
}

FACT_LABEL = {
    "posterior_interbody": "TLIF/PLIF",
    "posterolateral": "Posterolateral fusion",
    "anterior_interbody": "ALIF/XLIF",
    "acdf": "ACDF",
    "decompression_full": "Laminectomy",
    "decompression_partial": "Laminotomy / partial decompression",
    "interbody_device": "Interbody device (cage/spacer)",
    "transpedicular_decompression": "Transpedicular decompression",
    "reexploration_decompression": "Redo decompression",
    "cervical_arthroplasty": "Cervical disc replacement",
    "posterior_instrumented": "Posterior screws/rods",
    "anterior_plate": "Anterior plate",
    "anterior_hardware_removal": "Removal of old anterior hardware",
}

# Words that signal each fact in the note text (for finding the source sentence)
FACT_WORDS = {
    "posterior_interbody": r"TLIF|PLIF|transforaminal|posterior lumbar interbody|interbody fusion",
    "posterolateral": r"posterolateral|intertransverse|posterior (?:spinal )?fusion|arthrodesis",
    "anterior_interbody": r"ALIF|XLIF|LLIF|anterior lumbar interbody|lateral interbody",
    "acdf": r"anterior cervical|discectomy|ACDF|arthrodesis|fusion",
    "decompression_full": r"laminectomy|decompressi",
    "decompression_partial": r"laminotomy|hemilaminotomy|foraminotomy|microdiscectomy|discectomy|decompressi",
    "interbody_device": r"cage|spacer|interbody device|prosthetic device|PEEK|implant",
    "transpedicular_decompression": r"transpedicular|far[- ]lateral|extraforaminal",
    "reexploration_decompression": r"re-?exploration|revision|redo|scar",
    "cervical_arthroplasty": r"arthroplasty|disc replacement|artificial disc",
    "posterior_instrumented": r"pedicle screw|screws?|rods?|fixation|instrumentation",
    "anterior_plate": r"plate|anterior instrumentation",
    "anterior_hardware_removal": r"removal|removed|explant",
}


def _level_tokens(levels: set) -> list:
    """Spellings of these levels as they appear in notes: 'L4-L5', 'L4-5', 'L4', ..."""
    out = set()
    for lv in levels:
        out.add(lv)
        if "-" in lv:
            a, b = lv.split("-")
            out |= {a, b, f"{a}-{b[1:]}", f"{a}/{b}", f"{a}-{b}"}
    return sorted(out, key=len, reverse=True)


def _sentences(note: str) -> list:
    parts = re.split(r"(?<=[.;])\s+|\n+", note)
    return [p.strip() for p in parts if len(p.strip()) > 12]


def source_sentence(note: str, fact: str, levels: set) -> str:
    """The sentence in the note that best supports a fact at these levels ('' if none mentions it)."""
    words = re.compile(FACT_WORDS.get(fact, r"$^"), re.I)
    toks = _level_tokens(levels)
    best, best_score = "", 0
    for i, s in enumerate(_sentences(note)):
        if not words.search(s):
            continue
        score = 2 + sum(1 for t in toks if re.search(rf"(?<![A-Za-z0-9]){re.escape(t)}(?![0-9])", s, re.I))
        score += 0.5 if i < 40 else 0  # procedure lists come first in a note
        if score > best_score:
            best, best_score = s, score
    if len(best) > 240:
        best = best[:237].rsplit(" ", 1)[0] + "..."
    return best


def fact_levels(facts: Facts, fact: str) -> set:
    return set(getattr(facts, fact, set()))


def format_fact_levels(fact: str, levels: set) -> str:
    if not levels:
        return ""
    return ", ".join(sort_interspaces(levels)) if fact in INTERSPACE_FACTS else format_levels(levels).replace(" | ", ", ")


def map_facts_from_worlds(worlds) -> Facts:
    """Majority vote per fact and level over the sampled worlds."""
    if not worlds:
        return Facts()
    counts = defaultdict(Counter)
    for facts, _ in worlds:
        for name, value in vars(facts).items():
            for s in value:
                counts[name][s] += 1
    half = len(worlds) / 2
    return Facts(**{name: {s for s, n in counts[name].items() if n > half} for name in vars(Facts())})


def decide_from_worlds(worlds):
    """(best codes, runner-up codes, margin) from the coding CSP on the worlds' code marginals."""
    seen = set().union(*(codes for _, codes in worlds)) if worlds else set()
    tallies = defaultdict(Counter)
    for _, codes in worlds:
        for code in seen:
            tallies[code][codes.get(code, 0)] += 1
    marginals = {c: Counter({u: n / len(worlds) for u, n in t.items()}) for c, t in tallies.items()}
    return coding_csp.decide_top2(marginals)


def confidence(flagged: bool, margin: float, agreement: float, n_runs: int) -> dict:
    agree_n = round(agreement * n_runs)
    readings = (f"All {n_runs} readings of the note agree." if agree_n == n_runs
                else f"{agree_n} of {n_runs} readings of the note agree on these codes.")
    if n_runs == 1:
        readings = "Read once by the local model, which is less accurate than the course LLM."
    if flagged:
        return {"level": "review", "label": "Needs review", "detail": readings}
    if n_runs == 1:  # one read by the small model gives no agreement signal, so never claim high
        return {"level": "medium", "label": "Moderate confidence", "detail": readings}
    if margin >= 2.0 and agreement >= 0.8:
        return {"level": "high", "label": "High confidence", "detail": readings}
    return {"level": "medium", "label": "Moderate confidence", "detail": readings}


def _code_names(codes: Counter) -> str:
    items = []
    for code, n in sorted(codes.items()):
        name = CODE_TABLE.get(code, "").split(",")[0].split(" (")[0]
        items.append(f"{code}{' x' + str(n) if n > 1 else ''} ({name})")
    return ", ".join(items)


def flag_reason(codes: Counter, runner_up: Counter) -> str:
    only_best, only_other = codes - runner_up, runner_up - codes
    if only_best and not only_other:
        return f"It is not sure whether to bill {_code_names(only_best)}."
    if only_other and not only_best:
        return f"It is not sure whether {_code_names(only_other)} should also be billed."
    if only_best and only_other:
        return f"It is torn between {_code_names(only_best)} and {_code_names(only_other)}."
    return "The readings of the note disagree."


def _capitalize(text: str) -> str:
    return text[:1].upper() + text[1:]


def code_rows(codes: Counter, facts: Facts, note: str) -> list:
    rows = []
    for code, units in sorted(codes.items()):
        basis, sources = [], []
        for fact in CODE_FACTS.get(code, []):
            levels = fact_levels(facts, fact)
            if levels:
                basis.append(f"{FACT_LABEL[fact]} at {format_fact_levels(fact, levels)}")
                src = source_sentence(note, fact, levels)
                if src and src not in sources:
                    sources.append(src)
        rows.append({
            "code": code,
            "units": units,
            "description": _capitalize(CODE_TABLE.get(code, "").replace(
                " (synthetic cage/mesh; a structural allograft is 20931, out of scope)", " (synthetic cage or spacer)")),
            "basis": "; ".join(basis),
            "source": sources[0] if sources else "",
        })
    return rows


def build_response(codes, runner_up, margin, flagged, agreement, n_runs, facts, note, question=None, answered=False) -> dict:
    problems = rule_violations(codes)
    conf = confidence(flagged, margin, agreement, n_runs)
    if answered:
        conf["detail"] = "Updated with your answer."
        if not flagged:
            conf["label"] = "Resolved"
    return {
        "status": "review" if flagged else "ready",
        "codes": code_rows(codes, facts, note),
        "code_string": "; ".join(f"{c}{' x' + str(n) if n > 1 else ''}" for c, n in sorted(codes.items())),
        "confidence": conf,
        "rule_check": "Passes all coding rules." if not problems else "; ".join(problems),
        "flag_reason": flag_reason(codes, runner_up) if flagged else "",
        "question": question,
    }

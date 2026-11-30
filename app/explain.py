"""Turn a pipeline result into what a coder reads: plain descriptions, the facts behind each code,
the sentence in the note it came from, a plain confidence level, and the flag in words."""

import re
from collections import Counter, defaultdict

from spinecode import coding_csp
from spinecode.codes import CODE_TABLE, rule_violations
from spinecode.facts import INTERSPACE_FACTS, Facts
from spinecode.levels import format_levels, sort_interspaces

from .codeinfo import plain_name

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
    "anterior_interbody": r"ALIF|XLIF|LLIF|anterior lumbar interbody|lateral interbody|anterior (?:exposure |approach )?(?:dis[ck]ectomy and )?(?:fusion|arthrodesis)",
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
            out |= {a, b, f"{a}-{b[1:]}", f"{a}/{b}"}
    return sorted(out, key=len, reverse=True)


def _has_level(text: str, tokens: list) -> bool:
    return any(re.search(rf"(?<![A-Za-z0-9]){re.escape(t)}(?![0-9])", text, re.I) for t in tokens)


def _clauses(note: str):
    """(sentence start, sentence end, clause start, clause end) for every clause of the note."""
    for sent in re.finditer(r"[^.;\n]+", note):
        pos = sent.start()
        for part in re.split(r"(,| with )", sent.group(0)):
            start, end = pos, pos + len(part)
            pos = end
            if part in (",", " with ") or not part.strip():
                continue
            lead = len(part) - len(part.lstrip())
            lead += len(re.match(r"\d{1,2}[.)]\s+", part[lead:]).group(0)) if re.match(r"\d{1,2}[.)]\s+", part[lead:]) else 0
            yield sent.start(), sent.end(), start + lead, start + len(part.rstrip())


def evidence_spans(note: str, fact: str, levels: set, limit: int = 3) -> list:
    """Up to `limit` (start, end) spans of the note that support a fact at these levels, best first.

    A span is one clause that names the procedure or hardware. Clauses that also name the level,
    or sit in a sentence that does, rank higher. Returns [] when the note never names it.
    """
    words = re.compile(FACT_WORDS.get(fact, r"$^"), re.I)
    tokens = _level_tokens(levels)
    found = []
    for s0, s1, c0, c1 in _clauses(note):
        clause = note[c0:c1]
        if c1 - c0 < 4 or not words.search(clause):
            continue
        score = (2 if _has_level(clause, tokens) else 0) + (1 if _has_level(note[s0:s1], tokens) else 0)
        found.append((-score, c0, c1))
    found.sort()
    if found and found[0][0] < 0:           # some clause is tied to the level: drop the ones that are not
        found = [f for f in found if f[0] < 0]
    return sorted((c0, c1) for _, c0, c1 in found[:limit])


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
    if n_runs == 1:
        readings = "The note was read once by the local model, which is less accurate than the course LLM."
    elif agree_n == n_runs:
        readings = f"The note was read {n_runs} times and all {n_runs} readings agree."
    else:
        readings = f"The note was read {n_runs} times. {agree_n} of {n_runs} readings agree on the codes below."
    if flagged:
        return {"level": "review", "label": "Needs review", "detail": readings}
    if n_runs == 1:  # one read by the small model gives no agreement signal, so never claim high
        return {"level": "medium", "label": "Moderate confidence", "detail": readings}
    if margin >= 2.0 and agreement >= 0.8:
        return {"level": "high", "label": "High confidence", "detail": readings}
    return {"level": "medium", "label": "Moderate confidence", "detail": readings}


def describe(code: str) -> str:
    text = CODE_TABLE.get(code, "").replace(
        " (synthetic cage/mesh; a structural allograft is 20931, out of scope)", " (synthetic cage or spacer)")
    return text[:1].upper() + text[1:]


NUMBER_WORDS = ["No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve"]


def headline(n_codes: int, flagged: bool, has_question: bool, answered: bool) -> str:
    if n_codes == 0 and not flagged:
        return "No codes found."
    count = NUMBER_WORDS[n_codes] if n_codes < len(NUMBER_WORDS) else str(n_codes)
    codes = f"{count} code{'' if n_codes == 1 else 's'}."
    if has_question:
        return f"{codes} One question."
    if flagged:
        return f"{codes} Check before you submit."
    return f"{codes} {'Settled.' if answered else 'Ready.'}"


QUESTION_HINT = {
    "posterior_interbody": "A TLIF or PLIF fuses the disc space itself, working from the back. A fusion only along the side of the spine (posterolateral) is not one.",
    "posterolateral": "A posterolateral fusion lays bone graft along the side of the spine, outside the disc space, working from the back.",
    "anterior_interbody": "An ALIF or XLIF fuses the low back disc space working from the front or the side.",
    "acdf": "An ACDF removes a neck disc from the front and fuses that level.",
    "transpedicular_decompression": "Answer Yes only if the note says transpedicular, far-lateral or extraforaminal.",
    "cervical_arthroplasty": "An artificial disc keeps the level moving; it is not a fusion.",
    "interbody_device": "A machined bone graft is not a device. Answer Yes only for a synthetic cage or spacer.",
    "decompression_full": "A laminectomy removes the whole lamina. A laminotomy or hemilaminotomy is a partial decompression.",
    "decompression_partial": "A laminotomy, hemilaminotomy or microdiscectomy is partial. A laminectomy removes the whole lamina.",
    "reexploration_decompression": "Answer Yes only if this level was operated on before and the surgeon worked through scar.",
}


def build_response(codes, runner_up, margin, flagged, agreement, n_runs, facts, note, question=None, answered=False) -> dict:
    """Everything the page shows for one note. `question` is (fact, level) or None."""
    pending = (runner_up - codes) if flagged else Counter()
    disputed = set(codes - runner_up) if flagged and runner_up else set()
    q_fact, q_level = question if question else (None, None)

    rows, marks, taken, colors = [], [], [], {}
    def add_marks(spans, code, color):
        for start, end in spans:
            for m in marks:                       # same clause supports several codes: share the mark
                if m["start"] == start and m["end"] == end:
                    if code not in m["codes"]:
                        m["codes"].append(code)
                    break
            else:
                if all(end <= a or start >= b for a, b in taken):
                    taken.append((start, end))
                    marks.append({"start": start, "end": end, "codes": [code], "color": color})

    for code, units in sorted((codes + pending).items()):
        is_pending = code in pending and code not in codes
        code_facts = CODE_FACTS.get(code, [])
        key = tuple(code_facts)
        if is_pending or (q_fact in code_facts and code in disputed):
            color = "q"
        else:
            color = colors.setdefault(key, f"c{len(colors) % 5 + 1}")
        basis = []
        for fact in code_facts:
            levels = fact_levels(facts, fact) or ({q_level} if fact == q_fact else set())
            if levels:
                basis.append(f"{FACT_LABEL[fact]} at {format_fact_levels(fact, levels)}")
            add_marks(evidence_spans(note, fact, levels or set()) if (levels or is_pending) else [], code, color)
        rows.append({"code": code, "units": units if not is_pending else pending[code], "description": describe(code),
                     "plain": plain_name(code),
                     "basis": "Waiting on your answer" if is_pending else "; ".join(basis) + (" · in question" if color == "q" else ""),
                     "color": color, "pending": is_pending, "disputed": code in disputed})

    conf = confidence(flagged, margin, agreement, n_runs)
    if answered:
        conf["detail"] = "Updated with your answer."
    kept = Counter({r["code"]: r["units"] for r in rows if not r["pending"]})
    problems = rule_violations(kept)
    q = None
    if question:
        from spinecode.questions import question_text
        q = {"text": question_text(question), "hint": QUESTION_HINT.get(q_fact, "")}
    return {
        "status": "review" if flagged else "ready",
        "headline": headline(len(kept), flagged, bool(question), answered),
        "sub": conf["detail"], "confidence": conf,
        "codes": rows, "marks": sorted(marks, key=lambda m: m["start"]),
        "code_string": format_code_string(kept),
        "rule_problems": problems, "question": q,
    }


def format_code_string(codes: Counter) -> str:
    return "; ".join(f"{c}{' x' + str(n) if n > 1 else ''}" for c, n in sorted(codes.items()) if n > 0)

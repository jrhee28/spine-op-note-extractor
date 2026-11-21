"""Synthetic operative notes with known labels: the stress test and the small extractor's training data.

Every note is generated from a ground-truth case (which procedures, at which interspaces), so its
facts are exact by construction and its gold codes come from facts_to_codes. That makes the gold
CODES circular for the coding step (the rules agree with themselves), so synthetic notes test the
reading side: extraction, level handling, repair. They say nothing about whether the coding rules
match real-world coding; the real notes and the expert cases cover that.

Each note gets one "messiness" type, the failure mode it is built to test:

    clean                       interspaces written out ("L4-L5 and L5-S1"); the control
    range                       ranges ("L4 to S1", "C4 through C7")
    shorthand                   "L4-5", "L4/5", "C5/6"
    spelled                     ordinal words in the procedure list ("fourth and fifth lumbar")
    lone_vertebra_recoverable   "L4 laminectomy" in the list, but the narrative names the interspace
    lone_vertebra_ambiguous     "L4 laminectomy" everywhere: the interspace cannot be recovered from
                                the text (truth = the interspace below); the right answer is to FLAG
    missing_approach            no position or approach words; only the technique names imply them
    contradiction               the procedure list overstates the levels; the narrative is the truth
    distractor                  the history names a prior operation at other levels

Phrasings come in two disjoint pools (split="train" / "test"), so the small extractor is never
evaluated on the exact sentences it was trained on.
"""

import json
import random
from dataclasses import dataclass, field

from .codes import facts_to_codes, format_codes
from .facts import Facts
from .levels import interspace_vertebrae, sort_interspaces, sort_levels

MESSINESS = ["clean", "range", "shorthand", "spelled", "lone_vertebra_recoverable",
             "lone_vertebra_ambiguous", "missing_approach", "contradiction", "distractor"]

LUMBAR = ["L1-L2", "L2-L3", "L3-L4", "L4-L5", "L5-S1"]
CERVICAL = ["C2-C3", "C3-C4", "C4-C5", "C5-C6", "C6-C7"]
ORDINAL = {"1": "first", "2": "second", "3": "third", "4": "fourth", "5": "fifth", "6": "sixth", "7": "seventh"}
REGION_WORD = {"L": "lumbar", "C": "cervical"}

# Phrase pools: train uses the even-indexed entries, test the odd-indexed ones.
PHRASES = {
    "tlif": ["transforaminal lumbar interbody fusion (TLIF)", "TLIF", "transforaminal interbody arthrodesis",
             "transforaminal lumbar interbody fusion", "minimally invasive TLIF", "transforaminal interbody fusion",
             "TLIF with facetectomy", "unilateral transforaminal lumbar interbody fusion"],
    "plif": ["posterior lumbar interbody fusion (PLIF)", "PLIF", "posterior interbody arthrodesis",
             "posterior lumbar interbody fusion", "posterior interbody fusion", "bilateral PLIF",
             "posterior lumbar interbody arthrodesis", "PLIF with bilateral discectomy"],
    "alif": ["anterior lumbar interbody fusion (ALIF)", "ALIF", "anterior lumbar interbody arthrodesis",
             "anterior lumbar fusion", "anterior interbody fusion", "anterior diskectomy and fusion",
             "anterior lumbar discectomy and interbody fusion", "retroperitoneal anterior lumbar fusion"],
    "plf": ["posterolateral fusion", "posterolateral arthrodesis", "posterior spinal fusion", "intertransverse process fusion",
            "posterolateral instrumented fusion", "posterior arthrodesis with local bone graft", "lateral gutter fusion",
            "posterolateral spinal fusion"],
    "acdf": ["anterior cervical discectomy and fusion", "ACDF", "anterior cervical discectomy and interbody fusion",
             "anterior cervical diskectomy and arthrodesis", "anterior cervical diskectomy and fusion",
             "anterior cervical discectomy with arthrodesis", "anterior cervical decompression and fusion",
             "anterior cervical discectomy, osteophytectomy and fusion"],
    "lam": ["laminectomy with bilateral foraminotomies", "decompressive laminectomy", "complete laminectomy",
            "laminectomy and medial facetectomy", "bilateral decompressive laminectomy", "laminectomy for decompression",
            "total laminectomy", "laminectomy with facetectomy and foraminotomy"],
    "partial": ["laminotomy and microdiscectomy", "hemilaminotomy with foraminotomy", "microdiscectomy",
                "laminotomy with nerve root decompression", "microscopic lumbar discectomy", "hemilaminectomy and discectomy",
                "foraminotomy with medial facetectomy", "laminotomy and discectomy"],
    "transped": ["transpedicular decompression", "far-lateral discectomy", "transpedicular nerve root decompression",
                 "extraforaminal discectomy", "transfacet decompression", "far lateral microdiscectomy",
                 "transpedicular discectomy", "extraforaminal decompression"],
    "redo": ["redo laminotomy and discectomy", "re-exploration and discectomy", "revision discectomy for recurrent herniation",
             "redo decompression through scar", "redo diskectomy", "re-exploration laminotomy",
             "recurrent disc herniation excision", "revision laminotomy and discectomy"],
    "cda": ["cervical disc arthroplasty", "artificial disc replacement", "total disc arthroplasty", "cervical disc replacement",
            "artificial disk replacement", "cervical arthroplasty", "total disc replacement", "placement of an artificial disc"],
    "screws": ["pedicle screw fixation", "segmental pedicle screw instrumentation", "posterior segmental instrumentation",
               "pedicle screw and rod fixation", "posterior instrumentation", "pedicle screw instrumentation",
               "segmental fixation with pedicle screws and rods", "posterior pedicle screw fixation"],
    "plate": ["anterior cervical plate", "anterior plating", "anterior plate fixation", "placement of an anterior plate",
              "anterior cervical plating", "anterior instrumentation with a plate", "anterior locking plate",
              "anterior cervical plate fixation"],
    "device": ["placement of interbody cages", "insertion of PEEK interbody spacers", "placement of interbody devices",
               "insertion of titanium interbody cages", "placement of PEEK spacers", "insertion of interbody spacers",
               "placement of intervertebral cages", "insertion of intervertebral prosthetic devices"],
    "removal": ["removal of old anterior instrumentation", "removal of previous anterior plate",
                "removal of prior anterior hardware", "removal of old anterior plate", "removal of old instrumentation",
                "hardware removal", "removal of the old plate", "removal of previous hardware"],
}


def phrase(rng, key, split):
    pool = PHRASES[key][0::2] if split == "train" else PHRASES[key][1::2]
    return rng.choice(pool)


# ------------------------------------------------------------------ cases ----
@dataclass
class Case:
    region: str                     # "L" or "C"
    kind: str
    facts: Facts
    items: list = field(default_factory=list)  # (phrase key, interspaces or vertebrae, fact names, is_vertebra_item)


def _block(rng, spaces, lo=1, hi=3):
    n = rng.randint(lo, hi)
    start = rng.randint(0, len(spaces) - n)
    return spaces[start:start + n]


def _span(spaces):
    return set(v for s in spaces for v in interspace_vertebrae(s))


LUMBAR_KINDS = ["lam", "partial", "plf", "tlif", "plif", "alif", "redo", "transped"]
CERVICAL_KINDS = ["acdf", "acdf_removal", "cerv_lam", "cerv_partial", "cda"]


def sample_case(rng, kind=None) -> Case:
    kind = kind or rng.choice(LUMBAR_KINDS * 2 + CERVICAL_KINDS * 2)
    f = Facts()
    items = []
    if kind in LUMBAR_KINDS:
        region = "L"
        if kind == "lam":
            b = _block(rng, LUMBAR, 1, 3); f.decompression_full = set(b); items.append(("lam", b, ["decompression_full"], False))
        elif kind == "partial":
            b = _block(rng, LUMBAR[2:], 1, 2); f.decompression_partial = set(b); items.append(("partial", b, ["decompression_partial"], False))
        elif kind == "plf":
            b = _block(rng, LUMBAR[1:], 1, 3); f.posterolateral = set(b); items.append(("plf", b, ["posterolateral"], False))
            f.posterior_instrumented = _span(b); items.append(("screws", sort_levels(_span(b)), ["posterior_instrumented"], True))
            if rng.random() < 0.6:
                f.decompression_full = set(b); items.insert(0, ("lam", b, ["decompression_full"], False))
        elif kind in ("tlif", "plif"):
            b = _block(rng, LUMBAR[2:], 1, 2)
            f.posterior_interbody = set(b); items.append((kind, b, ["posterior_interbody"], False))
            if kind == "tlif" and rng.random() < 0.6:
                f.posterolateral = set(b); items.append(("plf", b, ["posterolateral"], False))
            f.interbody_device = set(b); items.append(("device", b, ["interbody_device"], False))
            f.posterior_instrumented = _span(b); items.append(("screws", sort_levels(_span(b)), ["posterior_instrumented"], True))
            f.decompression_partial = set(b)  # facetectomy / discectomy to prepare the interspace (bundled)
            items[0] = (kind, b, ["posterior_interbody", "decompression_partial"], False)
        elif kind == "alif":
            b = _block(rng, LUMBAR[3:], 1, 2)
            f.anterior_interbody = set(b); items.append(("alif", b, ["anterior_interbody"], False))
            f.interbody_device = set(b); items.append(("device", b, ["interbody_device"], False))
        elif kind == "redo":
            b = _block(rng, LUMBAR[2:], 1, 1); f.reexploration_decompression = set(b); items.append(("redo", b, ["reexploration_decompression"], False))
        elif kind == "transped":
            b = _block(rng, LUMBAR[1:4], 1, 1); f.transpedicular_decompression = set(b); items.append(("transped", b, ["transpedicular_decompression"], False))
    else:
        region = "C"
        if kind in ("acdf", "acdf_removal"):
            b = _block(rng, CERVICAL[1:], 1, 3)
            f.acdf = set(b); items.append(("acdf", b, ["acdf"], False))
            if rng.random() < 0.7:
                f.interbody_device = set(b); items.append(("device", b, ["interbody_device"], False))
            f.anterior_plate = _span(b); items.append(("plate", sort_levels(_span(b)), ["anterior_plate"], True))
            if kind == "acdf_removal":
                i = CERVICAL.index(b[-1])
                if i + 1 < len(CERVICAL):
                    old = [CERVICAL[i + 1]]
                    f.anterior_hardware_removal = _span(old)
                    items.insert(0, ("removal", sort_levels(_span(old)), ["anterior_hardware_removal"], True))
        elif kind == "cerv_lam":
            b = _block(rng, CERVICAL, 2, 4) if len(CERVICAL) >= 4 else CERVICAL
            f.decompression_full = set(b); items.append(("lam", b, ["decompression_full"], False))
        elif kind == "cerv_partial":
            b = _block(rng, CERVICAL[2:], 1, 2); f.decompression_partial = set(b); items.append(("partial", b, ["decompression_partial"], False))
        elif kind == "cda":
            b = _block(rng, CERVICAL[2:], 1, 2); f.cervical_arthroplasty = set(b); items.append(("cda", b, ["cervical_arthroplasty"], False))
    return Case(region=region, kind=kind, facts=f, items=items)


# --------------------------------------------------------------- rendering ----
def _short(space, style, rng):
    upper, lower = interspace_vertebrae(space)
    if style == "shorthand":
        lower_txt = lower[1:] if lower[0] == upper[0] else lower
        return f"{upper}{rng.choice(['-', '/'])}{lower_txt}"
    return space


def render_spaces(spaces, style, rng):
    spaces = sort_interspaces(spaces)
    if style == "range" and len(spaces) > 1:
        first, last = interspace_vertebrae(spaces[0])[0], interspace_vertebrae(spaces[-1])[1]
        return f"{first} {rng.choice(['to', 'through'])} {last}"
    if style == "spelled":
        words = []
        for s in spaces:
            a, b = interspace_vertebrae(s)
            if b == "S1":
                words.append("the lumbosacral junction")
            else:
                words.append(f"the {ORDINAL[a[1:]]} and {ORDINAL[b[1:]]} {REGION_WORD[a[0]]} levels")
        return " and ".join(words)
    parts = [_short(s, style, rng) for s in spaces]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def render_vertebrae(vertebrae, style, rng):
    vs = sort_levels(vertebrae)
    if len(vs) > 2 and style != "spelled":
        return f"{vs[0]} {rng.choice(['to', 'through'])} {vs[-1]}"
    return " and ".join(vs) if len(vs) <= 2 else ", ".join(vs[:-1]) + " and " + vs[-1]


def _cap(text):
    return text[0].upper() + text[1:]


@dataclass
class SyntheticNote:
    uid: str
    text: str
    messiness: str
    kind: str
    ambiguous: bool
    facts: Facts
    lines: list  # (text, [fact names]) for training the small extractor


def generate_note(uid, rng, messiness, split, kind=None) -> SyntheticNote:
    needs_decompression = messiness.startswith("lone_vertebra")
    needs_overstatable = messiness == "contradiction"
    for _ in range(200):
        case = sample_case(rng, kind)
        # lone-vertebra notes are decompression-only, so no other procedure line gives the interspace away
        has_lone = (len(case.items) == 1 and case.items[0][0] in ("lam", "partial") and len(case.items[0][1]) == 1)
        overstatable = [it for it in case.items if it[0] in ("plf", "tlif", "plif", "acdf", "lam")]
        if (not needs_decompression or has_lone) and (not needs_overstatable or overstatable):
            break
    else:
        raise RuntimeError("could not sample a case for " + messiness)

    style = messiness if messiness in ("range", "shorthand", "spelled") else "clean"
    lines = []  # (text, tags)
    region_word = REGION_WORD[case.region]
    all_spaces = sort_interspaces(case.facts.fused() | case.facts.decompression_full | case.facts.decompression_partial
                                  | case.facts.transpedicular_decompression | case.facts.reexploration_decompression
                                  | case.facts.cervical_arthroplasty)
    # the ambiguous variant must not leak the interspace through the diagnosis line
    dx_spaces = render_spaces(all_spaces, "clean", rng) if all_spaces and messiness != "lone_vertebra_ambiguous" else ""
    dx = rng.choice(["Spinal stenosis", "Degenerative disc disease", "Herniated nucleus pulposus", "Spondylosis with radiculopathy"])

    lines.append(("PREOPERATIVE DIAGNOSIS:", []))
    lines.append((f"{dx}, {region_word} spine" + (f", {dx_spaces}." if dx_spaces else "."), []))
    lines.append(("POSTOPERATIVE DIAGNOSIS:", []))
    lines.append(("Same.", []))
    lines.append(("PROCEDURES PERFORMED:", []))

    ambiguous = messiness == "lone_vertebra_ambiguous"
    lone_item = None
    if needs_decompression:
        lone_item = next(it for it in case.items if it[0] in ("lam", "partial") and len(it[1]) == 1)

    for n, (key, levels, tags, is_vertebra) in enumerate(case.items, start=1):
        if is_vertebra:
            where = render_vertebrae(levels, style, rng)
        elif lone_item is not None and (key, levels) == (lone_item[0], lone_item[1]):
            where = interspace_vertebrae(levels[0])[0]  # "L4" for L4-L5
        else:
            where = render_spaces(levels, style, rng)
        listed = where
        if messiness == "contradiction" and not is_vertebra and key in ("plf", "tlif", "plif", "acdf", "lam"):
            spaces = case.region == "L" and LUMBAR or CERVICAL
            ordered = sort_interspaces(levels)
            last, first = spaces.index(ordered[-1]), spaces.index(ordered[0])
            extra = spaces[last + 1] if last + 1 < len(spaces) else spaces[first - 1]
            listed = render_spaces(list(levels) + [extra], style, rng)  # overstated in the list only
        p = phrase(rng, key, split)
        text = f"{n}. {_cap(listed)} {p}." if rng.random() < 0.5 else f"{n}. {_cap(p)}, {listed}."
        # an overstated list line still describes the procedure; its tag stays, its levels are wrong
        lines.append((text, tags))

    lines.append(("ANESTHESIA:", []))
    lines.append(("General endotracheal.", []))
    lines.append(("ESTIMATED BLOOD LOSS:", []))
    lines.append((f"{rng.choice([50, 100, 150, 250, 400])} mL.", []))
    lines.append(("INDICATIONS:", []))
    history = f"The patient is a {rng.randint(34, 81)}-year-old with {dx.lower()} and radicular symptoms despite conservative care."
    lines.append((history, []))
    if messiness == "distractor":
        other = [s for s in (LUMBAR if case.region == "L" else CERVICAL) if s not in all_spaces]
        prior = rng.choice(other)
        lines.append((f"He had a prior {rng.choice(['laminectomy', 'fusion', 'discectomy'])} at {prior} in {rng.randint(2001, 2019)}, "
                      f"which was not revisited today.", []))

    lines.append(("DESCRIPTION OF PROCEDURE:", []))
    posterior = any(k in ("lam", "partial", "plf", "tlif", "plif", "redo", "transped", "screws") for k, *_ in case.items)
    if messiness != "missing_approach":
        if posterior:
            lines.append(("The patient was placed prone on the Jackson table after induction of general anesthesia.", []))
            lines.append(("A midline posterior incision was made and subperiosteal dissection exposed the posterior elements.", []))
        else:
            lines.append(("The patient was placed supine with the neck in slight extension." if case.region == "C"
                          else "The patient was placed supine and a retroperitoneal approach was performed.", []))
            lines.append(("An anterior approach was used to expose the disc spaces.", []))
    else:
        lines.append(("After induction of general anesthesia the patient was positioned, prepped and draped.", []))

    for key, levels, tags, is_vertebra in case.items:
        if is_vertebra:
            where = render_vertebrae(levels, "clean" if style == "spelled" else style, rng)
        elif lone_item is not None and (key, levels) == (lone_item[0], lone_item[1]):
            v = interspace_vertebrae(levels[0])[0]
            where = v if ambiguous else f"{v}, decompressing the {levels[0]} interspace"
        else:
            where = render_spaces(levels, "clean" if style == "spelled" else style, rng)
        body = {
            "lam": f"A {phrase(rng, 'lam', split)} was performed at {where} and the thecal sac was decompressed.",
            "partial": f"A {phrase(rng, 'partial', split)} was performed at {where} and the nerve root was freed.",
            "plf": f"The transverse processes were decorticated and a {phrase(rng, 'plf', split)} was performed at {where} with local autograft.",
            "tlif": f"A facetectomy was performed and the disc space was prepared for {phrase(rng, 'tlif', split)} at {where}.",
            "plif": f"Bilateral discectomy was performed and {phrase(rng, 'plif', split)} completed at {where}.",
            "alif": f"The disc was excised and {phrase(rng, 'alif', split)} performed at {where}.",
            "acdf": f"A discectomy was performed and {phrase(rng, 'acdf', split)} completed at {where}.",
            "redo": f"Scar was dissected from the dura and a {phrase(rng, 'redo', split)} was performed at {where}.",
            "transped": f"A {phrase(rng, 'transped', split)} was performed at {where} and the foraminal fragment removed.",
            "cda": f"After discectomy a {phrase(rng, 'cda', split)} was performed at {where}.",
            "screws": f"{_cap(phrase(rng, 'screws', split))} was placed at {where} and rods were secured.",
            "plate": f"An {phrase(rng, 'plate', split).replace('placement of an ', '')} was secured from {where}.",
            "device": f"Interbody devices were placed at {where}.",
            "removal": f"The old plate spanning {where} was removed ({phrase(rng, 'removal', split)}).",
        }[key]
        lines.append((body, tags))
    lines.append(("The wound was irrigated and closed in layers. The patient tolerated the procedure well.", []))

    text = "\n".join(t for t, _ in lines)
    return SyntheticNote(uid=uid, text=text, messiness=messiness, kind=case.kind, ambiguous=ambiguous,
                         facts=case.facts, lines=lines)


def generate(n: int, seed: int, split: str, messiness=None, prefix="syn") -> list[SyntheticNote]:
    """n notes; messiness=None mixes all types (training), a list cycles through them (stress test)."""
    rng = random.Random(seed)
    notes = []
    for i in range(n):
        m = messiness[i % len(messiness)] if messiness else rng.choice(MESSINESS)
        notes.append(generate_note(f"{prefix}-{i:04d}", rng, m, split))
    return notes


def to_frames(notes):
    """(notes table in extractor input format, labels table in labels.csv format)."""
    import pandas as pd

    note_rows, label_rows = [], []
    for n in notes:
        note_rows.append({"uid": n.uid, "op_note": n.text, "messiness": n.messiness, "kind": n.kind,
                          "ambiguous": n.ambiguous, "line_tags": json.dumps(n.lines)})
        label_rows.append({"uid": n.uid, "sample_name": f"synthetic {n.kind} ({n.messiness})", **n.facts.to_row(),
                           "gold_codes": format_codes(facts_to_codes(n.facts)), "labeler": "generator",
                           "confidence": "low" if n.ambiguous else "high", "messiness": n.messiness})
    return pd.DataFrame(note_rows), pd.DataFrame(label_rows)

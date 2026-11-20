"""Baseline 1: keyword + regex rules on the note text, no LLM.

Reads the procedure list at the top of the note (before the narrative), finds technique
keywords on each line, and attaches the levels written on that same line.
"""

import re

from .facts import Facts
from .levels import ORDER, RANK, contiguous_interspaces, sort_levels

# The procedure list ends where the narrative starts
NARRATIVE = re.compile(
    r"\n\s*(?:INDICATIONS?|HISTORY|DESCRIPTION OF (?:THE )?(?:PROCEDURE|OPERATION)|PROCEDURE IN DETAIL"
    r"|DETAILS OF (?:THE )?(?:PROCEDURE|OPERATION)|OPERATIVE (?:TECHNIQUE|PROCEDURE|NOTE|DETAILS)|TECHNIQUE|FINDINGS)\b",
    re.I,
)

LEVEL = r"(?:[CTL]\d{1,2}|S1)"
RANGE = re.compile(rf"\b({LEVEL})\s*(?:-|to|through|thru)\s*({LEVEL}|\d{{1,2}})\b", re.I)
SINGLE = re.compile(rf"\b({LEVEL})\b", re.I)

KEYWORDS = {
    "posterior_interbody": re.compile(r"\bT?LIF\b|\bPLIF\b|transforaminal|posterior lumbar interbody", re.I),
    "anterior_interbody": re.compile(r"\bALIF\b|\bXLIF\b|\bLLIF\b|anterior lumbar (?:interbody )?fusion|lateral (?:lumbar )?interbody|anterior (?:exposure )?dis[ck]ectomy and fusion", re.I),
    "acdf": re.compile(r"\bACDF\b|anterior cervical dis[ck]ectomy|anterior cervical (?:interbody )?fusion|anterior cervical arthrodesis", re.I),
    "posterolateral": re.compile(r"posterolateral|posterior (?:spinal |spine )?fusion|posterior arthrodesis|intertransverse", re.I),
    "decompression_full": re.compile(r"\blaminectom", re.I),
    "decompression_partial": re.compile(r"laminotom|hemilaminotom|microdis[ck]ectom|dis[ck]ectom|foraminotom|transpedicular decompression", re.I),
    "interbody_device": re.compile(r"\bcage|spacer|interbody device|intervertebral (?:prosthetic )?device|\bPEEK\b|biomechanical device", re.I),
    "posterior_instrumented": re.compile(r"pedicle screw|segmental (?:instrumentation|fixation)|posterior instrumentation|\bfixation\b|lateral mass screw|\brods?\b", re.I),
    "anterior_plate": re.compile(r"\bplat(?:e|ing)\b", re.I),
    "transpedicular_decompression": re.compile(r"transpedicular|transfacet|far[- ]lateral|extraforaminal", re.I),
    "reexploration_decompression": re.compile(r"\bredo\b|re-?exploration|recurrent (?:dis[ck] )?herniation", re.I),
    "cervical_arthroplasty": re.compile(r"arthroplasty|artificial dis[ck]|dis[ck] replacement|prosthetic dis[ck]", re.I),
    "anterior_hardware_removal": re.compile(r"removal of (?:the )?(?:old |previous |prior )?(?:anterior )?(?:instrumentation|hardware|plate)", re.I),
}


def procedure_section(note: str) -> str:
    m = NARRATIVE.search(note)
    return note[: m.start()] if m and m.start() > 40 else note


def vertebrae_on_line(line: str) -> set:
    """All vertebrae named on a line, expanding ranges ('L4 to S1' -> L4, L5, S1; 'L4-5' -> L4, L5)."""
    found = set()
    for a, b in RANGE.findall(line):
        a = a.upper()
        b = b.upper() if not b.isdigit() else f"{a[0]}{b}"
        if a in RANK and b in RANK and RANK[a] <= RANK[b]:
            found.update(v for v in ORDER[RANK[a]: RANK[b] + 1] if v != "L6")
    for v in SINGLE.findall(line):
        if v.upper() in RANK:
            found.add(v.upper())
    return found


def extract(note: str) -> Facts:
    facts = Facts()
    lines = re.split(r"\n|(?<=\.)\s+(?=\d+\.)", procedure_section(note))
    for line in lines:
        vertebrae = vertebrae_on_line(line)
        if not vertebrae:
            continue
        spaces = set(contiguous_interspaces(vertebrae))
        if not spaces and len(vertebrae) == 1:
            # a single vertebra ("L4 laminectomy"): guess the interspace below it
            v = sort_levels(vertebrae)[0]
            nxt = "S1" if v == "L5" else (ORDER[RANK[v] + 1] if RANK[v] + 1 < len(ORDER) else None)
            spaces = {f"{v}-{nxt}"} if nxt else set()
        for name, pattern in KEYWORDS.items():
            if not pattern.search(line):
                continue
            if name in ("posterior_instrumented", "anterior_plate", "anterior_hardware_removal"):
                getattr(facts, name).update(vertebrae)
            else:
                getattr(facts, name).update(spaces)
    # transpedicular / redo decompressions replace the generic decompression keyword at the same space
    special = facts.transpedicular_decompression | facts.reexploration_decompression
    facts.decompression_partial -= special
    facts.decompression_full -= special
    facts.cervical_arthroplasty = {s for s in facts.cervical_arthroplasty if s.startswith("C")}
    facts.decompression_partial -= facts.cervical_arthroplasty
    # a device only counts where an interbody fusion was found
    facts.interbody_device &= facts.interbody()
    return facts

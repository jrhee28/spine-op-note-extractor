"""Stage 1: make one extraction internally consistent with a weighted CSP.

The extractor fills ~35 fields independently, so they can contradict each other
(a TLIF level missing from AnyFusion, an ACDF level listed as lumbar, ACDF with no
anterior approach). We fix each extraction with the smallest-cost set of edits:

  variables  x[f, level] in {0, 1}   (is `level` in field f after repair?)
             x[position] in {NO, YES}
  unary      cost reliability[f] if x differs from what the extractor said
  hard       subset rules   (TLIF level -> AnyFusion level -> SpineLevels level, ...)
             region rules   (ACDF only cervical, TLIF/ALIF/XLIF/PLIF only lumbar)
             union rule     (InterbodyDevice level -> some interbody fusion at that level)
             position rules (ACDF -> supine, posterior fusion -> prone or lateral, ...)

Level rules only link fields at the SAME level, so the CSP splits into one small
problem per level (exact, fast). Positions form one more small problem.
"""

import math

from .csp import WeightedCSP, solve
from .levels import RANK, format_levels, parse_levels, region

LEVEL_FIELDS = [
    "SpineLevels", "AnyFusion", "AnyDecompression",
    "SurgicalApproachPosterior", "SurgicalApproachLateral", "SurgicalApproachAnterior",
    "TLIF", "PLIF", "ALIF", "XLIF", "ACDF",
    "PosterolateralFusion", "InstrumentedFusion", "InterbodyDevice", "AnteriorPlate",
    "PartialDecompression",
    "CDA", "TranspedicularDecompression", "RevisionDecompression", "AnteriorHardwareRemoval",
]
POSITION_FIELDS = ["PatientPositionProne", "PatientPositionSupine", "PatientPositionLateral"]

# child -> parents: a level in the child field must also be in every parent field
SUBSET_RULES = {
    "TLIF": ["AnyFusion", "SurgicalApproachPosterior"],
    "PLIF": ["AnyFusion", "SurgicalApproachPosterior"],
    "PosterolateralFusion": ["AnyFusion", "SurgicalApproachPosterior"],
    "InstrumentedFusion": ["SurgicalApproachPosterior"],
    "ALIF": ["AnyFusion", "SurgicalApproachAnterior"],
    "XLIF": ["AnyFusion", "SurgicalApproachLateral"],
    "ACDF": ["AnyFusion", "SurgicalApproachAnterior"],
    "AnteriorPlate": ["SurgicalApproachAnterior"],
    "PartialDecompression": ["AnyDecompression"],
    "CDA": ["SurgicalApproachAnterior"],
    "TranspedicularDecompression": ["AnyDecompression", "SurgicalApproachPosterior"],
    "RevisionDecompression": ["AnyDecompression"],
    "AnteriorHardwareRemoval": ["SurgicalApproachAnterior"],
}
for _f in LEVEL_FIELDS:  # every procedure level is a level operated on
    if _f != "SpineLevels":
        SUBSET_RULES.setdefault(_f, []).append("SpineLevels")
# InterbodyDevice level -> at least one of these at the same level
INTERBODY_FIELDS = ["TLIF", "PLIF", "ALIF", "XLIF", "ACDF"]
# Region limits (levels outside are forbidden in that field)
LUMBAR_OK = {f"L{i}" for i in range(1, 7)} | {"S1", "T12"}
CERVICAL_OK = {f"C{i}" for i in range(1, 8)} | {"T1"}
REGION_LIMITS = {"TLIF": LUMBAR_OK, "PLIF": LUMBAR_OK, "ALIF": LUMBAR_OK, "XLIF": LUMBAR_OK, "ACDF": CERVICAL_OK,
                 "CDA": CERVICAL_OK, "TranspedicularDecompression": LUMBAR_OK}

# Cost of changing the extractor's answer for a field: specific procedure fields are trusted
# more than broad summary fields, so contradictions are fixed in the broad field first.
# The approach is the exception among the broad fields. Every note states it outright
# ("supine", "anterior neck incision"), so it outranks the hardware and graft fields (2.0):
# an anterior plate reported as posterior instrumentation is removed, where the first version
# (approach = 1.0) kept it and invented a posterior approach to match. Named techniques
# (TLIF, ACDF = 3.0) still outrank the approach.
RELIABILITY = {
    "SpineLevels": 0.5, "AnyFusion": 1.0, "AnyDecompression": 1.0,
    "SurgicalApproachPosterior": 2.5, "SurgicalApproachLateral": 2.5, "SurgicalApproachAnterior": 2.5,
    "TLIF": 3.0, "PLIF": 3.0, "ALIF": 3.0, "XLIF": 3.0, "ACDF": 3.0,
    "PosterolateralFusion": 2.0, "InstrumentedFusion": 2.0, "InterbodyDevice": 2.0, "AnteriorPlate": 2.0,
    "PartialDecompression": 2.0,
    "CDA": 3.0, "TranspedicularDecompression": 2.0, "RevisionDecompression": 2.0, "AnteriorHardwareRemoval": 2.0,
    "PatientPositionProne": 1.0, "PatientPositionSupine": 1.0, "PatientPositionLateral": 1.2,  # lateral is rarer, so prefer prone on ties
}


def _level_csp(observed: dict, level: str) -> WeightedCSP:
    csp = WeightedCSP()
    for f in LEVEL_FIELDS:
        o = 1 if level in observed[f] else 0
        allowed = [0, 1] if level in REGION_LIMITS.get(f, RANK) else [0]
        csp.add_variable(f, allowed)
        csp.add_factor([f], lambda x, o=o, w=RELIABILITY[f]: 0.0 if x == o else w, name=f"keep {f}")
    for child, parents in SUBSET_RULES.items():
        for parent in parents:
            csp.add_factor([child, parent], lambda c, p: math.inf if c and not p else 0.0, name=f"{child} -> {parent}")
    csp.add_factor(
        ["InterbodyDevice"] + INTERBODY_FIELDS,
        lambda dev, *ib: math.inf if dev and not any(ib) else 0.0,
        name="InterbodyDevice -> interbody fusion",
    )
    return csp


def _position_csp(observed: dict, repaired_levels: dict) -> WeightedCSP:
    csp = WeightedCSP()
    for f in POSITION_FIELDS:
        o = observed[f]
        csp.add_variable(f, ["NO", "YES"])
        csp.add_factor([f], lambda x, o=o, w=RELIABILITY[f]: 0.0 if x == o else w, name=f"keep {f}")
    has = lambda *fs: any(repaired_levels[f] for f in fs)
    if has("ACDF", "ALIF", "AnteriorPlate", "CDA"):
        csp.add_factor(["PatientPositionSupine", "PatientPositionLateral"],
                       lambda s, l: 0.0 if "YES" in (s, l) else math.inf, name="anterior surgery -> supine or lateral")
    if has("XLIF"):
        csp.add_factor(["PatientPositionLateral"], lambda l: 0.0 if l == "YES" else math.inf, name="XLIF -> lateral")
    if has("TLIF", "PLIF", "PosterolateralFusion", "InstrumentedFusion"):
        csp.add_factor(["PatientPositionProne", "PatientPositionLateral"],
                       lambda p, l: 0.0 if "YES" in (p, l) else math.inf, name="posterior fusion -> prone or lateral")
    return csp


def repair(extraction: dict) -> tuple[dict, list[str]]:
    """Return (repaired copy of the extraction row, list of human-readable edits).

    `extraction` is one row of the extractor's sheet (field -> 'L4 | L5' / 'YES' / 'NO').
    Fields that are missing from the row (older extractor runs) are treated as empty.
    """
    observed = {f: parse_levels(extraction.get(f, "")) for f in LEVEL_FIELDS}
    observed.update({f: str(extraction.get(f, "NO")).strip().upper() or "NO" for f in POSITION_FIELDS})

    mentioned = set().union(*(observed[f] for f in LEVEL_FIELDS))
    repaired = {f: set() for f in LEVEL_FIELDS}
    edits = []
    for level in mentioned:
        results = solve(_level_csp(observed, level), k=1)
        if not results:  # cannot happen (all-zero is always allowed), kept for safety
            continue
        assignment = results[0][1]
        for f in LEVEL_FIELDS:
            if assignment[f]:
                repaired[f].add(level)
            if assignment[f] != (level in observed[f]):
                edits.append(f"{'added' if assignment[f] else 'removed'} {level} {'to' if assignment[f] else 'from'} {f}")

    results = solve(_position_csp(observed, repaired), k=1)
    positions = results[0][1] if results else {f: observed[f] for f in POSITION_FIELDS}
    for f in POSITION_FIELDS:
        if positions[f] != observed[f]:
            edits.append(f"set {f} to {positions[f]}")

    out = dict(extraction)
    out.update({f: format_levels(repaired[f]) for f in LEVEL_FIELDS})
    out.update(positions)
    return out, sorted(edits)


def contradictions(extraction: dict) -> int:
    """How many edits the repair needed: a simple per-extraction inconsistency score."""
    return len(repair(extraction)[1])

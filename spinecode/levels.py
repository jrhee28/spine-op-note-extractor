"""Spine level helpers: parse level lists, order vertebrae, and map vertebrae to interspaces.

The extractor reports vertebrae ("L4 | L5 | S1"). Billing codes count interspaces
(the disc spaces between adjacent vertebrae: "L4-L5", "L5-S1"). This module only
does the deterministic parts; the uncertain vertebra -> interspace step lives in
interspaces.py (the Bayes net).
"""

import re

# Canonical craniocaudal order. L6 exists in some patients (transitional anatomy).
ORDER = (
    ["Occiput"]
    + [f"C{i}" for i in range(1, 8)]
    + [f"T{i}" for i in range(1, 13)]
    + [f"L{i}" for i in range(1, 7)]
    + [f"S{i}" for i in range(1, 6)]
    + [f"Co{i}" for i in range(1, 5)]
    + ["Pelvis"]
)
RANK = {v: i for i, v in enumerate(ORDER)}


def region(vertebra: str) -> str:
    """'C5' -> 'cervical', 'T12' -> 'thoracic', 'L4' -> 'lumbar', 'S1' -> 'sacral'."""
    if vertebra.startswith("Co") or vertebra in ("Occiput", "Pelvis"):
        return "other"
    return {"C": "cervical", "T": "thoracic", "L": "lumbar", "S": "sacral"}.get(vertebra[:1], "other")


def parse_levels(value) -> set[str]:
    """'L4 | L5' (the extractor's sheet format) or 'L4, L5' or a list -> {'L4', 'L5'}. Blank -> empty set."""
    if value is None:
        return set()
    if isinstance(value, (list, tuple, set)):
        items = value
    else:
        text = str(value).strip()
        if not text or text.lower() == "nan":
            return set()
        items = re.split(r"[|,;]", text)
    return {item.strip() for item in items if item and item.strip() in RANK}


def sort_levels(levels) -> list[str]:
    return sorted(levels, key=RANK.__getitem__)


def format_levels(levels) -> str:
    return " | ".join(sort_levels(levels))


def next_vertebra(v: str):
    """The vertebra directly below v in ORDER, skipping L6 unless the note uses it."""
    i = RANK[v] + 1
    return ORDER[i] if i < len(ORDER) else None


def interspace(upper: str, lower: str) -> str:
    return f"{upper}-{lower}"


def adjacent_interspaces(vertebrae, has_l6: bool = False) -> list[str]:
    """All interspaces touching the given vertebrae, i.e. the candidates the Bayes net reasons over.

    For each listed vertebra v we add the interspace above it and the one below it.
    """
    out = set()
    for v in vertebrae:
        above = _above(v, has_l6)
        below = _below(v, has_l6)
        if above:
            out.add(interspace(above, v))
        if below:
            out.add(interspace(v, below))
    return sort_interspaces(out)


def contiguous_interspaces(vertebrae, has_l6: bool = False) -> list[str]:
    """Interspaces whose BOTH vertebrae are listed. 'L4 | L5 | S1' -> ['L4-L5', 'L5-S1'].

    This is the natural reading for fusions, where both bones of a fused segment are listed.
    """
    vs = set(vertebrae)
    out = []
    for v in sort_levels(vs):
        below = _below(v, has_l6)
        if below in vs:
            out.append(interspace(v, below))
    return out


def interspace_vertebrae(space: str) -> tuple[str, str]:
    upper, lower = space.split("-")
    return upper, lower


def sort_interspaces(spaces) -> list[str]:
    return sorted(spaces, key=lambda s: RANK[interspace_vertebrae(s)[0]])


def interspace_region(space: str) -> str:
    """Region used for coding: an interspace is lumbar if its upper vertebra is lumbar (L5-S1 is lumbar)."""
    return region(interspace_vertebrae(space)[0])


def _below(v: str, has_l6: bool):
    if v == "L5" and not has_l6:
        return "S1"
    nxt = next_vertebra(v)
    if nxt is None or region(nxt) == "other" or nxt.startswith("S") and v.startswith("S"):
        return None
    return nxt


def _above(v: str, has_l6: bool):
    if v == "S1":
        return "L6" if has_l6 else "L5"
    i = RANK[v] - 1
    if i < 0:
        return None
    prev = ORDER[i]
    if region(prev) == "other" or prev == "L6" and not has_l6:
        return None
    return prev

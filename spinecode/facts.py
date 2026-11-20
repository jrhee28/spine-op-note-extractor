"""The structured facts the coder needs, in interspace form, plus helpers to read and write them.

Facts are what a human labeler fills in (data/labels.csv, data/expert_cases.csv) and what the
pipeline predicts. Codes are derived from facts by codes.py.
"""

from dataclasses import dataclass, field, fields

from .levels import format_levels, parse_levels, sort_interspaces, sort_levels

# Interspace-valued fact columns (values like "L4-L5 | L5-S1")
INTERSPACE_FACTS = [
    "posterior_interbody",     # TLIF / PLIF interspaces (lumbar)
    "posterolateral",          # posterior / posterolateral arthrodesis interspaces (lumbar or cervical)
    "anterior_interbody",      # ALIF / XLIF / LLIF interspaces (lumbar)
    "acdf",                    # anterior cervical discectomy and fusion interspaces
    "decompression_full",      # laminectomy-type decompression interspaces
    "decompression_partial",   # laminotomy / hemilaminotomy / microdiscectomy interspaces
    "interbody_device",        # interspaces with a cage / spacer / interbody device
    "transpedicular_decompression",  # transpedicular / far-lateral (extraforaminal) decompression interspaces
    "reexploration_decompression",   # redo decompression through scar at a previously operated interspace
    "cervical_arthroplasty",   # cervical total disc replacement interspaces (no fusion)
]
# Vertebra-valued fact columns (values like "L4 | L5 | S1")
VERTEBRA_FACTS = [
    "posterior_instrumented",  # vertebrae spanned by posterior screws / rods / hooks
    "anterior_plate",          # vertebrae spanned by an anterior plate
    "anterior_hardware_removal",  # vertebrae spanned by OLD anterior instrumentation that was removed
]
FACT_COLUMNS = INTERSPACE_FACTS + VERTEBRA_FACTS


@dataclass
class Facts:
    posterior_interbody: set = field(default_factory=set)
    posterolateral: set = field(default_factory=set)
    anterior_interbody: set = field(default_factory=set)
    acdf: set = field(default_factory=set)
    decompression_full: set = field(default_factory=set)
    decompression_partial: set = field(default_factory=set)
    interbody_device: set = field(default_factory=set)
    transpedicular_decompression: set = field(default_factory=set)
    reexploration_decompression: set = field(default_factory=set)
    cervical_arthroplasty: set = field(default_factory=set)
    posterior_instrumented: set = field(default_factory=set)
    anterior_plate: set = field(default_factory=set)
    anterior_hardware_removal: set = field(default_factory=set)

    @classmethod
    def from_row(cls, row) -> "Facts":
        """Build from a dict-like row with the FACT_COLUMNS (blank / NaN = empty)."""
        kwargs = {}
        for name in INTERSPACE_FACTS:
            kwargs[name] = parse_interspaces(row.get(name, ""))
        for name in VERTEBRA_FACTS:
            kwargs[name] = parse_levels(row.get(name, ""))
        return cls(**kwargs)

    def to_row(self) -> dict:
        row = {}
        for f in fields(self):
            value = getattr(self, f.name)
            row[f.name] = " | ".join(sort_interspaces(value)) if f.name in INTERSPACE_FACTS else format_levels(value)
        return row

    def fused(self) -> set:
        return self.posterior_interbody | self.posterolateral | self.anterior_interbody | self.acdf

    def interbody(self) -> set:
        return self.posterior_interbody | self.anterior_interbody | self.acdf


def parse_interspaces(value) -> set:
    """'L4-L5 | L5-S1' or 'L4-5, L5-S1' -> {'L4-L5', 'L5-S1'}. Shorthand 'L4-5' is expanded."""
    import re

    from .levels import RANK

    if value is None:
        return set()
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return set()
    out = set()
    for item in re.split(r"[|,;]", text):
        item = item.strip().upper().replace(" ", "")
        m = re.fullmatch(r"([CTLS])(\d{1,2})-([CTLS])?(\d{1,2})", item)
        if not m:
            continue
        upper = f"{m.group(1)}{m.group(2)}"
        lower = f"{m.group(3) or m.group(1)}{m.group(4)}"
        if upper in RANK and lower in RANK:
            out.add(f"{upper}-{lower}")
    return out


def vertebra_count(vertebrae: set) -> int:
    """Number of vertebrae spanned (inclusive) by the listed vertebrae, e.g. L4,S1 -> 3 (L4, L5, S1)."""
    if not vertebrae:
        return 0
    from .levels import RANK

    ordered = sort_levels(vertebrae)
    span = RANK[ordered[-1]] - RANK[ordered[0]] + 1
    # L6 sits between L5 and S1 in ORDER; skip it unless the note actually lists it
    if "L6" not in vertebrae and RANK[ordered[0]] < RANK["L6"] < RANK[ordered[-1]]:
        span -= 1
    return span

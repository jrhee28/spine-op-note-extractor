"""Learn the Bayes net's parameters from labeled notes by maximum likelihood.

With hand labels the hidden variables are observed (we know which interspaces were operated
on), so the estimates are counts, as in CS221's fully-observed Bayes net learning:

    leak     = P(extractor lists a vertebra | no operated interspace touches it)
    q        = chosen so that P(listed | k touching) = 1 - (1 - leak)(1 - q)^k fits the counts for k = 1, 2
    start    = P(block starts at an interspace | before the block)
    cont     = P(next interspace is operated on | this one is)
    restart  = P(a second block starts | after the first)

all with Laplace smoothing. Fusion fields and decompression fields get separate parameters.

To keep evaluation honest, run_pipeline.py --learn-params fits these leave-one-note-out:
each note is processed with parameters learned from the OTHER labeled notes only.
"""

import math
from collections import Counter

from .consistency import repair
from .facts import parse_interspaces
from .interspaces import NoisyOrParams, spine_interspaces, spine_vertebrae
from .levels import interspace_vertebrae
from .pipeline import PipelineConfig, field_levels

# group -> [(extractor fields, gold fact columns)]: the union of the fields reports the union of the columns
PAIRS = {
    "fusion": [
        (["TLIF", "PLIF"], ["posterior_interbody"]),
        (["PosterolateralFusion"], ["posterolateral"]),
        (["ALIF", "XLIF"], ["anterior_interbody"]),
        (["ACDF"], ["acdf"]),
        (["InterbodyDevice"], ["interbody_device"]),
        (["CDA"], ["cervical_arthroplasty"]),
    ],
    "decompression": [
        (["AnyDecompression"], ["decompression_full", "decompression_partial",
                                "transpedicular_decompression", "reexploration_decompression"]),
        (["PartialDecompression"], ["decompression_partial"]),
        (["TranspedicularDecompression"], ["transpedicular_decompression"]),
        (["RevisionDecompression"], ["reexploration_decompression"]),
    ],
}
SMOOTHING = 1.0


def note_statistics(runs: list[dict], gold_row, config: PipelineConfig = PipelineConfig()) -> dict:
    """Counts from one labeled note: {group: Counter}. Add these up over notes, then fit()."""
    if config.use_repair:
        runs = [repair(run)[0] for run in runs]
    stats = {group: Counter() for group in PAIRS}
    for group, pairs in PAIRS.items():
        for fields, columns in pairs:
            gold = set().union(*(parse_interspaces(gold_row.get(c, "")) for c in columns))
            has_l6 = any("L6" in s for s in gold)
            touching = Counter(v for s in gold for v in interspace_vertebrae(s))
            for run in runs:
                listed = set().union(*(field_levels(run, f, config) for f in fields))
                for v in spine_vertebrae(has_l6):
                    k = touching.get(v, 0)
                    stats[group]["n", k] += 1
                    stats[group]["listed", k] += int(v in listed)
            if gold:  # the block prior describes notes where the procedure happened
                state = 0
                for s in spine_interspaces(has_l6):
                    name = ("start", "cont", "restart")[state]
                    stats[group][name, int(s in gold)] += 1
                    if s in gold:
                        state = 1
                    elif state == 1:
                        state = 2
    return stats


def add(a: dict, b: dict, sign: int = 1) -> dict:
    out = {group: Counter(counts) for group, counts in a.items()}
    for group, counts in b.items():
        for key, n in counts.items():
            out[group][key] += sign * n
    return out


def _rate(counts: Counter, name: str) -> float:
    yes, no = counts[name, 1], counts[name, 0]
    return (yes + SMOOTHING) / (yes + no + 2 * SMOOTHING)


def fit_group(counts: Counter) -> NoisyOrParams:
    leak = (counts["listed", 0] + SMOOTHING) / (counts["n", 0] + 2 * SMOOTHING)

    def log_likelihood(q: float) -> float:
        total = 0.0
        for k in (1, 2):
            p = 1 - (1 - leak) * (1 - q) ** k
            total += (counts["listed", k] + SMOOTHING) * math.log(p) + (counts["n", k] - counts["listed", k] + SMOOTHING) * math.log(1 - p)
        return total

    q = max((i / 1000 for i in range(500, 1000)), key=log_likelihood)
    return NoisyOrParams(q=q, leak=leak, start=_rate(counts, "start"), cont=_rate(counts, "cont"),
                         restart=_rate(counts, "restart"))


def fit(stats: dict) -> tuple[NoisyOrParams, NoisyOrParams]:
    """(fusion parameters, decompression parameters) from summed note_statistics."""
    return fit_group(stats["fusion"]), fit_group(stats["decompression"])

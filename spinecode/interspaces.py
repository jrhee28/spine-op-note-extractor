"""Stage 2: a small Bayes net that turns vertebra lists into interspace probabilities.

The extractor lists vertebrae ("L4 | L5 | S1"); codes count interspaces (L4-L5, L5-S1).
For fusions both bones of a fused interspace are almost always listed, but decompressions
are often written by one vertebra ("L4 laminectomy"), which leaves L3-L4 vs L4-L5 open.

Model (one per field, per note):

    Z_s ~ Bernoulli(prior)                     hidden: was interspace s operated on?
    V_rv | Z ~ noisy-OR over the interspaces touching vertebra v
         P(V_rv = 1 | Z) = 1 - (1 - leak) * (1 - q) ** (number of active s touching v)

where V_rv = 1 if run r of the extractor listed vertebra v. Runs of the same LLM on the
same note are strongly correlated, so treating them as independent would make the model
overconfident (5 agreeing runs are not 5 independent witnesses). We therefore temper the
likelihood: the product over runs is raised to the power 1/R (a geometric mean), so all
runs together count as one observation and disagreement between runs shows up as
uncertainty instead of being outvoted. Inference is exact enumeration
over the candidate interspaces (those touching any listed vertebra), which is small.
"""

import itertools
from dataclasses import dataclass

from .levels import adjacent_interspaces, interspace_vertebrae, sort_levels


@dataclass
class NoisyOrParams:
    prior: float = 0.3   # P(interspace operated on) before reading the note
    q: float = 0.9       # P(a vertebra of an operated interspace gets listed)
    leak: float = 0.02   # P(a vertebra gets listed for no operated interspace)


FUSION_PARAMS = NoisyOrParams(prior=0.3, q=0.95, leak=0.02)
DECOMPRESSION_PARAMS = NoisyOrParams(prior=0.3, q=0.7, leak=0.05)

MAX_EXACT = 12  # above this many candidate interspaces, fall back to the contiguous reading


def interspace_posteriors(runs: list[set], params: NoisyOrParams = FUSION_PARAMS) -> dict:
    """runs: one vertebra set per extractor run. Returns {interspace: P(operated on | runs)}."""
    listed = set().union(*runs) if runs else set()
    if not listed:
        return {}
    has_l6 = "L6" in listed
    candidates = adjacent_interspaces(listed, has_l6=has_l6)
    if not candidates:
        return {}
    if len(candidates) > MAX_EXACT:
        return _fallback(runs, candidates)

    vertebrae = sort_levels({v for s in candidates for v in interspace_vertebrae(s)})
    touching = {v: [i for i, s in enumerate(candidates) if v in interspace_vertebrae(s)] for v in vertebrae}

    weights = []
    for z in itertools.product((0, 1), repeat=len(candidates)):
        k = sum(z)
        prior = params.prior ** k * (1 - params.prior) ** (len(z) - k)
        likelihood = 1.0
        for v in vertebrae:
            active = sum(z[i] for i in touching[v])
            p_listed = 1 - (1 - params.leak) * (1 - params.q) ** active
            for run in runs:
                likelihood *= p_listed if v in run else (1 - p_listed)
        weights.append((z, prior * likelihood ** (1.0 / len(runs))))

    total = sum(w for _, w in weights)
    if total == 0:
        return _fallback(runs, candidates)
    return {
        s: sum(w for z, w in weights if z[i]) / total
        for i, s in enumerate(candidates)
    }


def _fallback(runs, candidates):
    from .levels import contiguous_interspaces

    counts = {s: 0 for s in candidates}
    for run in runs:
        for s in contiguous_interspaces(run, has_l6="L6" in run):
            if s in counts:
                counts[s] += 1
    return {s: c / len(runs) for s, c in counts.items()}


def map_interspaces(posteriors: dict, threshold: float = 0.5) -> set:
    return {s for s, p in posteriors.items() if p >= threshold}

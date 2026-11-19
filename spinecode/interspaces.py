"""Stage 2: a small Bayes net that turns vertebra lists into interspace probabilities.

The extractor lists vertebrae ("L4 | L5 | S1"); codes count interspaces (L4-L5, L5-S1).
For fusions both bones of a fused interspace are almost always listed, but decompressions
are often written by one vertebra ("L4 laminectomy"), which leaves L3-L4 vs L4-L5 open.

Model (one per field, per note):

    Z_s in {0, 1}                              hidden: was interspace s operated on?
    V_rv | Z ~ noisy-OR over the interspaces touching vertebra v
         P(V_rv = 1 | Z) = 1 - (1 - leak) * (1 - q) ** (number of active s touching v)

where V_rv = 1 if run r of the extractor listed vertebra v.

Prior over Z. Surgeons operate on a contiguous block of levels, so the interspaces are not
independent. Walking down the spine, Z follows a three-state Markov chain (an HMM whose
emissions are the noisy-OR above):

    before the block  -> the block starts here with probability `start`
    inside the block  -> it continues to the next interspace with probability `cont`
    after the block   -> a second block starts with probability `restart` (rare: skip-level surgery)

The first version used an independent prior, P(Z_s = 1) = `prior` for every interspace. That
made "C3 | C4 | C5 | C6" look like two separate fusions (C3-C4 and C5-C6) almost as often as
three contiguous ones, and it cost accuracy on every three-level case. It is still available
(start=None) for the comparison in the report.

Runs of the same LLM on the same note are strongly correlated, so treating them as independent
would make the model overconfident (5 agreeing runs are not 5 independent witnesses). We
therefore temper the likelihood: the product over runs is raised to the power 1/R (a geometric
mean), so all runs together count as one observation and disagreement between runs shows up
as uncertainty instead of being outvoted. Inference is exact enumeration over the candidate
interspaces (those touching any listed vertebra), which is small.

The parameters can be set by hand (the defaults below) or learned from labeled notes by
maximum likelihood (learn.py).
"""

import itertools
import math
from dataclasses import dataclass
from typing import Optional

from .levels import ORDER, adjacent_interspaces, contiguous_interspaces, interspace_vertebrae, region, sort_levels


@dataclass
class NoisyOrParams:
    q: float = 0.9                  # P(a vertebra of an operated interspace gets listed)
    leak: float = 0.005             # P(a vertebra gets listed for no operated interspace)
    start: Optional[float] = 0.05   # block prior; None = independent interspaces with `prior`
    cont: float = 0.4
    restart: float = 0.02
    prior: float = 0.3              # only used when start is None (the first version of the model)


FUSION_PARAMS = NoisyOrParams(q=0.95, leak=0.005)
DECOMPRESSION_PARAMS = NoisyOrParams(q=0.85, leak=0.005)
# The first version: independent prior, and a low q for decompressions
V1_FUSION_PARAMS = NoisyOrParams(q=0.95, leak=0.02, start=None, prior=0.3)
V1_DECOMPRESSION_PARAMS = NoisyOrParams(q=0.7, leak=0.05, start=None, prior=0.3)

MAX_EXACT = 12  # above this many candidate interspaces, fall back to the contiguous reading


def spine_vertebrae(has_l6: bool = False) -> list[str]:
    """C1 ... L5, (L6), S1: the vertebrae that bound a codable interspace."""
    mobile = [v for v in ORDER if region(v) in ("cervical", "thoracic", "lumbar") and (v != "L6" or has_l6)]
    return mobile + ["S1"]


def spine_interspaces(has_l6: bool = False) -> list[str]:
    vs = spine_vertebrae(has_l6)
    return [f"{a}-{b}" for a, b in zip(vs, vs[1:])]


def log_block_prior(active: set, params: NoisyOrParams, has_l6: bool = False) -> float:
    """log P(Z) under the three-state chain, walking the whole spine top to bottom."""
    total, state = 0.0, 0  # 0 = before the block, 1 = inside it, 2 = after it
    for s in spine_interspaces(has_l6):
        p = (params.start, params.cont, params.restart)[state]
        if s in active:
            total += math.log(p)
            state = 1
        else:
            total += math.log(1 - p)
            if state == 1:
                state = 2
    return total


def interspace_joint(runs: list[set], params: NoisyOrParams = FUSION_PARAMS) -> list[tuple[frozenset, float]]:
    """runs: one vertebra set per extractor run. Returns the posterior over SETS of operated
    interspaces as [(set, probability), ...], most likely first. Keeping the joint (not just one
    probability per interspace) matters for a lone vertebra: "L4" means L3-L4 OR L4-L5, and
    sampling the two independently would also produce "neither" and "both"."""
    listed = set().union(*runs) if runs else set()
    if not listed:
        return [(frozenset(), 1.0)]
    has_l6 = "L6" in listed
    candidates = adjacent_interspaces(listed, has_l6=has_l6)
    if not candidates:
        return [(frozenset(), 1.0)]
    if len(candidates) > MAX_EXACT:
        return _contiguous_joint(runs)

    vertebrae = sort_levels({v for s in candidates for v in interspace_vertebrae(s)})
    touching = {v: [i for i, s in enumerate(candidates) if v in interspace_vertebrae(s)] for v in vertebrae}
    listed_count = {v: sum(v in run for run in runs) for v in vertebrae}

    scored = []
    for z in itertools.product((0, 1), repeat=len(candidates)):
        active = frozenset(s for s, on in zip(candidates, z) if on)
        if params.start is None:
            k = sum(z)
            log_prior = k * math.log(params.prior) + (len(z) - k) * math.log(1 - params.prior)
        else:
            log_prior = log_block_prior(active, params, has_l6)
        log_like = 0.0
        for v in vertebrae:
            p_listed = 1 - (1 - params.leak) * (1 - params.q) ** sum(z[i] for i in touching[v])
            log_like += listed_count[v] * math.log(p_listed) + (len(runs) - listed_count[v]) * math.log(1 - p_listed)
        scored.append((active, log_prior + log_like / len(runs)))  # 1/R: runs count as one observation

    top = max(score for _, score in scored)
    weights = [(active, math.exp(score - top)) for active, score in scored]
    total = sum(w for _, w in weights)
    joint = [(active, w / total) for active, w in weights if w / total > 1e-9]
    return sorted(joint, key=lambda item: (-item[1], sorted(item[0])))


def interspace_posteriors(runs: list[set], params: NoisyOrParams = FUSION_PARAMS) -> dict:
    """{interspace: P(operated on | runs)} for every candidate interspace."""
    listed = set().union(*runs) if runs else set()
    if not listed:
        return {}
    out = {s: 0.0 for s in adjacent_interspaces(listed, has_l6="L6" in listed)}
    for active, p in interspace_joint(runs, params):
        for s in active:
            out[s] = out.get(s, 0.0) + p
    return out


def sample_joint(joint: list[tuple[frozenset, float]], u: float) -> frozenset:
    """Draw one interspace set using the uniform number u. Fields that list the same vertebrae
    have the same joint, so giving them the same u makes them agree (a cage goes where the
    TLIF goes), which independent draws would not."""
    cumulative = 0.0
    for active, p in joint:
        cumulative += p
        if u < cumulative:
            return active
    return joint[-1][0]


def naive_interspace_set(run: set) -> frozenset:
    """Ablation (no Bayes net): the deterministic reading of one run. Every interspace with both
    vertebrae listed; a vertebra listed with no listed neighbor ("L4 laminectomy") is read as the
    interspace below it (the LABELING.md default)."""
    from .levels import _below, interspace

    has_l6 = "L6" in run
    spaces = set(contiguous_interspaces(run, has_l6=has_l6))
    touched = {v for s in spaces for v in interspace_vertebrae(s)}
    for v in run - touched:
        below = _below(v, has_l6)
        if below:
            spaces.add(interspace(v, below))
    return frozenset(spaces)


def naive_interspace_posteriors(runs: list[set]) -> dict:
    """Ablation (no Bayes net): P(interspace) = fraction of runs whose deterministic reading has it."""
    if not runs:
        return {}
    counts = {}
    for run in runs:
        for s in naive_interspace_set(run):
            counts[s] = counts.get(s, 0) + 1
    return {s: c / len(runs) for s, c in counts.items()}


def _contiguous_joint(runs):
    readings = {}
    for run in runs:
        key = frozenset(contiguous_interspaces(run, has_l6="L6" in run))
        readings[key] = readings.get(key, 0.0) + 1 / len(runs)
    return sorted(readings.items(), key=lambda item: (-item[1], sorted(item[0])))


def map_interspaces(posteriors: dict, threshold: float = 0.5) -> set:
    return {s for s, p in posteriors.items() if p >= threshold}

"""The full pipeline for one note: extractor runs -> repair -> Bayes net -> sampled worlds -> coding CSP.

    runs (rows from extract_spine_levels.py --runs N)
      -> consistency.repair() on each run                  (stage 1, CSP)
      -> interspace_posteriors() per field across runs     (stage 2, Bayes net)
      -> sample fact worlds (bootstrap over runs + Bayes-net ambiguity), map each to codes
      -> coding_csp.decide() on the code marginals          (stage 3, CSP)
      -> codes + margin; flag for review if margin is small
"""

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from . import coding_csp
from .codes import CodingConfig, facts_to_codes
from .consistency import repair
from .facts import Facts
from .interspaces import DECOMPRESSION_PARAMS, FUSION_PARAMS, interspace_posteriors
from .levels import parse_levels

FUSION_FIELDS = ["TLIF", "PLIF", "PosterolateralFusion", "ALIF", "XLIF", "ACDF", "InterbodyDevice"]
DECOMPRESSION_FIELDS = ["AnyDecompression", "PartialDecompression"]


@dataclass
class PipelineConfig:
    n_worlds: int = 300
    seed: int = 221
    use_repair: bool = True          # ablation: skip stage 1
    rule_weight: float = math.inf    # ablation: soft rules (e.g. 5.0) instead of hard
    flag_margin: float = 1.0         # flag when best and second-best code sets are this close (nats)
    coding: CodingConfig = field(default_factory=CodingConfig)


@dataclass
class NoteResult:
    uid: str
    facts: Facts                      # MAP facts (P >= 0.5), for extraction evaluation
    fact_probs: dict                  # fact column -> {interspace: P}
    codes: Counter                    # final code set from the CSP
    rules_codes: Counter              # codes from MAP facts with no CSP (ablation)
    margin: float
    flagged: bool
    n_runs: int
    n_edits: int                      # total stage-1 repairs across runs
    edits: list


def _union(*probs: dict) -> dict:
    """P(s in A or B ...) treating fields as independent noisy reports."""
    out = {}
    for p in probs:
        for s, v in p.items():
            out[s] = 1 - (1 - out.get(s, 0.0)) * (1 - v)
    return out


def _facts_from_fields(post: dict) -> dict:
    """Combine per-field interspace probabilities into fact-column probabilities."""
    partial = post["PartialDecompression"]
    full = {s: p * (1 - partial.get(s, 0.0)) for s, p in post["AnyDecompression"].items()}
    return {
        "posterior_interbody": _union(post["TLIF"], post["PLIF"]),
        "posterolateral": post["PosterolateralFusion"],
        "anterior_interbody": _union(post["ALIF"], post["XLIF"]),
        "acdf": post["ACDF"],
        "decompression_full": full,
        "decompression_partial": partial,
        "interbody_device": post["InterbodyDevice"],
    }


def _field_posteriors(field_runs: dict) -> dict:
    post = {f: interspace_posteriors(field_runs[f], FUSION_PARAMS) for f in FUSION_FIELDS}
    post.update({f: interspace_posteriors(field_runs[f], DECOMPRESSION_PARAMS) for f in DECOMPRESSION_FIELDS})
    return post


def fact_probabilities(runs: list[dict]) -> tuple[dict, dict, list]:
    """Returns (fact probabilities pooled over all runs, vertebra-fact lists per run,
    fact probabilities for each run on its own). The per-run version is what worlds are
    sampled from, so facts that one run reports together stay together."""
    field_runs = defaultdict(list)
    for run in runs:
        for f in FUSION_FIELDS + DECOMPRESSION_FIELDS + ["InstrumentedFusion", "AnteriorPlate"]:
            field_runs[f].append(parse_levels(run.get(f, "")))

    pooled = _facts_from_fields(_field_posteriors(field_runs))
    per_run = [
        _facts_from_fields(_field_posteriors({f: [field_runs[f][r]] for f in field_runs}))
        for r in range(len(runs))
    ]
    vertebra_samples = {
        "posterior_instrumented": field_runs["InstrumentedFusion"],
        "anterior_plate": field_runs["AnteriorPlate"],
    }
    return pooled, vertebra_samples, per_run


def map_facts(probs: dict, vertebra_samples: dict) -> Facts:
    facts = Facts(**{k: {s for s, p in v.items() if p >= 0.5} for k, v in probs.items()})
    for k, samples in vertebra_samples.items():
        # majority vote per vertebra across runs
        counts = Counter(v for run in samples for v in run)
        setattr(facts, k, {v for v, c in counts.items() if c * 2 > len(samples)})
    return facts


def code_marginals(per_run: list, vertebra_samples: dict, config: PipelineConfig) -> dict:
    """Sample fact worlds and tally code units. Each world first picks one extractor run
    (a bootstrap over runs, which keeps that run's facts correlated), then samples each
    interspace from that run's Bayes-net posterior (which carries the vertebra -> interspace
    ambiguity)."""
    rng = random.Random(config.seed)
    tallies = defaultdict(Counter)
    seen = set()
    worlds = []
    for _ in range(config.n_worlds):
        r = rng.randrange(len(per_run))
        facts = Facts(**{k: {s for s, p in v.items() if rng.random() < p} for k, v in per_run[r].items()})
        for k, samples in vertebra_samples.items():
            setattr(facts, k, set(samples[r]) if samples else set())
        codes = facts_to_codes(facts, config.coding)
        worlds.append(codes)
        seen.update(codes)
    for codes in worlds:
        for code in seen:
            tallies[code][codes.get(code, 0)] += 1
    return {c: Counter({u: n / config.n_worlds for u, n in t.items()}) for c, t in tallies.items()}


def run_note(uid: str, runs: list[dict], config: PipelineConfig = PipelineConfig()) -> NoteResult:
    edits = []
    if config.use_repair:
        repaired = []
        for i, run in enumerate(runs):
            fixed, run_edits = repair(run)
            repaired.append(fixed)
            edits.extend(f"run {i}: {e}" for e in run_edits)
        runs = repaired

    probs, vertebra_samples, per_run = fact_probabilities(runs)
    facts = map_facts(probs, vertebra_samples)
    marginals = code_marginals(per_run, vertebra_samples, config)
    codes, margin = coding_csp.decide(marginals, config.rule_weight)
    return NoteResult(
        uid=uid,
        facts=facts,
        fact_probs=probs,
        codes=codes,
        rules_codes=facts_to_codes(facts, config.coding),
        margin=margin,
        flagged=margin < config.flag_margin,
        n_runs=len(runs),
        n_edits=len(edits),
        edits=edits,
    )

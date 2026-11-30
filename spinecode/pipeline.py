"""The full pipeline for one note: extractor runs -> repair -> Bayes net -> sampled worlds -> coding CSP.

    runs (rows from extract_spine_levels.py --runs N)
      -> consistency.repair() on each run                  (stage 1, CSP)
      -> interspace_joint() per field, per run             (stage 2, Bayes net)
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
from .interspaces import (DECOMPRESSION_PARAMS, FUSION_PARAMS, NoisyOrParams, interspace_joint,
                          interspace_posteriors, naive_interspace_posteriors, naive_interspace_set, sample_joint)
from .levels import parse_levels

FUSION_FIELDS = ["TLIF", "PLIF", "PosterolateralFusion", "ALIF", "XLIF", "ACDF", "InterbodyDevice", "CDA"]
DECOMPRESSION_FIELDS = ["AnyDecompression", "PartialDecompression", "TranspedicularDecompression", "RevisionDecompression"]
VERTEBRA_FIELDS = ["InstrumentedFusion", "AnteriorPlate", "AnteriorHardwareRemoval"]


@dataclass
class PipelineConfig:
    n_worlds: int = 300
    seed: int = 221
    use_repair: bool = True          # ablation: skip stage 1
    use_bayes_net: bool = True       # ablation: deterministic vertebra -> interspace reading instead of stage 2
    use_material_check: bool = True  # drop "device" levels when the note names only a bone graft spacer (materials.py)
    rule_weight: float = math.inf    # ablation: soft rules (e.g. 5.0) instead of hard
    flag_margin: float = 1.0         # flag when best and second-best code sets are this close (nats)
    # The decompression codes (630xx) are posterior codes. A level reached only from the front
    # (an ACDF's discectomy) is a decompression to the extractor but not a laminectomy to the coder.
    posterior_decompression_only: bool = True
    fusion_params: NoisyOrParams = field(default_factory=lambda: FUSION_PARAMS)
    decompression_params: NoisyOrParams = field(default_factory=lambda: DECOMPRESSION_PARAMS)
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
    runner_up: Counter = field(default_factory=Counter)  # second-best code set from the CSP
    run_agreement: float = 1.0        # share of runs whose own reading gives the final code set
    uncertain: list = field(default_factory=list)       # facts the pipeline is unsure about: "fact interspace p"
    worlds: list = field(default_factory=list, repr=False)  # sampled (facts, codes), for asking questions
    flag_reason: str = ""


def field_levels(run: dict, name: str, config: PipelineConfig = PipelineConfig()) -> set:
    """The vertebrae one run lists for a field, after dropping front-only levels from decompressions."""
    levels = parse_levels(run.get(name, ""))
    if name in DECOMPRESSION_FIELDS and config.posterior_decompression_only:
        front_only = (parse_levels(run.get("SurgicalApproachAnterior", ""))
                      | parse_levels(run.get("SurgicalApproachLateral", ""))) - parse_levels(run.get("SurgicalApproachPosterior", ""))
        levels = levels - front_only
    return levels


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
        "transpedicular_decompression": post["TranspedicularDecompression"],
        "reexploration_decompression": post["RevisionDecompression"],
        "cervical_arthroplasty": post["CDA"],
    }


def _params(name: str, config: PipelineConfig) -> NoisyOrParams:
    return config.decompression_params if name in DECOMPRESSION_FIELDS else config.fusion_params


def fact_probabilities(runs: list[dict], config: PipelineConfig = PipelineConfig()) -> tuple[dict, dict, list]:
    """Returns (fact probabilities pooled over all runs, vertebra-fact lists per run, and for each
    run the posterior over interspace SETS for every field). Worlds are sampled from the per-run
    version, so facts that one run reports together stay together."""
    field_runs = {f: [field_levels(run, f, config) for run in runs]
                  for f in FUSION_FIELDS + DECOMPRESSION_FIELDS + VERTEBRA_FIELDS}
    names = FUSION_FIELDS + DECOMPRESSION_FIELDS
    if config.use_bayes_net:
        pooled = {f: interspace_posteriors(field_runs[f], _params(f, config)) for f in names}
        per_run = [{f: interspace_joint([field_runs[f][r]], _params(f, config)) for f in names}
                   for r in range(len(runs))]
    else:
        pooled = {f: naive_interspace_posteriors(field_runs[f]) for f in names}
        per_run = [{f: [(naive_interspace_set(field_runs[f][r]), 1.0)] for f in names} for r in range(len(runs))]
    vertebra_samples = {
        "posterior_instrumented": field_runs["InstrumentedFusion"],
        "anterior_plate": field_runs["AnteriorPlate"],
        "anterior_hardware_removal": field_runs["AnteriorHardwareRemoval"],
    }
    return _facts_from_fields(pooled), vertebra_samples, per_run


def map_facts(probs: dict, vertebra_samples: dict) -> Facts:
    facts = Facts(**{k: {s for s, p in v.items() if p >= 0.5} for k, v in probs.items()})
    for k, samples in vertebra_samples.items():
        # majority vote per vertebra across runs
        counts = Counter(v for run in samples for v in run)
        setattr(facts, k, {v for v, c in counts.items() if c * 2 > len(samples)})
    return facts


def sample_world(joints: dict, u_fusion: float, u_decompression: float) -> Facts:
    """One plausible set of facts from one run's joint posteriors. Every fusion field shares one
    uniform draw and both decompression fields share another, so fields that list the same
    vertebrae land on the same interspaces."""
    draw = lambda name: sample_joint(joints[name], u_decompression if name in DECOMPRESSION_FIELDS else u_fusion)
    partial = draw("PartialDecompression")
    return Facts(
        posterior_interbody=set(draw("TLIF") | draw("PLIF")),
        posterolateral=set(draw("PosterolateralFusion")),
        anterior_interbody=set(draw("ALIF") | draw("XLIF")),
        acdf=set(draw("ACDF")),
        decompression_full=set(draw("AnyDecompression") - partial),
        decompression_partial=set(partial),
        interbody_device=set(draw("InterbodyDevice")),
        transpedicular_decompression=set(draw("TranspedicularDecompression")),
        reexploration_decompression=set(draw("RevisionDecompression")),
        cervical_arthroplasty=set(draw("CDA")),
    )


def code_marginals(per_run: list, vertebra_samples: dict, config: PipelineConfig, worlds_out: list = None) -> dict:
    """Sample fact worlds and tally code units. Each world first picks one extractor run
    (a bootstrap over runs, which keeps that run's facts correlated), then draws that run's
    interspaces from the Bayes-net joint (which carries the vertebra -> interspace ambiguity)."""
    rng = random.Random(config.seed)
    tallies = defaultdict(Counter)
    seen = set()
    worlds = []
    for _ in range(config.n_worlds):
        r = rng.randrange(len(per_run))
        facts = sample_world(per_run[r], rng.random(), rng.random())
        for k, samples in vertebra_samples.items():
            setattr(facts, k, set(samples[r]) if samples else set())
        codes = facts_to_codes(facts, config.coding)
        worlds.append(codes)
        if worlds_out is not None:
            worlds_out.append((facts, codes))
        seen.update(codes)
    for codes in worlds:
        for code in seen:
            tallies[code][codes.get(code, 0)] += 1
    return {c: Counter({u: n / config.n_worlds for u, n in t.items()}) for c, t in tallies.items()}


def run_note(uid: str, runs: list[dict], config: PipelineConfig = PipelineConfig(), note: str = "") -> NoteResult:
    """`note` is the note's text, used only by the material check; without it that check is skipped."""
    edits = []
    if config.use_material_check and note:
        from .materials import drop_graft_devices
        runs, material_edits = drop_graft_devices(runs, note)
        edits.extend(material_edits)
    if config.use_repair:
        repaired = []
        for i, run in enumerate(runs):
            fixed, run_edits = repair(run)
            repaired.append(fixed)
            edits.extend(f"run {i}: {e}" for e in run_edits)
        runs = repaired

    probs, vertebra_samples, per_run = fact_probabilities(runs, config)
    facts = map_facts(probs, vertebra_samples)
    worlds = []
    marginals = code_marginals(per_run, vertebra_samples, config, worlds_out=worlds)
    codes, runner_up, margin = coding_csp.decide_top2(marginals, config.rule_weight)

    # How many runs, read on their own, give the final answer? (the agreement signal for flagging)
    agree = 0
    for run in runs:
        p1, v1, _ = fact_probabilities([run], config)
        agree += facts_to_codes(map_facts(p1, v1), config.coding) == codes
    uncertain = sorted(
        (f"{name} {space} {p:.2f}" for name, ps in probs.items() for space, p in ps.items() if 0.15 < p < 0.85),
    )
    flagged = margin < config.flag_margin
    return NoteResult(
        uid=uid,
        facts=facts,
        fact_probs=probs,
        codes=codes,
        rules_codes=facts_to_codes(facts, config.coding),
        margin=margin,
        flagged=flagged,
        n_runs=len(runs),
        n_edits=len(edits),
        edits=edits,
        runner_up=runner_up,
        run_agreement=agree / len(runs) if runs else 0.0,
        uncertain=uncertain,
        worlds=worlds,
        flag_reason=explain(codes, runner_up, margin, agree, len(runs), uncertain) if flagged else "",
    )


def explain(codes: Counter, runner_up: Counter, margin: float, agree: int, n_runs: int, uncertain: list) -> str:
    """One line a coder can act on: what the system is torn between, and why."""
    from .codes import format_codes

    parts = []
    if runner_up:
        only_best = format_codes(codes - runner_up) or "nothing"
        only_runner = format_codes(runner_up - codes) or "nothing"
        parts.append(f"close call ({margin:.2f} nats): chose {only_best} over {only_runner}")
    if n_runs > 1 and agree < n_runs:
        parts.append(f"{n_runs - agree} of {n_runs} extractor runs read it differently")
    if uncertain:
        parts.append("unsure about " + ", ".join(u.rsplit(" ", 1)[0] for u in uncertain[:3]))
    return "; ".join(parts)

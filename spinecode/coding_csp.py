"""Stage 3: pick the final code set with a weighted CSP.

Inputs are the marginal distributions of each code's units over many sampled "worlds"
(each world is one plausible set of facts drawn from the Bayes net). Marginals alone can
disagree with each other (22634 likely, 22633 not), so the CSP finds the jointly best
code set that obeys the coding rules:

  variables  units[c] in {0, 1, ...}       one per code seen in any world
  unary      -log P(units[c] = u)            evidence from the sampled worlds
  rules      add-on needs a primary, single-unit codes, exclusive instrumentation groups,
             devices <= interbody interspaces
             hard (cost = inf) by default, or soft with a finite weight (ablation)

The gap between the best and second-best total cost is the margin used to flag a note
for human review: a small margin means two code sets are almost equally plausible.
"""

import math
from collections import Counter

from .codes import ADDON_PARENTS, CODE_TABLE, EXCLUSIVE_GROUPS, INTERBODY_ARTHRODESIS, SINGLE_UNIT
from .csp import WeightedCSP, solve

EPS = 1e-3


def build(marginals: dict, rule_weight: float = math.inf) -> WeightedCSP:
    """marginals: {code: Counter({units: probability})}."""
    csp = WeightedCSP()
    for code, dist in marginals.items():
        top = max(dist) if dist else 0
        domain = [0, 1] if code in SINGLE_UNIT else list(range(0, top + 2))
        csp.add_variable(code, domain)
        csp.add_factor([code], lambda u, d=dist: -math.log(d.get(u, 0.0) + EPS), name=f"evidence {code}")

    def penalty(ok: bool) -> float:
        return 0.0 if ok else rule_weight

    for addon, parents in ADDON_PARENTS.items():
        if addon not in csp.domains:
            continue
        present = [p for p in parents if p in csp.domains]
        csp.add_factor([addon] + present, lambda a, *ps: penalty(a == 0 or any(ps)), name=f"{addon} needs a primary")
    for group in EXCLUSIVE_GROUPS:
        scope = [c for c in group if c in csp.domains]
        if len(scope) > 1:
            csp.add_factor(scope, lambda *xs: penalty(sum(1 for x in xs if x) <= 1), name=f"one of {sorted(group)}")
    if "22853" in csp.domains:
        scope = [c for c in INTERBODY_ARTHRODESIS if c in csp.domains]
        csp.add_factor(["22853"] + scope, lambda dev, *ib: penalty(dev <= sum(ib)), name="devices <= interbody interspaces")
    return csp


def decide_top2(marginals: dict, rule_weight: float = math.inf) -> tuple[Counter, Counter, float]:
    """Return (best code set, second-best code set, margin between them; inf if only one is possible)."""
    if not marginals:
        return Counter(), Counter(), math.inf
    results = solve(build(marginals, rule_weight), k=2)
    if not results:
        return Counter(), Counter(), 0.0
    as_codes = lambda a: Counter({c: u for c, u in a.items() if u > 0})
    best_cost, best = results[0]
    if len(results) < 2:
        return as_codes(best), Counter(), math.inf
    return as_codes(best), as_codes(results[1][1]), results[1][0] - best_cost


def decide(marginals: dict, rule_weight: float = math.inf) -> tuple[Counter, float]:
    """Return (best code set, margin to the second-best code set; inf if only one is possible)."""
    best, _, margin = decide_top2(marginals, rule_weight)
    return best, margin


def repair_code_set(codes: Counter, confidence: float = 0.9) -> Counter:
    """Hybrid: take a code set from any source (e.g. an LLM) and return the closest set that obeys the rules.

    Each reported code is treated as evidence: the reported unit count gets probability `confidence`,
    other counts get less the further they are from it. Codes outside the supported set are dropped.
    The CSP can remove or resize codes; it cannot invent a code the source never mentioned.
    """
    marginals = {}
    for code, units in codes.items():
        if code not in CODE_TABLE or units <= 0:
            continue
        units = min(units, 1) if code in SINGLE_UNIT else units
        marginals[code] = Counter({
            u: confidence if u == units else (1 - confidence) * 0.5 ** abs(u - units)
            for u in range(0, units + 2)
        })
    return decide(marginals)[0]

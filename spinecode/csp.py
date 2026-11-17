"""A small weighted CSP solver (backtracking + branch and bound), in the style of CS221.

Each factor maps an assignment of its scope to a COST (>= 0, lower is better;
math.inf means the assignment is forbidden, i.e. a hard constraint). This is the
negative log of the usual multiplicative factor weight, so minimizing total cost
is the same as finding the maximum-weight assignment.

solve() returns the best assignments in order, which lets callers measure the
margin between the best and second-best answer (used for "flag for review").
"""

import math
from dataclasses import dataclass, field
from typing import Callable, Hashable, Sequence


@dataclass
class Factor:
    scope: tuple
    cost: Callable[..., float]  # called with the values of `scope`, in order
    name: str = ""


@dataclass
class WeightedCSP:
    domains: dict = field(default_factory=dict)  # variable -> list of values
    factors: list = field(default_factory=list)

    def add_variable(self, var: Hashable, domain: Sequence):
        self.domains[var] = list(domain)

    def add_factor(self, scope, cost, name: str = ""):
        scope = tuple(scope)
        for var in scope:
            if var not in self.domains:
                raise KeyError(f"factor {name!r} uses unknown variable {var!r}")
        self.factors.append(Factor(scope, cost, name))

    def total_cost(self, assignment: dict) -> float:
        return sum(f.cost(*(assignment[v] for v in f.scope)) for f in self.factors)

    def violated(self, assignment: dict) -> list[str]:
        """Names of hard constraints (infinite-cost factors) the assignment breaks."""
        return [f.name for f in self.factors if math.isinf(f.cost(*(assignment[v] for v in f.scope)))]


def solve(csp: WeightedCSP, k: int = 2) -> list[tuple[float, dict]]:
    """Return up to k lowest-cost complete assignments as (cost, assignment), best first.

    Variable order: most-constrained first (smallest domain, then most factors).
    A factor is scored as soon as its whole scope is assigned; a branch is cut when
    its partial cost can no longer beat the k-th best answer found so far.
    """
    variables = sorted(
        csp.domains,
        key=lambda v: (len(csp.domains[v]), -sum(v in f.scope for f in csp.factors)),
    )
    position = {v: i for i, v in enumerate(variables)}
    # Each factor is checked when its last variable (in search order) gets a value.
    ready = {v: [] for v in variables}
    for f in csp.factors:
        if f.scope:
            ready[max(f.scope, key=position.__getitem__)].append(f)
    constant = sum(f.cost() for f in csp.factors if not f.scope)

    best: list[tuple[float, dict]] = []

    def bound() -> float:
        return best[-1][0] if len(best) >= k else math.inf

    def backtrack(i: int, assignment: dict, cost: float):
        if cost >= bound() and len(best) >= k:
            return
        if i == len(variables):
            best.append((cost, dict(assignment)))
            best.sort(key=lambda item: item[0])
            del best[k:]
            return
        var = variables[i]
        for value in csp.domains[var]:
            assignment[var] = value
            added = 0.0
            for f in ready[var]:
                added += f.cost(*(assignment[v] for v in f.scope))
                if math.isinf(added):
                    break
            if not math.isinf(added):
                backtrack(i + 1, assignment, cost + added)
            del assignment[var]

    backtrack(0, {}, constant)
    return [(c, a) for c, a in best if not math.isinf(c)]

"""Ask one question instead of just flagging: value of information over the sampled worlds.

When the pipeline is torn, a coder could answer one yes/no question ("Was an interbody device
placed at C5-C6?") faster than recoding the note. We pick the question whose answer is expected to
help the decision most:

    candidates   (fact, interspace) pairs that some sampled worlds have and others do not
    value(q)     sum over answers a of P(a) * P(most likely code set | answer a)
                 minus P(most likely code set) now        (expected gain in confidence)

P(a) and the conditional code-set distribution come straight from the pipeline's sampled worlds
(each world is one plausible set of facts and its codes). After the answer we keep the worlds that
agree with it (Bayesian conditioning). If no world agrees (an answer the pipeline never considered),
we set the fact in every world and recompute its codes instead. Then the coding CSP runs on the new
marginals.
"""

from collections import Counter, defaultdict

from . import coding_csp
from .codes import facts_to_codes
from .facts import INTERSPACE_FACTS

QUESTION_TEXT = {
    "posterior_interbody": "Was a TLIF/PLIF done at {s}?",
    "posterolateral": "Was a posterolateral fusion done at {s}?",
    "anterior_interbody": "Was an ALIF/XLIF done at {s}?",
    "acdf": "Was an ACDF done at {s}?",
    "decompression_full": "Was a full laminectomy done at {s}?",
    "decompression_partial": "Was a laminotomy/partial decompression done at {s}?",
    "interbody_device": "Was an interbody device (cage/spacer) placed at {s}?",
    "transpedicular_decompression": "Was a transpedicular decompression done at {s}?",
    "reexploration_decompression": "Was the decompression at {s} a redo?",
    "cervical_arthroplasty": "Was a cervical disc replacement done at {s}?",
}


def _key(codes: Counter) -> tuple:
    return tuple(sorted((c, n) for c, n in codes.items() if n > 0))


def _confidence(worlds) -> float:
    counts = Counter(_key(codes) for _, codes in worlds)
    return counts.most_common(1)[0][1] / len(worlds) if worlds else 0.0


def candidates(worlds) -> list:
    seen = defaultdict(int)
    for facts, _ in worlds:
        for name in INTERSPACE_FACTS:
            for s in getattr(facts, name):
                seen[(name, s)] += 1
    return [q for q, n in seen.items() if 0 < n < len(worlds)]


def best_question(worlds):
    """(question, value) with the highest expected gain in confidence; (None, 0) if nothing helps."""
    now = _confidence(worlds)
    best, best_value = None, 0.0
    for name, s in candidates(worlds):
        yes = [w for w in worlds if s in getattr(w[0], name)]
        no = [w for w in worlds if s not in getattr(w[0], name)]
        value = (len(yes) * _confidence(yes) + len(no) * _confidence(no)) / len(worlds) - now
        if value > best_value + 1e-12:
            best, best_value = (name, s), value
    return best, best_value


def apply_answer(worlds, question, answer: bool, coding_config=None):
    """Condition the worlds on the answer; fall back to setting the fact if no world agrees."""
    name, s = question
    agree = [w for w in worlds if (s in getattr(w[0], name)) == answer]
    if agree:
        return agree
    out = []
    for facts, _ in worlds:
        new = type(facts)(**{k: set(v) for k, v in vars(facts).items()})
        getattr(new, name).discard(s)
        if answer:
            getattr(new, name).add(s)
        out.append((new, facts_to_codes(new, coding_config) if coding_config else facts_to_codes(new)))
    return out


def decide(worlds):
    """Coding CSP on the marginals of a set of worlds."""
    seen = set().union(*(codes for _, codes in worlds)) if worlds else set()
    tallies = defaultdict(Counter)
    for _, codes in worlds:
        for code in seen:
            tallies[code][codes.get(code, 0)] += 1
    marginals = {c: Counter({u: n / len(worlds) for u, n in t.items()}) for c, t in tallies.items()}
    return coding_csp.decide(marginals)


def question_text(question) -> str:
    name, s = question
    return QUESTION_TEXT.get(name, "Was {name} done at {s}?").format(s=s, name=name)

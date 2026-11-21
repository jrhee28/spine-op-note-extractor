"""A learned review flag: predict which notes the pipeline got wrong, from signals it already has.

The first flag used one signal (the coding CSP's margin). On the 44 test notes it barely separated
right answers from wrong ones. This module combines several signals in a logistic regression:

    margin            gap between the best and second-best code set (small = torn)
    disagreement      share of extractor runs whose own reading gives a different code set
    edits_per_run     how much the repair CSP had to fix (a messy extraction)
    n_uncertain       facts the Bayes net puts between 0.15 and 0.85
    out_of_set_terms  the note names a procedure our code set cannot express (corpectomy, osteotomy,
                      kyphoplasty, exploration of a fusion, dural repair, ...)
    n_codes           bigger cases have more ways to go wrong
    multi_region      cervical and lumbar work in one note

Trained to predict "the code set is wrong". Two ways to train it without testing on training data:
leave-one-note-out on one labeled set, or train on the synthetic stress test (more notes, more
errors) and test on the real notes, which is the cleaner split once the stress test has LLM runs. A rule trigger can force a flag: a note
that names an out-of-set procedure is always flagged, whatever the model says.
"""

import math
import re

# Procedures the code set cannot express. Kept narrow on purpose: broad terms ("hematoma", "iliac
# crest", "thoracic") also appear in notes that are coded correctly ("no hematoma", "local graft
# instead of iliac crest"), and a first version that used them flagged mostly correct notes.
OUT_OF_SET = re.compile(
    r"corpectom|osteotom|kyphoplast|vertebroplast|exploration of (?:the )?(?:prior |previous )?fusion|"
    r"removal of (?:the )?(?:posterior |pedicle )?(?:screws|rods)|reinsertion of|scoliosis|atlantoaxial|sacroiliac (?:joint )?fusion",
    re.I,
)
FEATURES = ["neg_margin", "disagreement", "edits_per_run", "n_uncertain", "out_of_set_terms", "n_codes", "multi_region"]


def note_features(row: dict, note_text: str = "") -> dict:
    margin = row.get("margin", "inf")
    margin = 10.0 if str(margin) in ("inf", "") else min(float(margin), 10.0)
    n_runs = max(int(float(row.get("n_runs", 1) or 1)), 1)
    codes = str(row.get("codes", "") or "")
    text = str(note_text)
    return {
        "neg_margin": -margin,
        "disagreement": 1 - float(row.get("run_agreement", 1.0) or 0.0),
        "edits_per_run": float(row.get("n_edits", 0) or 0) / n_runs,
        "n_uncertain": float(row.get("n_uncertain", 0) or 0),
        "out_of_set_terms": float(len(set(m.lower() for m in OUT_OF_SET.findall(text)))),
        "n_codes": float(len([c for c in codes.split(";") if c.strip()])),
        "multi_region": float(bool(re.search(r"\bC[2-7]\b", text)) and bool(re.search(r"\bL[1-5]\b", text))),
    }


class LogisticFlagger:
    """Plain logistic regression with standardized features and L2, fit by batch gradient descent."""

    def __init__(self, l2: float = 1.0, steps: int = 2000, lr: float = 0.1):
        self.l2, self.steps, self.lr = l2, steps, lr

    def fit(self, X: list, y: list):
        n, d = len(X), len(FEATURES)
        self.mu = [sum(x[j] for x in X) / n for j in range(d)]
        self.sd = [max(1e-6, math.sqrt(sum((x[j] - self.mu[j]) ** 2 for x in X) / n)) for j in range(d)]
        Z = [[(x[j] - self.mu[j]) / self.sd[j] for j in range(d)] for x in X]
        self.w, self.b = [0.0] * d, 0.0
        for _ in range(self.steps):
            gw, gb = [self.l2 * w / n for w in self.w], 0.0
            for z, t in zip(Z, y):
                p = _sigmoid(self.b + sum(w * v for w, v in zip(self.w, z)))
                for j in range(d):
                    gw[j] += (p - t) * z[j] / n
                gb += (p - t) / n
            self.w = [w - self.lr * g for w, g in zip(self.w, gw)]
            self.b -= self.lr * gb
        return self

    def risk(self, x: list) -> float:
        z = [(v - m) / s for v, m, s in zip(x, self.mu, self.sd)]
        return _sigmoid(self.b + sum(w * v for w, v in zip(self.w, z)))

    def weights(self) -> dict:
        return dict(zip(FEATURES, (round(w, 3) for w in self.w)))


def _sigmoid(t: float) -> float:
    return 1 / (1 + math.exp(-max(-30, min(30, t))))


def leave_one_out(X: list, y: list, **kw) -> list:
    """Risk score for each note from a model trained on all the other notes."""
    out = []
    for i in range(len(X)):
        model = LogisticFlagger(**kw).fit(X[:i] + X[i + 1:], y[:i] + y[i + 1:])
        out.append(model.risk(X[i]))
    return out


def coverage_curve(risk: list, correct: list) -> list:
    """(coverage, accuracy on the notes kept) as the riskiest notes are sent to review one by one."""
    order = sorted(range(len(risk)), key=lambda i: risk[i])
    n, points = len(order), []
    for keep in range(n, 0, -1):
        kept = order[:keep]
        points.append((keep / n, sum(correct[i] for i in kept) / keep))
    return points


def area_under_curve(points: list) -> float:
    """Average accuracy over all coverage levels (higher = the ranking puts errors last)."""
    return sum(acc for _, acc in points) / len(points)


def auroc(risk: list, wrong: list) -> float:
    """P(a random wrong note gets a higher risk than a random right one); 0.5 = useless."""
    pos = [r for r, w in zip(risk, wrong) if w]
    neg = [r for r, w in zip(risk, wrong) if not w]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))

"""A small, local, trained extractor: logistic regression over the sentences that mention levels.

Why: hospitals often cannot send notes to a cloud LLM. This model runs on a laptop in seconds,
needs no API, and is trained only on synthetic notes (spinecode/synthetic.py), so no patient data
is involved in training either.

How (CS221 learning, written from scratch):
  1. Split the note into segments (lines, then sentences) and keep the ones that name a level.
  2. Featurize each segment: word unigrams and bigrams (level tokens removed), the note section it
     sits in (procedure list, narrative, diagnosis, history), and section x word conjunctions.
  3. One binary logistic regression per fact column ("does this segment describe a TLIF?",
     "... an anterior plate?"), trained jointly with SGD on the logistic loss plus L2.
  4. A note's prediction for a fact = the levels of every segment the model scores above 0.5.

The output is an extraction sheet in the same format as extract_spine_levels.py (vertebra lists per
field, one row per note), so the whole reasoning pipeline (repair CSP, Bayes net, coding CSP) runs
on it unchanged. Lone vertebrae ("L4 laminectomy") stay vertebrae: the Bayes net decides the
interspace, exactly as it does for the LLM.
"""

import json
import math
import random
import re
from collections import defaultdict

from .facts import FACT_COLUMNS
from .levels import ORDER, RANK, format_levels

HEADER = re.compile(r"^\s*([A-Z][A-Z /()&,'-]{2,})\s*[:,]")
SENTENCE = re.compile(r"(?<=[a-z0-9)%][.;])\s+(?=[A-Z])")
LEVEL = r"(?:[CTL]\d{1,2}|S1)"
PAIR = re.compile(rf"\b({LEVEL})\s*(?:-|/|to|through|thru)\s*({LEVEL}|\d{{1,2}})\b", re.I)
SINGLE = re.compile(rf"\b({LEVEL})\b", re.I)
WORD = re.compile(r"[a-z]{3,}")

# fact column -> extractor fields that report it (decompression subtypes also count as AnyDecompression)
FACT_TO_FIELDS = {
    "posterior_interbody": ["TLIF"],
    "posterolateral": ["PosterolateralFusion"],
    "anterior_interbody": ["ALIF"],
    "acdf": ["ACDF"],
    "decompression_full": ["AnyDecompression"],
    "decompression_partial": ["PartialDecompression", "AnyDecompression"],
    "interbody_device": ["InterbodyDevice"],
    "transpedicular_decompression": ["TranspedicularDecompression", "AnyDecompression"],
    "reexploration_decompression": ["RevisionDecompression", "AnyDecompression"],
    "cervical_arthroplasty": ["CDA"],
    "posterior_instrumented": ["InstrumentedFusion"],
    "anterior_plate": ["AnteriorPlate"],
    "anterior_hardware_removal": ["AnteriorHardwareRemoval"],
}
POSTERIOR_FIELDS = ["TLIF", "PosterolateralFusion", "InstrumentedFusion", "AnyDecompression", "PartialDecompression",
                    "TranspedicularDecompression", "RevisionDecompression"]
ANTERIOR_FIELDS = ["ALIF", "ACDF", "CDA", "AnteriorPlate", "AnteriorHardwareRemoval"]
FUSION_FIELDS = ["TLIF", "PosterolateralFusion", "ALIF", "ACDF"]


def section_of(header: str) -> str:
    h = header.upper()
    if "DIAGNOS" in h:
        return "diagnosis"
    if any(k in h for k in ("DESCRIPTION", "DETAIL", "TECHNIQUE", "FINDINGS", "OPERATIVE NOTE", "SUMMARY OF")):
        return "narrative"
    if any(k in h for k in ("PROCEDURE", "OPERATION", "TITLE")):
        return "procedure"
    if any(k in h for k in ("INDICATION", "HISTORY", "REASON")):
        return "history"
    return "other"


def vertebrae_in(text: str) -> set:
    """Vertebrae named in a segment; pairs and ranges are expanded ('L4-5' -> L4, L5; 'L4 to S1' -> L4, L5, S1)."""
    found = set()
    for a, b in PAIR.findall(text):
        a = a.upper()
        b = b.upper() if not b.isdigit() else f"{a[0]}{b}"
        if a in RANK and b in RANK and RANK[a] <= RANK[b]:
            found.update(v for v in ORDER[RANK[a]: RANK[b] + 1] if v != "L6")
    for v in SINGLE.findall(text):
        if v.upper() in RANK:
            found.add(v.upper())
    return found


def segments(note: str) -> list[tuple[str, str]]:
    """(section, segment text) for every segment of the note."""
    out, section = [], "other"
    for line in str(note).split("\n"):
        m = HEADER.match(line)
        if m:
            section = section_of(m.group(1))
            line = line[m.end():]
        for seg in SENTENCE.split(line):
            if seg.strip():
                out.append((section, seg.strip()))
    return out


def _stem(word: str) -> str:
    """Crude stem: the first 5 letters, with disk/disc spellings merged ('diskectomy' ~ 'discectomy')."""
    return word.replace("disk", "disc")[:5]


def features(section: str, text: str, vertebrae: set = frozenset()) -> dict:
    """Sparse binary features. Words, stems (so unseen spellings and inflections still match), bigrams,
    the section, the spine region of the levels (an ACDF is never lumbar), and region x stem."""
    cleaned = re.sub(rf"{LEVEL}", " ", text, flags=re.I).lower()
    words = WORD.findall(cleaned)
    regions = sorted({v[0] for v in vertebrae if v[0] in "CTLS"}) or ["none"]
    feats = {"bias": 1.0, f"sec={section}": 1.0}
    for r in regions:
        feats[f"reg={r}"] = 1.0
    for w in words:
        st = _stem(w)
        feats[f"w={w}"] = 1.0
        feats[f"s={st}"] = 1.0
        feats[f"{section}&s={st}"] = 1.0
        for r in regions:
            feats[f"{r}&s={st}"] = 1.0
    for a, b in zip(words, words[1:]):
        feats[f"b={_stem(a)}_{_stem(b)}"] = 1.0
    return feats


class SmallExtractor:
    def __init__(self, facts=FACT_COLUMNS):
        self.facts = list(facts)
        self.w = {f: defaultdict(float) for f in self.facts}

    # ------------------------------------------------------------ learning ----
    def fit(self, examples: list, epochs: int = 8, lr: float = 0.2, l2: float = 1e-4, seed: int = 221):
        """examples: (features dict, set of fact names). SGD on the summed logistic loss, decaying step size."""
        rng = random.Random(seed)
        examples = list(examples)
        for epoch in range(epochs):
            rng.shuffle(examples)
            eta = lr / (1 + epoch)
            for x, tags in examples:
                for f in self.facts:
                    w = self.w[f]
                    margin = sum(w[k] * v for k, v in x.items())
                    p = 1 / (1 + math.exp(-max(-30, min(30, margin))))
                    g = p - (1.0 if f in tags else 0.0)
                    for k, v in x.items():
                        w[k] -= eta * (g * v + l2 * w[k])
        return self

    def prob(self, x: dict, fact: str) -> float:
        w = self.w[fact]
        margin = sum(w.get(k, 0.0) * v for k, v in x.items())
        return 1 / (1 + math.exp(-max(-30, min(30, margin))))

    # ----------------------------------------------------------- inference ----
    def extract(self, note: str, threshold: float = 0.5) -> dict:
        """One extractor-format row (field -> 'L4 | L5') for a note."""
        fields = defaultdict(set)
        for section, text in segments(note):
            vs = vertebrae_in(text)
            if not vs:
                continue
            x = features(section, text, vs)
            for fact in self.facts:
                if self.prob(x, fact) >= threshold:
                    for name in FACT_TO_FIELDS[fact]:
                        fields[name] |= vs
        fields["AnyFusion"] = set().union(*(fields[f] for f in FUSION_FIELDS))
        fields["SurgicalApproachPosterior"] = set().union(*(fields[f] for f in POSTERIOR_FIELDS))
        fields["SurgicalApproachAnterior"] = set().union(*(fields[f] for f in ANTERIOR_FIELDS))
        fields["SpineLevels"] = set().union(*fields.values())
        row = {name: format_levels(levels) for name, levels in fields.items()}
        row["PatientPositionProne"] = "YES" if fields["SurgicalApproachPosterior"] else "NO"
        row["PatientPositionSupine"] = "YES" if fields["SurgicalApproachAnterior"] else "NO"
        row["PatientPositionLateral"] = "NO"
        return row

    # ---------------------------------------------------------- save / load ----
    def save(self, path):
        with open(path, "w") as fh:
            json.dump({f: {k: round(v, 5) for k, v in w.items() if abs(v) > 1e-4} for f, w in self.w.items()}, fh)

    @classmethod
    def load(cls, path):
        with open(path) as fh:
            data = json.load(fh)
        model = cls(list(data))
        for f, w in data.items():
            model.w[f].update(w)
        return model


def training_examples(synthetic_notes) -> list:
    """Segments with levels from synthetic notes, labeled with the facts the generator says they describe."""
    examples = []
    for note in synthetic_notes:
        section = "other"
        for text, tags in note.lines:
            m = HEADER.match(text)
            if m and not text[m.end():].strip():
                section = section_of(m.group(1))
                continue
            vs = vertebrae_in(text)
            if vs:
                examples.append((features(section, text, vs), set(tags)))
    return examples

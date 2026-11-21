"""CPT code table, facts -> codes mapping, and the coding rules.

SCOPE: lumbar and cervical arthrodesis, interbody devices, posterior/anterior instrumentation,
posterior decompressions (including transpedicular and re-exploration), cervical disc
arthroplasty, and removal of anterior instrumentation. Bone graft codes (20930-20939) and modifiers are out of scope
(they are mostly bundled or payer-specific).

VERIFY: descriptors below are short paraphrases for readability, not official CPT text
(CPT is AMA copyright). Check every code and add-on relationship against a current CPT
reference before trusting results. Choices that sources disagree on are flags in CodingConfig.
"""

from collections import Counter
from dataclasses import dataclass

from .facts import Facts, vertebra_count
from .levels import interspace_region

CODE_TABLE = {
    # Posterior / posterolateral arthrodesis (first level by region, then add-on per extra interspace)
    "22600": "posterior arthrodesis, cervical, first interspace",
    "22612": "posterior/posterolateral arthrodesis, lumbar, first interspace",
    "22614": "posterior arthrodesis, each additional interspace (add-on)",
    # Posterior interbody arthrodesis (PLIF/TLIF)
    "22630": "posterior interbody arthrodesis, lumbar, first interspace (includes interspace prep)",
    "22632": "posterior interbody arthrodesis, each additional interspace (add-on to 22630)",
    # Combined posterolateral + posterior interbody at the same interspace
    "22633": "combined posterolateral + posterior interbody arthrodesis, lumbar, first interspace",
    "22634": "combined technique, each additional interspace (add-on to 22633)",
    # Anterior / lateral lumbar interbody (ALIF, XLIF/LLIF)
    "22558": "anterior arthrodesis, lumbar, first interspace",
    "22585": "anterior arthrodesis, each additional interspace (add-on to 22558)",
    # ACDF
    "22551": "anterior cervical discectomy + arthrodesis, first interspace",
    "22552": "anterior cervical discectomy + arthrodesis, each additional interspace (add-on to 22551)",
    # Devices and instrumentation (add-ons to an arthrodesis code)
    "22853": "interbody biomechanical device (synthetic cage/mesh; a structural allograft is 20931, out of scope), per interspace",
    "22840": "posterior non-segmental instrumentation (e.g. pedicle fixation across one interspace)",
    "22842": "posterior segmental instrumentation, 3 to 6 vertebral segments",
    "22843": "posterior segmental instrumentation, 7 to 12 vertebral segments",
    "22844": "posterior segmental instrumentation, 13 or more vertebral segments",
    "22845": "anterior instrumentation, 2 to 3 vertebral segments",
    "22846": "anterior instrumentation, 4 to 7 vertebral segments",
    "22847": "anterior instrumentation, 8 or more vertebral segments",
    # Posterior decompressions
    "63020": "laminotomy / partial decompression, cervical, one interspace",
    "63030": "laminotomy / partial decompression (incl. discectomy), lumbar, one interspace",
    "63035": "laminotomy, each additional interspace (add-on to 63020/63030)",
    "63045": "laminectomy with facetectomy/foraminotomy, cervical, single segment",
    "63047": "laminectomy with facetectomy/foraminotomy, lumbar, single segment",
    "63048": "laminectomy, each additional segment (add-on to 63045/63047)",
    # Added after the first full run: the four test notes the first code set could not express
    "63056": "transpedicular / far-lateral decompression, lumbar, single segment",
    "63057": "transpedicular decompression, each additional segment (add-on to 63056)",
    "63040": "laminotomy re-exploration (redo decompression), cervical, single interspace",
    "63043": "re-exploration, each additional cervical interspace (add-on to 63040)",
    "63042": "laminotomy re-exploration (redo decompression), lumbar, single interspace",
    "63044": "re-exploration, each additional lumbar interspace (add-on to 63042)",
    "22856": "cervical total disc arthroplasty, anterior approach, single interspace",
    "22858": "cervical disc arthroplasty, second level (add-on to 22856)",
    "22855": "removal of anterior instrumentation",
}

ARTHRODESIS_PRIMARY = {"22600", "22612", "22630", "22633", "22558", "22551"}
# add-on code -> the primary codes it may be reported with
ADDON_PARENTS = {
    "22614": {"22600", "22612", "22630", "22633"},
    "22632": {"22630"},
    "22634": {"22633"},
    "22585": {"22558"},
    "22552": {"22551"},
    "22853": ARTHRODESIS_PRIMARY,
    "22840": ARTHRODESIS_PRIMARY,
    "22842": ARTHRODESIS_PRIMARY,
    "22843": ARTHRODESIS_PRIMARY,
    "22844": ARTHRODESIS_PRIMARY,
    "22845": ARTHRODESIS_PRIMARY,
    "22846": ARTHRODESIS_PRIMARY,
    "22847": ARTHRODESIS_PRIMARY,
    "63035": {"63020", "63030"},
    "63048": {"63045", "63047"},
    "63057": {"63056"},
    "63043": {"63040"},
    "63044": {"63042"},
    "22858": {"22856"},
}
# Codes reported at most once per note (first-level primaries and span-based instrumentation)
SINGLE_UNIT = {
    "22600", "22612", "22630", "22633", "22558", "22551",
    "63020", "63030", "63045", "63047",
    "63056", "63040", "63042", "22856", "22858", "22855",
    "22840", "22842", "22843", "22844", "22845", "22846", "22847",
}
# At most one code from each group
EXCLUSIVE_GROUPS = [
    {"22840", "22842", "22843", "22844"},
    {"22845", "22846", "22847"},
]
INTERBODY_ARTHRODESIS = ["22630", "22632", "22633", "22634", "22558", "22585", "22551", "22552"]


@dataclass
class CodingConfig:
    # Sources disagree on whether a decompression at a posterolateral-only fusion level is billed
    # (Healio 2016 says yes; the CTHIMA 2018 deck says no). Interbody codes always include it.
    bill_decompression_at_posterolateral_levels: bool = True


def facts_to_codes(facts: Facts, config: CodingConfig = CodingConfig()) -> Counter:
    """Deterministic mapping from facts to code units. This is the 'rules' coder and the oracle's coder."""
    codes = Counter()
    lumbar = lambda spaces: {s for s in spaces if interspace_region(s) == "lumbar"}
    cervical = lambda spaces: {s for s in spaces if interspace_region(s) == "cervical"}

    # --- lumbar posterior arthrodesis ---
    interbody_post = lumbar(facts.posterior_interbody)
    plf_lumbar = lumbar(facts.posterolateral)
    combined = interbody_post & plf_lumbar
    interbody_only = interbody_post - plf_lumbar
    plf_only = plf_lumbar - interbody_post
    if combined:
        codes["22633"] += 1
        codes["22634"] += len(combined) - 1
    if interbody_only:
        codes["22630"] += 1
        codes["22632"] += len(interbody_only) - 1
    if plf_only:
        if combined or interbody_only:
            codes["22614"] += len(plf_only)
        else:
            codes["22612"] += 1
            codes["22614"] += len(plf_only) - 1

    # --- cervical posterior arthrodesis ---
    plf_cervical = cervical(facts.posterolateral)
    if plf_cervical:
        codes["22600"] += 1
        codes["22614"] += len(plf_cervical) - 1

    # --- anterior / lateral lumbar interbody ---
    anterior = lumbar(facts.anterior_interbody)
    if anterior:
        codes["22558"] += 1
        codes["22585"] += len(anterior) - 1

    # --- ACDF ---
    acdf = cervical(facts.acdf)
    if acdf:
        codes["22551"] += 1
        codes["22552"] += len(acdf) - 1

    # --- devices ---
    devices = facts.interbody_device & facts.interbody()
    if devices:
        codes["22853"] += len(devices)

    # --- instrumentation ---
    if facts.fused():
        n = vertebra_count(facts.posterior_instrumented)
        if n == 2:
            codes["22840"] += 1
        elif 3 <= n <= 6:
            codes["22842"] += 1
        elif 7 <= n <= 12:
            codes["22843"] += 1
        elif n >= 13:
            codes["22844"] += 1
        m = vertebra_count(facts.anterior_plate)
        if 2 <= m <= 3:
            codes["22845"] += 1
        elif 4 <= m <= 7:
            codes["22846"] += 1
        elif m >= 8:
            codes["22847"] += 1

    # --- cervical disc arthroplasty (22858 is only for a second level) ---
    arthroplasty = cervical(facts.cervical_arthroplasty) - facts.acdf
    if arthroplasty:
        codes["22856"] += 1
        if len(arthroplasty) >= 2:
            codes["22858"] += 1

    # --- removal of old anterior instrumentation ---
    if facts.anterior_hardware_removal:
        codes["22855"] += 1

    # --- decompressions (bundled at interbody levels; optionally at posterolateral levels) ---
    bundled = facts.interbody() | facts.cervical_arthroplasty
    if not config.bill_decompression_at_posterolateral_levels:
        bundled = bundled | facts.posterolateral
    # A transpedicular or re-exploration decompression replaces the ordinary code at its interspace
    special = facts.transpedicular_decompression | facts.reexploration_decompression
    transpedicular = lumbar(facts.transpedicular_decompression - bundled)
    if transpedicular:
        codes["63056"] += 1
        codes["63057"] += len(transpedicular) - 1
    redo = facts.reexploration_decompression - bundled - facts.transpedicular_decompression
    for region, first, addon in (("lumbar", "63042", "63044"), ("cervical", "63040", "63043")):
        r = {s for s in redo if interspace_region(s) == region}
        if r:
            codes[first] += 1
            codes[addon] += len(r) - 1
    full = facts.decompression_full - bundled - special
    partial = (facts.decompression_partial - bundled - special) - full
    for region, first_full, first_partial in (("lumbar", "63047", "63030"), ("cervical", "63045", "63020")):
        f = {s for s in full if interspace_region(s) == region}
        p = {s for s in partial if interspace_region(s) == region}
        if f:
            codes[first_full] += 1
            codes["63048"] += len(f) - 1
        if p:
            codes[first_partial] += 1
            codes["63035"] += len(p) - 1

    return Counter({c: n for c, n in codes.items() if n > 0})


# ------------------------------------------------------------------ rules ----
def rule_violations(codes: Counter) -> list[str]:
    """Human-readable list of coding rules a code set breaks (empty = clean)."""
    problems = []
    present = {c for c, n in codes.items() if n > 0}
    for addon, parents in ADDON_PARENTS.items():
        if codes.get(addon, 0) > 0 and not (present & parents):
            problems.append(f"{addon} reported without a required primary code")
    for code in SINGLE_UNIT:
        if codes.get(code, 0) > 1:
            problems.append(f"{code} reported more than once")
    for group in EXCLUSIVE_GROUPS:
        if len(present & group) > 1:
            problems.append(f"more than one of {sorted(group)}")
    interbody_spaces = sum(codes.get(c, 0) for c in INTERBODY_ARTHRODESIS)
    if codes.get("22853", 0) > interbody_spaces:
        problems.append("more interbody devices (22853) than interbody arthrodesis interspaces")
    unknown = present - set(CODE_TABLE)
    if unknown:
        problems.append(f"codes outside the supported set: {sorted(unknown)}")
    return problems


# ---------------------------------------------------------------- format ----
def format_codes(codes: Counter) -> str:
    """Counter({'22633':1,'22853':2}) -> '22633; 22853 x2' (sorted by code)."""
    parts = []
    for code in sorted(codes):
        n = codes[code]
        if n > 0:
            parts.append(code if n == 1 else f"{code} x{n}")
    return "; ".join(parts)


def parse_codes(text) -> Counter:
    """'22633; 22634; 22853 x2' (also '22853x2', '22853 X 2', commas) -> Counter. Modifiers ('-59') are dropped."""
    import re

    codes = Counter()
    if text is None or str(text).strip().lower() in ("", "nan"):
        return codes
    for item in re.split(r"[;,]", str(text)):
        item = item.strip()
        m = re.match(r"^\+?(\d{5})(?:-\w+)?\s*(?:[xX]\s*(\d+))?$", item)
        if m:
            codes[m.group(1)] += int(m.group(2) or 1)
    return codes


def describe(codes: Counter) -> list[str]:
    return [f"{c} x{n}: {CODE_TABLE.get(c, '?')}" for c, n in sorted(codes.items())]

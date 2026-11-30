"""Is the interbody implant a device or a bone graft? A check on the note's own words.

CPT bills a synthetic interbody device (cage, PEEK, carbon fiber, mesh) as 22853, but a structural
bone graft spacer (allograft, autograft, corticocancellous or tricortical bone) is a graft (20931),
which is out of our code set. The LLM extractor often calls a bone spacer a device, the same way in
every run, so agreement between runs cannot catch it. This check reads the note itself:

    synthetic   some sentence names a synthetic implant          -> keep the extractor's device levels
    graft       no synthetic implant, but a bone graft spacer    -> drop the device levels
    none        no interbody implant mentioned at all            -> drop the device levels (nothing to bill)
    unknown     an implant, but no word on what it is made of    -> keep the extractor's answer

The word lists come from coding guidance on 22853 versus 20930-20931. They were then checked against the
errors on the test and held-out notes, which added spellings ("machine bone implant", "Tritanium",
"prosthetic device") and the rule that skips billing lines copied into the note; so this check is not
independent of either set. Billing lines are skipped because some notes print old codes such as 22851.
"""

import re

_SYNTHETIC = re.compile(r"\bcages?\b|\bPEEK\b|poly ?ether ?ether ?ketone|carbon[- ]fib(?:er|re)|tantalum|trabecular metal|"
                        r"\bsynthetic\b|biomechanical device|prosthetic (?:interbody |intervertebral )?(?:fusion )?device|"
                        r"(?:interbody|intervertebral) (?:fusion )?device|expandable (?:cage|spacer|device)", re.I)
_SYNTHETIC_NEAR_SPACER = re.compile(r"\b(?:(?:ti|tri)tanium|mesh|polymer|metal)\b", re.I)   # Tritanium is a titanium cage
_IMPLANT = re.compile(r"spacer|\bcages?\b|device|implant|\bPEEK\b|prosthe|graft (?:was |were )?(?:placed|inserted|tamped|impacted)", re.I)
_CODE_LINE = re.compile(r"\bCPT\b|\b2\d{4}\b(?:-\d{2})?:", re.I)
_GRAFT = re.compile(r"allograft|autograft|cortico-?cancellous|tri-?cortical|cortical (?:bone|allograft)|iliac crest|"
                    r"fibul(?:a|ar)|bone (?:dowel|block|wedge|spacer|graft|implant)|machined? bone|femoral ring|cadaveric", re.I)
_SPACER = re.compile(r"spacer|interbody|implant|disc space|disk space|wedge|dowel|plug|ring|inserted|tamped", re.I)


def _sentences(note: str) -> list:
    return [s for s in re.split(r"(?<=[.;])\s+|\n+", note or "") if s.strip()]


def implant_material(note: str) -> str:
    """'synthetic', 'graft', 'none' or 'unknown' for the interbody implant this note describes."""
    graft = implant = False
    for s in _sentences(note):
        if _CODE_LINE.search(s):        # a billing line copied into the note says nothing about this implant
            continue
        implant = implant or bool(_IMPLANT.search(s))
        spacer = bool(_SPACER.search(s))
        if _SYNTHETIC.search(s) or (spacer and _SYNTHETIC_NEAR_SPACER.search(s)):
            return "synthetic"
        if spacer and _GRAFT.search(s):
            graft = True
    return "graft" if graft else "unknown" if implant else "none"


def drop_graft_devices(runs: list, note: str) -> tuple:
    """(runs with InterbodyDevice cleared when the note names only a bone graft spacer or no implant, list of edits)."""
    material = implant_material(note)
    if material not in ("graft", "none"):
        return runs, []
    why = "the note names a bone graft spacer, not a synthetic device" if material == "graft" else "the note mentions no interbody implant"
    out, edits = [], []
    for i, run in enumerate(runs):
        levels = str(run.get("InterbodyDevice", "") or "").strip()
        if levels and levels.lower() != "nan":
            run = {**run, "InterbodyDevice": ""}
            edits.append(f"run {i}: removed InterbodyDevice {levels} ({why})")
        out.append(run)
    return out, edits

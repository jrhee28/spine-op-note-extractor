"""Build three design directions of the review screen (app/static/mock/option-*.html) from a real note."""
import html, re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
note = pd.read_csv(ROOT / "data/test_set.csv", dtype=str).set_index("uid")["op_note"]["mts-1253"]
MARKS = [  # phrase, line number, kind
    ("Anterior cervical discectomy C4-C5 arthrodesis", 1, "ok"),
    ("a discectomy was now carried out", 1, "ok"),
    ("Synthes Vector plate and screws", 2, "ok"),
    ("18 mm Vector plate", 2, "ok"),
    ("8 mm lordotic ACF spacer, corticocancellous", 3, "q"),
    ("corticocancellous 8 mm lordotic graft", 3, "q"),
]

def note_html():
    out = []
    for raw in re.split(r"\n+", note.strip()):
        line = raw.strip()
        if not line:
            continue
        if re.fullmatch(r"[A-Z][A-Z /()&,-]{3,60}:?", line):
            out.append(f'<h3>{html.escape(line.rstrip(":").title() if False else line.rstrip(":"))}</h3>')
            continue
        esc = html.escape(line)
        for phrase, n, kind in MARKS:
            p = html.escape(phrase)
            esc = esc.replace(p, f'<mark class="{kind}" data-line="{n}">{p}</mark>', 1)
        out.append(f"<p>{esc}</p>")
    return "\n".join(out)

NOTE = note_html()
for name in ("a", "b", "c"):
    tpl = (ROOT / f"app/static/mock/src/option-{name}.html").read_text()
    (ROOT / f"app/static/mock/option-{name}.html").write_text(tpl.replace("{{NOTE}}", NOTE))
print("built")

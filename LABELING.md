# Labeling guide (data/labels.csv)

One row per note in `data/test_set.csv` (44 MTSamples notes). Read the whole note, then fill in the
facts first and the codes second. Facts are scored separately from codes, so fill both.

## Fact columns

Interspaces are written `L4-L5 | L5-S1` (use `L5-S1`, `C5-C6`). Vertebrae are written `L4 | L5 | S1`.
Leave a cell blank if it does not apply.

| Column | What goes in it | Example |
|---|---|---|
| `posterior_interbody` | Interspaces with a TLIF or PLIF | `L4-L5 \| L5-S1` |
| `posterolateral` | Interspaces with a posterior/posterolateral (gutter, intertransverse) fusion | `L4-L5` |
| `anterior_interbody` | Lumbar interspaces with an ALIF, XLIF or LLIF | `L5-S1` |
| `acdf` | Cervical interspaces with an anterior discectomy AND fusion | `C5-C6 \| C6-C7` |
| `decompression_full` | Interspaces with a laminectomy-type decompression | `L3-L4` |
| `decompression_partial` | Interspaces with only a laminotomy, hemilaminotomy, foraminotomy or microdiscectomy | `L5-S1` |
| `interbody_device` | Interspaces where a synthetic cage or spacer (PEEK, titanium, carbon fiber, mesh) was placed. Not bone: a structural or machined allograft spacer is a graft (20931, out of scope), not a device (22853) | `L4-L5` |
| `transpedicular_decompression` | Interspaces decompressed through a transpedicular, transfacet or far-lateral (extraforaminal) approach | `L3-L4` |
| `reexploration_decompression` | Interspaces where a decompression or discectomy was redone through scar (recurrent herniation) | `L4-L5` |
| `cervical_arthroplasty` | Cervical interspaces with a total disc replacement (no fusion) | `C5-C6` |
| `posterior_instrumented` | Vertebrae with posterior screws, hooks or rods | `L4 \| L5 \| S1` |
| `anterior_plate` | Vertebrae spanned by an anterior plate | `C5 \| C6 \| C7` |
| `anterior_hardware_removal` | Vertebrae spanned by OLD anterior instrumentation removed in this operation | `C4 \| C5` |

Rules of thumb:
- Record a decompression even at a fused level. The coder decides whether it is billable.
- A laminectomy written as one bone ("L4 laminectomy"): put the interspace the note points to; if the
  note gives no hint, use the interspace below it and say so in `notes`.
- Only label what the note says was done, not what was planned.

## Code column

`gold_codes`: CPT codes separated by `;`, units as `x2`, no modifiers, no bone graft codes.
Example: `22633; 22634; 22842; 22853 x2`. Use `spinecode/codes.py` (CODE_TABLE) as the code list and
check each code against a current CPT reference.

Notes that need a code outside that list (for example an anterior cervical discectomy WITHOUT fusion,
63075): write the code anyway and put `outside code set` in `notes`. We report those separately.

## Other columns

- `labeler`: your initials. Double-label 5 notes (both of us, separately) to measure agreement.
- `confidence`: `high` / `medium` / `low`.
- `notes`: anything ambiguous.

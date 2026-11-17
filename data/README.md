# Data

## MTSamples

[MTSamples](https://www.mtsamples.com/) is a public collection of sample medical transcription reports
(dictated-style notes, not real patient records). The Kaggle release
[tboyle10/medicaltranscriptions](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions) is CC0
(public domain). The copy here was downloaded from the Hugging Face mirror
[harishnair04/mtsamples](https://huggingface.co/datasets/harishnair04/mtsamples) and matches the Kaggle file
(4,999 rows; Surgery 1,103, Orthopedic 355).

| File | Contents |
|---|---|
| `mtsamples.csv` | The full corpus, unchanged: `description`, `medical_specialty`, `sample_name`, `transcription`, `keywords` |
| `mtsamples_spine.csv` | 54 spine operative reports in the extractor's input format: `uid`, `op_note`, plus `sample_name`, `description`, `medical_specialty` for reference |

### How `mtsamples_spine.csv` is built

`python scripts/build_mtsamples_spine.py` (regenerates it from `mtsamples.csv`, downloading that first if missing):

1. Specialty is Surgery, Orthopedic, or Neurosurgery.
2. The report's name/description names a spine operation (laminectomy, discectomy, foraminotomy, fusion,
   ACDF, TLIF, kyphoplasty, vertebroplasty, ...). Matching the title instead of the full text skips notes
   that only mention a past spine surgery in the history.
3. Consults and discharge summaries are dropped.
4. The text has an operative-report header (`PROCEDURE:`, `PROCEDURE IN DETAIL:`, `OPERATIVE TECHNIQUE:`,
   `ESTIMATED BLOOD LOSS`, ...) and names at least one vertebral level (`L4-L5`, `C5-6`, `S1`, ...).
5. Duplicates are removed (MTSamples lists many reports under several specialties).
6. The scrape's comma-for-newline artifacts are undone (`DIAGNOSIS:,  ...` → line break).

`uid` is `mts-` plus the report's row number in `mtsamples.csv`.

### Caveats

- These are sample transcriptions: cleaner and more textbook-like than real dictations.
- There are no answer labels. To measure accuracy, hand-label the levels for a subset.

### Run the extractor on it

```bash
python extract_spine_levels.py --input data/mtsamples_spine.csv --limit 5
```

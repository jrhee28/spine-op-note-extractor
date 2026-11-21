#!/usr/bin/env bash
# Every experiment that needs the course LLM API, in one go. Run from the repo root with the venv active
# and LLM_PROVIDER=cs221 + CS221_API_KEY in .env. Estimated cost on the course key: about $4 in total
# (most of it the DeepSeek-V4-Pro extractor run); check with the /key/info call in the README first.
#
#   bash scripts/run_llm_experiments.sh
#
# Each step writes to outputs/ and is skipped if its output already exists, so a failed run can be resumed.
set -euo pipefail
W=8   # parallel requests

run() {  # run <output file> <command...>
  local out="$1"; shift
  if [ -e "$out" ]; then echo "skip (exists): $out"; else echo ">> $*"; "$@"; fi
}

python scripts/build_stress_test.py
python scripts/build_heldout_set.py

# 1. The 44 test notes again, with the code-set-v2 fields (transpedicular, redo, hardware removal)
run outputs/extractions_v2.xlsx python extract_spine_levels.py --input data/test_set.csv --runs 5 --workers $W --output outputs/extractions_v2.xlsx
# 2. Stress test (108 synthetic notes)
run outputs/extractions_stress.xlsx python extract_spine_levels.py --input data/stress_test.csv --runs 5 --workers $W --output outputs/extractions_stress.xlsx
# 3. Held-out set: the FROZEN pipeline, run once
run outputs/extractions_heldout.xlsx python extract_spine_levels.py --input data/heldout_set.csv --runs 5 --workers $W --output outputs/extractions_heldout.xlsx
# 4. A stronger model as the extractor (does the pipeline's gain hold as models improve?)
run outputs/extractions_deepseek.xlsx env LLM_MODEL=deepseek-ai/DeepSeek-V4-Pro-0813 python extract_spine_levels.py --input data/test_set.csv --runs 5 --workers $W --output outputs/extractions_deepseek.xlsx
# 5. LLM-gives-codes baseline (with the code list) on the stress test and held-out set
run outputs/llm_codes_candidates_stress.csv python baseline_llm_codes.py --input data/stress_test.csv --candidates --workers $W --out outputs/llm_codes_candidates_stress.csv
run outputs/llm_codes_candidates_heldout.csv python baseline_llm_codes.py --input data/heldout_set.csv --candidates --workers $W --out outputs/llm_codes_candidates_heldout.csv

# No API from here on
python run_pipeline.py --extractions outputs/extractions_v2.xlsx --out outputs/pipeline.csv --learn-params data/labels.csv
python run_pipeline.py --extractions outputs/extractions_stress.xlsx --out outputs/pipeline_stress.csv --learn-params data/labels.csv --learn-extractions outputs/extractions_v2.xlsx
python run_pipeline.py --extractions outputs/extractions_heldout.xlsx --out outputs/pipeline_heldout.csv --learn-params data/labels.csv --learn-extractions outputs/extractions_v2.xlsx
python run_pipeline.py --extractions outputs/extractions_deepseek.xlsx --out outputs/pipeline_deepseek.csv --learn-params data/labels.csv
python train_small_extractor.py --apply data/test_set.csv data/stress_test.csv data/heldout_set.csv \
  --out outputs/extractions_small.csv outputs/extractions_small_stress.csv outputs/extractions_small_heldout.csv
for f in "" _stress _heldout; do python run_pipeline.py --extractions outputs/extractions_small$f.csv --out outputs/pipeline_small$f.csv; done
python scripts/train_flagger.py --pipeline outputs/pipeline.csv \
  --train-pipeline outputs/pipeline_stress.csv --train-notes data/stress_test.csv --train-gold data/stress_labels.csv
for set in "pipeline_stress data/stress_labels.csv" "pipeline_heldout data/heldout_labels.csv" "pipeline_deepseek data/labels.csv" \
           "llm_codes_candidates_stress data/stress_labels.csv" "llm_codes_candidates_heldout data/heldout_labels.csv"; do
  read -r pred gold <<< "$set"; echo "== $pred"; python evaluate.py --pred outputs/$pred.csv --gold $gold | head -6
done
python scripts/analyze_robustness.py > /dev/null && echo "-> results/robustness.md"

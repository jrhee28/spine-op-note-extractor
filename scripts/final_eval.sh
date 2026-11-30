#!/usr/bin/env bash
# Every number for the final report, from saved extractor runs only (no API key, no cost).
#
#   bash scripts/final_eval.sh            # writes outputs/final/ and results/final/
#
# Needs the extraction sheets made by scripts/run_llm_experiments.sh (outputs/extractions_*.xlsx) and the
# baseline prediction files in outputs/. The pipeline is the one the web app runs: hand-set Bayes net
# parameters (learned ones overfit to clean notes, see the stress test) and the material check.
set -euo pipefail
O=outputs/final
mkdir -p "$O" results/final
P="python run_pipeline.py"

# Baselines and oracle were scored on the same 44 notes; copy their prediction files in.
for f in keyword.csv llm_codes_gptoss120b.csv llm_codes_candidates_gptoss120b.csv llm_codes_deepseekv4pro.csv \
         llm_codes_candidates_deepseekv4pro.csv oracle.csv; do cp "outputs/$f" "$O/$f"; done
mkdir -p "$O/v1" && cp outputs/v1/pipeline.csv outputs/v1/pipeline_no_bayes_net.csv "$O/v1/" 2>/dev/null || true

E=outputs/extractions_v2.xlsx
$P --extractions $E --out $O/pipeline.csv
$P --extractions $E --out $O/pipeline_no_material_check.csv --no-material-check
$P --extractions $E --out $O/pipeline_learned.csv --learn-params data/labels.csv
$P --extractions $E --out $O/pipeline_no_repair.csv --no-repair
$P --extractions $E --out $O/pipeline_no_bayes_net.csv --no-bayes-net
$P --extractions $E --out $O/pipeline_soft_rules.csv --soft-rules 5
$P --extractions $E --out $O/pipeline_first_run_only.csv --first-run-only
$P --extractions $E --out $O/pipeline_front_decompressions.csv --front-decompressions
$P --extractions outputs/extractions_deepseek.xlsx --out $O/pipeline_deepseek.csv
$P --extractions outputs/extractions_stress.xlsx --out $O/pipeline_stress.csv
$P --extractions outputs/extractions_stress.xlsx --out $O/pipeline_stress_learned.csv --learn-params data/labels.csv --learn-extractions $E
$P --extractions outputs/extractions_heldout.xlsx --out $O/pipeline_heldout.csv
python scripts/simulate_questions.py --extractions $E --out $O/questions.csv > $O/questions.txt

python scripts/analyze_results.py --outputs $O --results results/final
python scripts/final_numbers.py --outputs $O > results/final/numbers.md
echo "-> results/final/ (results_table.md, numbers.md, figures)"

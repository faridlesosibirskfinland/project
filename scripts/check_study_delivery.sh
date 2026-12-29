#!/usr/bin/env bash
# Ubuntu maintainer integration checks. Run under scripts/log_task.sh.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python_bin=.venv/bin/python
"$python_bin" -B scripts/study_inventory.py --check
"$python_bin" -B scripts/study_proposal.py --check
"$python_bin" -B scripts/check_ranking_sources.py
for control in owner_decisions mpd_contract query_contracts r01_sql_metrics disk_ease static_study basket_study policy_study rerank_study conet_schedule; do
    "$python_bin" -B "scripts/check_${control}.py"
done
"$python_bin" -B scripts/check_study_inputs.py
"$python_bin" -B scripts/check_r17_inputs.py
"$python_bin" -B scripts/check_r01_isolation.py
"$python_bin" -B scripts/check_thesis.py
"$python_bin" -B scripts/check_full_study_executor.py
"$python_bin" -B scripts/check_full_study_release.py
"$python_bin" -B scripts/check_student_update_research.py --delivery scripts/student_update_research.py
node scripts/check_full_study_ui.cjs
"$python_bin" -B scripts/check_full_study_site.py
sha256sum --quiet -c SHA256SUMS
git diff --check
echo 'PASS engineering integration only'

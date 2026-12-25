#!/usr/bin/env bash
# Rebuild everything from the source CSV: data -> SQL -> analysis -> models -> tests.
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/download_data.py
python scripts/clean_data.py > /dev/null
python scripts/make_splits.py
python scripts/run_sql.py > /dev/null
python scripts/analysis.py
python scripts/train.py
python scripts/export_eval.py
python scripts/coverage_study.py > /dev/null
python scripts/recalibrate.py > /dev/null
python scripts/build_api_docs.py > /dev/null
python scripts/build_docs.py > /dev/null
python -m pytest -q

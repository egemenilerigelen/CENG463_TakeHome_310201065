#!/usr/bin/env bash
# Stage 1: data download, audit and fixed splits (no model training).
# Usage: ./run_stage1.sh            (uses .venv/bin/python if present)
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-.venv/bin/python}"
[ -x "$PY" ] || PY=python3
"$PY" scripts/fetch_data.py
"$PY" scripts/audit_student.py > /dev/null
"$PY" scripts/audit_concrete.py > /dev/null
"$PY" scripts/make_splits.py > /dev/null
"$PY" scripts/student_train_diagnostics.py > /dev/null
"$PY" scripts/verify_splits.py

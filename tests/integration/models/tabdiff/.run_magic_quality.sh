#!/usr/bin/env bash
# Local Magic quality run. The pytest case itself stays on the short default budget.
set -euo pipefail
root="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$root"
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TQDM_DISABLE=1
export TABDIFF_MAGIC_EPOCHS="${TABDIFF_MAGIC_EPOCHS:-8000}"
export TABDIFF_MAGIC_SAMPLES="${TABDIFF_MAGIC_SAMPLES:-17118}"
export TABDIFF_MAGIC_ARTIFACT_DIR="${TABDIFF_MAGIC_ARTIFACT_DIR:-$root/tests/integration/models/tabdiff/.magic}"
exec uv run pytest tests/integration/models/tabdiff/test_magic_quality.py -m integration_test -q --tb=short -s

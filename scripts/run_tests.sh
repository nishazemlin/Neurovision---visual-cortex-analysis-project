#!/usr/bin/env bash
# Runs every NeuroVision test suite. Exit code is non-zero if any suite fails.
set -uo pipefail
cd "$(dirname "$0")/.."
fail=0
echo "== core validation";            python tests/scientific/validate_core.py --data-dir datasets/raw | tail -2 || fail=1
echo "== notebooks vs backend";       python tests/scientific/test_notebooks_vs_backend.py --out docs/validation_results.json | tail -1 || fail=1
echo "== API (exact)";                NV_RUNS_DIR=$(mktemp -d) python tests/api/test_api.py | tail -1 || fail=1
echo "== API (lightweight)";          NV_LIGHTWEIGHT=1 NV_RUNS_DIR=$(mktemp -d) python tests/api/test_api.py | tail -1 || fail=1
echo "== browser end-to-end"
PORT=${PORT:-8765}
NV_RUNS_DIR=$(mktemp -d) python -m uvicorn backend.app.main:app --port $PORT >/tmp/nv_test_server.log 2>&1 &
SRV=$!; trap 'kill $SRV 2>/dev/null' EXIT
for i in $(seq 1 30); do curl -sf localhost:$PORT/api/health >/dev/null && break; sleep 1; done
python tests/frontend/test_e2e.py --base-url http://127.0.0.1:$PORT | tail -1 || fail=1
exit $fail

#!/bin/bash
# Run all regression suites from the repository root.
# Needs Python 3 with numpy, scipy, scikit-learn and PyYAML; no GPU or PyTorch.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
for suite in tests/test_*.py; do
    echo "== $suite"
    python3 "$suite"
done

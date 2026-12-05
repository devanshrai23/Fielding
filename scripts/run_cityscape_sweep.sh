#!/bin/bash
# Run every config in the Cityscapes sweep one after another, then summarise.
# Runs are sequential so their timings and GPU memory do not interfere.
# Usage: bash scripts/run_cityscape_sweep.sh [config_dir]
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG_DIR=${1:-benchmark/configs/cityscape/sweep}

if [ ! -d "$CONFIG_DIR" ]; then
    python scripts/generate_cityscape_sweep.py --output-dir "$CONFIG_DIR"
fi

for cfg in "$CONFIG_DIR"/*.yml; do
    job=$(basename "$cfg" .yml)
    if ls -d benchmark/cityscape_sweep/logs/"$job"/*/aggregator/log >/dev/null 2>&1; then
        echo "== $job already has a log, skipping"
        continue
    fi
    echo "== starting $job"
    python docker/driver.py start "$cfg"
    # driver.py launches the job in the background; wait for its aggregator to exit.
    sleep 30
    while pgrep -f "job_name $job " >/dev/null; do sleep 60; done
    echo "== finished $job"
done

python scripts/summarize_sweep.py benchmark/cityscape_sweep/logs \
    --csv benchmark/cityscape_sweep/sweep_runs.csv \
    --markdown benchmark/cityscape_sweep/sweep_summary.md

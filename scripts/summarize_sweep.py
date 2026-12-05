"""Summarise sweep runs from their aggregator logs. Reads real logs only.

For each run it reports the final-round macro accuracy over specialised
clusters (cluster 0, the global reference, is excluded, as in the report),
client migrations ("recluster client X from A into B" with A != B), actual
global reclusterings and gate decisions. Runs are then grouped by variant
(seed removed) and averaged.

Usage:
    python scripts/summarize_sweep.py benchmark/cityscape_sweep/logs \
        --csv sweep_runs.csv --markdown sweep_summary.md
"""
import argparse
import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

TEST_RE = re.compile(r"Cluster (\d+) FL Testing in round: (\d+),.*?'top_1': "
                     r"(?:np\.float\d+\()?([0-9.eE+-]+)")
MIGRATE_RE = re.compile(r"recluster client \d+ from (\d+) into (\d+)")
GLOBAL_RE = re.compile(r"ACTUAL_GLOBAL_RECLUSTER")
DECISION_RE = re.compile(r"MODEL_IMPACT_CHECK:.*final_recluster_decision=(\S+)")
SEED_RE = re.compile(r"_s(\d+)$")


def parse_log(path):
    per_round = defaultdict(dict)
    migrations = global_reclusters = approvals = skips = 0
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            m = TEST_RE.search(line)
            if m:
                cluster, rnd, acc = int(m.group(1)), int(m.group(2)), float(m.group(3))
                if cluster != 0:
                    per_round[rnd][cluster] = acc
                continue
            m = MIGRATE_RE.search(line)
            if m:
                migrations += m.group(1) != m.group(2)
                continue
            if GLOBAL_RE.search(line):
                global_reclusters += 1
                continue
            m = DECISION_RE.search(line)
            if m:
                if m.group(1).startswith(("RECLUSTER", "FALLBACK")):
                    approvals += 1
                else:
                    skips += 1
    if not per_round:
        return None
    last = max(per_round)
    accs = per_round[last].values()
    return {"final_round": last,
            "final_macro_acc": 100.0 * sum(accs) / len(accs),
            "migrations": migrations, "global_reclusters": global_reclusters,
            "gate_approvals": approvals, "gate_skips": skips}


def find_runs(log_root):
    # Layout: <log_root>/<job_name>/<time_stamp>/aggregator/log
    for log in sorted(Path(log_root).glob("*/*/aggregator/log")):
        job = log.parents[2].name
        yield job.replace("cityscape_sweep_", ""), log


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log_root", type=Path)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--markdown", type=Path)
    args = ap.parse_args()

    rows = []
    for job, log in find_runs(args.log_root):
        stats = parse_log(log)
        if stats is None:
            print("skipped (no test results):", log)
            continue
        seed = SEED_RE.search(job)
        rows.append(dict(job=job, variant=SEED_RE.sub("", job),
                         seed=seed.group(1) if seed else "", log=str(log), **stats))
    if not rows:
        raise SystemExit("No completed runs found under %s" % args.log_root)

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    groups = defaultdict(list)
    for row in rows:
        groups[row["variant"]].append(row)
    lines = ["| Variant | Seeds | Final round | Macro accuracy (%) | Migrations | Global reclusters |",
             "| --- | --- | --- | --- | --- | --- |"]
    for variant in sorted(groups):
        g = groups[variant]
        acc = [r["final_macro_acc"] for r in g]
        sd = statistics.stdev(acc) if len(acc) > 1 else 0.0
        lines.append("| {} | {} | {} | {:.2f} ± {:.2f} | {:.0f} | {:.1f} |".format(
            variant, len(g), min(r["final_round"] for r in g), statistics.mean(acc), sd,
            statistics.mean(r["migrations"] for r in g),
            statistics.mean(r["global_reclusters"] for r in g)))
    table = "\n".join(lines)
    print(table)
    if args.markdown:
        args.markdown.write_text(table + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

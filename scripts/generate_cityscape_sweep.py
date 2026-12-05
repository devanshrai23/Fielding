"""Generate Cityscapes configs for the impact-threshold x smoothing-window sweep.

Every variant shares the cityscape_smoothing.yml settings and differs only in
model_impact_threshold, model_impact_smoothing_window and sample_seed. One
baseline (no gate) is generated per seed. The temporal gate stays off.

Usage:
    python scripts/generate_cityscape_sweep.py
    python scripts/generate_cityscape_sweep.py --thresholds 0.02 0.05 0.10 \
        --windows 2 3 5 --seeds 233 1 2 --rounds 101
"""
import argparse
import copy
from pathlib import Path

import yaml

GATE_FLAGS = ("model_impact_aware_reclustering", "model_impact_smoothing",
              "temporal_epsilon_reclustering")


def tag(value):
    return str(value).replace(".", "p")


def generate(thresholds, windows, seeds, rounds, output_dir, base_port):
    root = Path(__file__).resolve().parents[1]
    template = root / "benchmark/configs/cityscape/cityscape_smoothing.yml"
    base = yaml.safe_load(template.read_text(encoding="utf-8"))
    common = {}
    for entry in base["job_conf"]:
        common.update(entry)
    for flag in GATE_FLAGS:
        common.pop(flag, None)
    common.update(rounds=rounds, log_path="./benchmark/cityscape_sweep")

    variants = []
    for seed in seeds:
        variants.append(("baseline_s{}".format(seed), seed, {}))
        for threshold in thresholds:
            for window in windows:
                name = "tau{}_w{}_s{}".format(tag(threshold), window, seed)
                variants.append((name, seed, {
                    "model_impact_aware_reclustering": True,
                    "model_impact_smoothing": True,
                    "model_impact_threshold": threshold,
                    "model_impact_smoothing_window": window,
                }))

    output_dir.mkdir(parents=True, exist_ok=True)
    for index, (name, seed, gate) in enumerate(variants):
        params = dict(common)
        params.update(gate)
        params.update(job_name="cityscape_sweep_" + name, sample_seed=seed,
                      ps_port=base_port + index)
        config = copy.deepcopy(base)
        config["job_conf"] = [{k: v} for k, v in params.items()]
        path = output_dir / ("cityscape_sweep_" + name + ".yml")
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        if yaml.safe_load(path.read_text(encoding="utf-8")) != config:
            raise ValueError("Written configuration failed validation: %s" % path)
    print("Wrote %d configs to %s" % (len(variants), output_dir))
    return len(variants)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.02, 0.05, 0.10])
    ap.add_argument("--windows", type=int, nargs="+", default=[2, 3, 5])
    ap.add_argument("--seeds", type=int, nargs="+", default=[233, 1, 2])
    ap.add_argument("--rounds", type=int, default=101)
    ap.add_argument("--base-port", type=int, default=5200)
    ap.add_argument("--output-dir", type=Path,
                    default=Path(__file__).resolve().parents[1]
                    / "benchmark/configs/cityscape/sweep")
    args = ap.parse_args()
    if any(w < 2 for w in args.windows):
        ap.error("--windows must all be >= 2")
    generate(args.thresholds, args.windows, args.seeds, args.rounds,
             args.output_dir, args.base_port)

"""Tests for boolean flag parsing and the sweep generator/summariser.

The log text below is a hand-written test fixture in the aggregator's log
format, used only to check the parser. It is not an experiment result.
"""
import ast
import argparse
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_str2bool():
    tree = ast.parse((ROOT / "fedscale/cloud/config_parser.py").read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "str2bool")
    ns = {"argparse": argparse}
    exec(compile(ast.Module([fn], []), "config_parser", "exec"), ns)
    return ns["str2bool"]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BoolFlagTests(unittest.TestCase):
    def test_false_strings_are_false(self):
        str2bool = load_str2bool()
        for text in ("False", "false", "0", "no"):
            self.assertFalse(str2bool(text))
        for text in ("True", "true", "1", "yes"):
            self.assertTrue(str2bool(text))
        with self.assertRaises(argparse.ArgumentTypeError):
            str2bool("maybe")

    def test_project_flags_use_str2bool(self):
        text = (ROOT / "fedscale/cloud/config_parser.py").read_text()
        for flag in ("model_impact_aware_reclustering", "model_impact_smoothing",
                     "temporal_epsilon_reclustering"):
            self.assertIn("'--%s', type=str2bool" % flag, text)


FIXTURE = """\
x INFO Cluster 0 FL Testing in round: 100, virtual_clock: 1, results: {'round': 100, 'top_1': 0.50}
x INFO Cluster 1 FL Testing in round: 100, virtual_clock: 1, results: {'round': 100, 'top_1': 0.70}
x INFO Cluster 2 FL Testing in round: 100, virtual_clock: 1, results: {'round': 100, 'top_1': np.float64(0.80)}
x INFO Cluster 1 FL Testing in round: 50, virtual_clock: 1, results: {'round': 50, 'top_1': 0.10}
x INFO recluster client 7 from 1 into 2
x INFO recluster client 8 from 1 into 1
x INFO MODEL_IMPACT_CHECK: cluster_id=1 final_recluster_decision=SKIP_SMOOTHED
x INFO MODEL_IMPACT_CHECK: cluster_id=1 final_recluster_decision=RECLUSTER_SMOOTHED
x INFO ACTUAL_GLOBAL_RECLUSTER count=1 round=40
"""


class SweepToolingTests(unittest.TestCase):
    def test_summariser_parses_fixture(self):
        summarize = load_script("summarize_sweep")
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "log"
            log.write_text(FIXTURE)
            stats = summarize.parse_log(log)
        self.assertEqual(stats["final_round"], 100)
        self.assertAlmostEqual(stats["final_macro_acc"], 75.0)  # cluster 0 excluded
        self.assertEqual(stats["migrations"], 1)                 # 1 -> 1 is not a move
        self.assertEqual(stats["global_reclusters"], 1)
        self.assertEqual((stats["gate_approvals"], stats["gate_skips"]), (1, 1))

    def test_generator_writes_grid(self):
        try:
            import yaml
        except ImportError:
            self.skipTest("PyYAML not installed")
        generate = load_script("generate_cityscape_sweep")
        with tempfile.TemporaryDirectory() as tmp:
            n = generate.generate([0.02, 0.05], [2, 3], [233, 1], 101, Path(tmp), 6000)
            self.assertEqual(n, 2 * (1 + 2 * 2))
            conf = {}
            for entry in yaml.safe_load((Path(tmp) / "cityscape_sweep_tau0p02_w3_s1.yml")
                                        .read_text())["job_conf"]:
                conf.update(entry)
            base = {}
            for entry in yaml.safe_load((Path(tmp) / "cityscape_sweep_baseline_s1.yml")
                                        .read_text())["job_conf"]:
                base.update(entry)
        self.assertEqual(conf["model_impact_threshold"], 0.02)
        self.assertEqual(conf["model_impact_smoothing_window"], 3)
        self.assertEqual(conf["sample_seed"], 1)
        self.assertNotIn("temporal_epsilon_reclustering", conf)
        self.assertNotIn("model_impact_aware_reclustering", base)


if __name__ == "__main__":
    unittest.main()

"""Offline integrity checks for the scalar-loss correction."""
import ast
import csv
import json
import unittest
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]/"experiments"/"exp2_ocp_imitation"
DATA = EXP/"results"/"single_adjoint"


class SingleAdjointTests(unittest.TestCase):
    def test_production_adapter_has_no_state_column_call(self):
        tree = ast.parse((EXP/"baselines"/"imitation_acados.py").read_text(encoding="utf8"))
        calls = [node.func.attr for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)]
        self.assertEqual(calls.count("eval_adjoint_solution_sensitivity"), 1)
        self.assertNotIn("eval_solution_sensitivity", calls)

    def test_gradient_checks(self):
        for problem in ("cartpole", "quadrotor", "robotarm"):
            row = json.loads((DATA/f"check_{problem}.json").read_text())
            self.assertEqual(row["acados_version"], "0.5.1")
            np.testing.assert_allclose(row["single_gradient"], row["columns_gradient"],
                                       atol=1e-9, rtol=1e-7)
            np.testing.assert_allclose(row["directional_gradient"], row["centered_difference"],
                                       atol=1e-7, rtol=1e-4)

    def test_matched_passes_and_medians(self):
        with (DATA/"timing.csv").open() as f:
            table = list(csv.DictReader(f))
        self.assertEqual(len(table), 24)
        for row in table:
            mode, task, method = (row[k] for k in ("mode", "task", "method"))
            samples = []
            for i in (1, 2, 3):
                folder = DATA/f"pass{i}"
                rec = json.loads((folder/f"{mode}_{task}_{method}.json").read_text())
                ref = json.loads((folder/f"{mode}_{task}_acados.json").read_text())
                self.assertEqual(ref["acados_version"], "0.5.1")
                self.assertEqual(rec["protocol"], "wall-single-adjoint-v2")
                self.assertEqual(rec["data_sha256"], ref["data_sha256"])
                self.assertEqual(len(rec["observations"]), 5)
                for x, y in zip(rec["observations"], ref["observations"]):
                    self.assertEqual(x["theta"], y["theta"])
                    self.assertEqual(x["steps"], 50 if mode == "closed_loop" else 32)
                    self.assertAlmostEqual(x["forward_ms"]+x["backward_ms"], x["total_ms"])
                    if method == "Ours":
                        self.assertLessEqual(x["max_residual"], 1e-6)
                samples.append(rec["observations"])
            for k in ("forward_ms", "backward_ms", "total_ms"):
                median = np.median(np.median([[x[k] for x in s] for s in samples], axis=0))
                self.assertAlmostEqual(float(row[k]), median)

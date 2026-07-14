"""T05 量化 LQR 与随机基线测试。"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from cartpole_experiment.evaluation import RandomPolicyController  # noqa: E402
from cartpole_experiment.errors import ContractValidationError  # noqa: E402
from cartpole_experiment.lqr import (  # noqa: E402
    AD,
    BD,
    QuantizedLQRController,
    controllability_rank,
    dare_residual_frobenius,
)


def lqr_params() -> dict[str, object]:
    payload = json.loads(
        (PROJECT_ROOT / "configs/experiment_matrix.json").read_text(encoding="utf-8")
    )
    for baseline in payload["baselines"]:
        if baseline["config_id"] == "quantized_lqr":
            return baseline["algorithm_params"]
    raise AssertionError("quantized_lqr missing")


class QuantizedLQRTests(unittest.TestCase):
    def setUp(self) -> None:
        self.params = lqr_params()
        self.controller = QuantizedLQRController(self.params)

    def test_dare_gain_and_diagnostics(self) -> None:
        diagnostics = self.controller.diagnostics()
        self.assertEqual(diagnostics["controllability_rank"], 4)
        self.assertLessEqual(
            diagnostics["dare_residual_frobenius"],
            self.params["dare_residual_frobenius_max"],
        )
        self.assertLess(diagnostics["closed_loop_spectral_radius"], 1.0)
        np.testing.assert_allclose(
            self.controller.k.reshape(-1),
            np.asarray(self.params["reference_gain"], dtype=np.float64),
            atol=self.params["reference_gain_absolute_tolerance"],
            rtol=0.0,
        )

    def test_controllability_rank_and_residual_helpers(self) -> None:
        self.assertEqual(controllability_rank(AD, BD), 4)
        residual = dare_residual_frobenius(
            self.controller.ad,
            self.controller.bd,
            self.controller.q,
            self.controller.r,
            self.controller.p,
        )
        self.assertLessEqual(residual, self.params["dare_residual_frobenius_max"])

    def test_action_quantization_rule(self) -> None:
        self.assertEqual(self.controller.act((0.0, 0.0, 0.0, 0.0)), 1)
        self.assertGreater(self.controller.continuous_control((1.0, 0.0, 0.0, 0.0)), 0.0)
        self.assertEqual(self.controller.act((1.0, 0.0, 0.0, 0.0)), 1)
        self.assertLess(self.controller.continuous_control((-1.0, 0.0, 0.0, 0.0)), 0.0)
        self.assertEqual(self.controller.act((-1.0, 0.0, 0.0, 0.0)), 0)

    def test_invalid_observation_fails(self) -> None:
        with self.assertRaises(ContractValidationError):
            self.controller.act((0.0, 0.0, np.nan, 0.0))


class RandomPolicyTests(unittest.TestCase):
    def test_seeded_action_sequence_is_reproducible(self) -> None:
        first = RandomPolicyController(seed=0)
        second = RandomPolicyController(seed=0)
        actions_first = [first.act((0.0, 0.0, 0.0, 0.0)) for _ in range(20)]
        actions_second = [second.act((0.0, 0.0, 0.0, 0.0)) for _ in range(20)]
        self.assertEqual(actions_first, actions_second)
        self.assertTrue(all(type(action) is int and action in (0, 1) for action in actions_first))

    def test_invalid_seed_fails(self) -> None:
        with self.assertRaises(ContractValidationError):
            RandomPolicyController(seed=True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

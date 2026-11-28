import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from fs_engine_nn import (  # noqa: E402
    MLP,
    EngineContext,
    compute_restrictor,
    evaluate_engine,
    get_baseline_design,
    optimize_engine_nn,
)


class TestFormulaStudentPythonNN(unittest.TestCase):
    def test_restrictor_choked_flow_and_plenum_damping(self) -> None:
        ctx20 = EngineContext(fuel_id="gasoline", cylinders=4, restrictor_mm=20.0)
        ctx19 = EngineContext(fuel_id="e85", cylinders=4, restrictor_mm=19.0)
        design = get_baseline_design(ctx20)

        r20 = compute_restrictor(design, ctx20)
        r19 = compute_restrictor(design, ctx19)
        self.assertGreater(r20["m_dot_ideal"] * 1000.0, 74.0)
        self.assertLess(r20["m_dot_ideal"] * 1000.0, 75.0)
        self.assertAlmostEqual(r19["m_dot_ideal"] / r20["m_dot_ideal"], (19.0 / 20.0) ** 2, places=6)

        ctx1 = EngineContext(fuel_id="gasoline", cylinders=1, restrictor_mm=20.0)
        d1 = get_baseline_design(ctx1)
        small_p = compute_restrictor({**d1, "plenum_volume_ratio": 1.2}, ctx1)
        large_p = compute_restrictor({**d1, "plenum_volume_ratio": 4.5}, ctx1)
        self.assertGreater(large_p["cd_effective"], small_p["cd_effective"])

    def test_mlp_gradients_match_finite_differences(self) -> None:
        mlp = MLP([3, 5, 2], ["silu", "linear"], seed=7)
        x = [0.25, -0.4, 0.8]
        d_out = [1.1, -0.6]
        _, pre, post = mlp.forward(x)
        mlp.zero_grad()
        d_x = mlp.backward(d_out, pre, post, accumulate_weights=True)

        eps = 1e-6

        def scalar_out(xin):
            y, _, _ = mlp.forward(xin)
            return y[0] * d_out[0] + y[1] * d_out[1]

        for i in range(len(x)):
            xp = list(x)
            xm = list(x)
            xp[i] += eps
            xm[i] -= eps
            fd = (scalar_out(xp) - scalar_out(xm)) / (2.0 * eps)
            self.assertAlmostEqual(d_x[i], fd, places=6)

    def test_neural_optimizer_improves_feasible_design(self) -> None:
        ctx = EngineContext(fuel_id="gasoline", cylinders=4, restrictor_mm=20.0)
        res = optimize_engine_nn(ctx, initial_samples=80, active_rounds=3, seed=2026)
        self.assertTrue(res["best"]["metrics"]["feasible"])
        self.assertGreater(
            res["best"]["metrics"]["objective_score"],
            res["baseline"]["metrics"]["objective_score"],
        )


if __name__ == "__main__":
    unittest.main()

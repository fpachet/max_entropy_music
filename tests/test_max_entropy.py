"""Regression tests for the two independent implementations of pseudo-likelihood."""

import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import OptimizeResult

from mem.algo.max_entropy_fast import MaxEntropyFast
from mem.algo.max_entropy_slow import MaxEntropySlow
from mem.midi.midi import extract_pitches_from_midi


SEQUENCE = [0, 1, 0, 1, 2, 1, 0, 2, 1, 0, 2, 2, 0, 1, 0, 2, 1, 1, 0, 2, 0, 1, 0, 1]


def models(sequence=SEQUENCE, k=2, penalty=1.0):
    q = max(sequence) + 1
    return (
        MaxEntropyFast.on_sequence(sequence, q=q, k_max=k, l=penalty),
        MaxEntropySlow.on_sequence(sequence, q=q, k_max=k, l=penalty),
    )


def slow_params(model):
    return np.concatenate([model.h] + [model.J[k].ravel() for k in range(model.K)])


class TestObjective(unittest.TestCase):
    def test_partitions_loss_and_gradient_agree(self):
        rng = np.random.default_rng(59)
        for sequence, k in [([0, 1, 0], 1), ([0, 1, 2], 3), (SEQUENCE, 4)]:
            for penalty in (0.0, 1.0):
                with self.subTest(length=len(sequence), k=k, penalty=penalty):
                    fast, slow = models(sequence, k, penalty)
                    params = rng.normal(0, 0.3, fast.q + k * fast.q**2)
                    loss, grad = fast.nll_and_grad(params)
                    ref_loss, ref_grad = slow.negative_log_likelihood_and_gradient(params)
                    self.assertTrue(np.issubdtype(slow.all_partitions.dtype, np.floating))
                    assert_allclose(fast.Z, slow.all_partitions, rtol=1e-12)
                    assert_allclose(loss, ref_loss, atol=1e-12, rtol=0)
                    assert_allclose(grad, ref_grad, atol=1e-12, rtol=0)

    def test_gradient_matches_central_differences(self):
        # Stay away from the kink at zero and exercise both signs.
        for penalty in (0.0, 0.8):
            fast, slow = models([0, 0, 1, 0, 1, 1, 1], k=2, penalty=penalty)
            params = np.linspace(-0.45, 0.45, 10)
            step = 1e-6
            for evaluate in (fast.nll_and_grad, slow.negative_log_likelihood_and_gradient):
                with self.subTest(implementation=evaluate.__name__, penalty=penalty):
                    _, grad = evaluate(params)
                    numeric = np.array(
                        [
                            (evaluate(params + delta)[0] - evaluate(params - delta)[0])
                            / (2 * step)
                            for delta in np.eye(len(params)) * step
                        ]
                    )
                    assert_allclose(grad, numeric, atol=1e-8, rtol=0)

    def test_l1_scaling_sign_and_zero_subgradient(self):
        params = np.tile([0.0, 0.12, -0.75], 7)
        scale = 2.5 / len(SEQUENCE)
        for model in models(penalty=2.5):
            with self.subTest(model=type(model).__name__):
                evaluate = (
                    model.nll_and_grad
                    if isinstance(model, MaxEntropyFast)
                    else model.negative_log_likelihood_and_gradient
                )
                loss, grad = evaluate(params)
                model.l = 0.0
                data_loss, data_grad = evaluate(params)
                assert_allclose(loss - data_loss, scale * np.abs(params[3:]).sum())
                expected = scale * np.sign(params)
                expected[:3] = 0.0
                assert_allclose(grad - data_grad, expected, atol=1e-14)


class TestTraining(unittest.TestCase):
    def test_fits_agree_and_satisfy_optimality_conditions(self):
        for penalty in (0.0, 0.35, 1.0):
            with self.subTest(penalty=penalty), warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                fast, slow = models(penalty=penalty)
                self.assertIs(fast.train(), fast)
                self.assertIs(slow.train(), slow)
                params = fast.arrays_to_params()
                assert_allclose(params, slow_params(slow), atol=1e-5, rtol=1e-5)
                assert_allclose(fast.Z, slow.all_partitions, rtol=1e-5)
                assert_allclose(fast.nll(), slow.negative_log_likelihood(), atol=1e-8)
                self.assertLess(fast.nll(), np.log(fast.q))
                # Check optimality against the original, unsplit data loss.
                data, _ = models(penalty=0.0)
                data_loss, grad = data.nll_and_grad(params)
                j = params[fast.q :]
                scale = penalty / len(SEQUENCE)
                assert_allclose(
                    fast.nll(), data_loss + scale * np.abs(j).sum(), atol=1e-12, rtol=0
                )
                assert_allclose(grad[: fast.q], 0, atol=1e-5)
                dj = grad[fast.q :]
                residual = np.where(
                    j == 0,
                    np.maximum(np.abs(dj) - scale, 0),
                    np.abs(dj + scale * np.sign(j)),
                )
                self.assertLess(residual.max(), 1e-5)

    def test_independent_fits_on_bach_partita(self):
        root = Path(__file__).resolve().parents[1]
        notes = extract_pitches_from_midi(root / "examples/data/midi/bach_partita_violin.mid")
        # A short excerpt keeps the reference implementation quick to run.
        _, sequence = np.unique(notes[:16], return_inverse=True)
        fast, slow = models(sequence.tolist())
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            fast.train()
            slow.train()
        assert_allclose(fast.nll(), slow.negative_log_likelihood(), atol=1e-8)
        assert_allclose(fast.arrays_to_params(), slow_params(slow), atol=1e-5)

    def test_strong_penalty_leaves_empirical_frequencies(self):
        counts = np.bincount(SEQUENCE)
        for model in models(penalty=100.0):
            with self.subTest(model=type(model).__name__):
                model.train()
                for k in range(model.K):
                    assert_array_equal(model.J[k], 0.0)
                weights = np.exp(model.h)
                assert_allclose(weights / weights.sum(), counts / counts.sum(), atol=1e-6)

    def test_iteration_limit_warns_and_retains_a_finite_fit(self):
        fast, slow = models()
        for model in (fast, slow):
            with self.assertWarnsRegex(RuntimeWarning, "1 iteration"):
                model.train(max_iter=1)
        self.assertTrue(np.isfinite(fast.nll()))
        assert_allclose(fast.arrays_to_params(), slow_params(slow), atol=1e-12)
        assert_allclose(fast.nll(), slow.negative_log_likelihood(), atol=1e-12)

    def test_invalid_regularization_is_rejected(self):
        for penalty in (-1.0, np.inf, np.nan):
            for model in models(penalty=penalty):
                with self.assertRaisesRegex(ValueError, "L1 penalty"):
                    model.train()

    def test_failed_optimization_preserves_previous_fit(self):
        def fail(objective, x0, **kwargs):
            # Leave a rejected trial in the evaluator, as a line search might.
            value, grad = objective(x0)
            return OptimizeResult(
                x=x0, fun=value, jac=grad, nit=1, success=False, status=2,
                message="ABNORMAL",
            )

        fast, slow = models()
        fast.train()
        slow.train()
        before = fast.arrays_to_params(), slow_params(slow), fast.Z, slow.all_partitions
        with patch("mem.algo._optimizer.minimize", side_effect=fail):
            for model in (fast, slow):
                with self.assertRaisesRegex(RuntimeError, "ABNORMAL"):
                    model.train()
        after = fast.arrays_to_params(), slow_params(slow), fast.Z, slow.all_partitions
        for saved, current in zip(before, after):
            assert_array_equal(saved, current)


if __name__ == "__main__":
    unittest.main()

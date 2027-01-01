# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The sparse direct solve with Apple's Accelerate framework (solvers/linear/accelerate.py), on macOS: it agrees
with a dense solve of small matrices, positive definite and not; a matrix that is not symmetric is solved by the
sparse LU; the symbolic factorization is kept while the pattern holds and made again where it grows; a singular
matrix is a failed step.

The comparisons are with NumPy's dense solve in FP64, to 1e-9 of the largest entry of the solution: round-off of a
direct solve of a matrix whose condition number is below 100. No FEBio counterpart: a linear solver, not mechanics.
"""

import sys
import unittest

import numpy as np
import warp as wp
import warp.sparse
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.assembly.system import SolveError
from febio_warp.solvers.linear import accelerate, warp_linear
from febio_warp.solvers.linear.warp_linear import dense, factor, solve


def block_matrix(n=12, seed=0, shift=8.0, symmetric=True, more=(), singular=False):
    """A sparse matrix of 3x3 blocks on the test device, and it dense on the host. `shift` on the diagonal makes it
    positive definite (8) or leaves it indefinite (0); `more` are further pairs of block rows to couple."""
    rng = np.random.default_rng(seed)
    rows, cols, vals = [], [], []
    ring = [(a, b) for a in range(n) for b in sorted({a, (a + 1) % n, (a + 5) % n})]
    for i, j in ring + list(more):
        rows.append(i)
        cols.append(j)
        vals.append(rng.normal(size=(3, 3)) + (shift * np.eye(3) if i == j else 0.0))
    if symmetric:
        rows, cols, vals = rows + cols, cols + rows, vals + [v.T for v in vals]
    if singular:
        vals = [0.0 * v if r == 0 or c == 0 else v for r, c, v in zip(rows, cols, vals, strict=True)]
    A = warp.sparse.bsr_from_triplets(
        n,
        n,
        wp.array(rows, dtype=wp.int32, device=DEVICE),
        wp.array(cols, dtype=wp.int32, device=DEVICE),
        wp.array(np.array(vals), dtype=wp.mat33d, device=DEVICE),
        prune_numerical_zeros=False,
    )
    return A, dense(A)


class NotOnThisMachine(unittest.TestCase):
    @unittest.skipIf(sys.platform == "darwin", "macOS: the solver is available here")
    def test_elsewhere_it_says_why_and_adds_no_method(self):
        self.assertFalse(accelerate.available())
        with self.assertRaisesRegex(accelerate.AccelerateUnavailable, "macOS only"):
            accelerate.enable()
        self.assertNotIn(accelerate.NAME, warp_linear.methods())


@unittest.skipUnless(accelerate.available(), "Apple's Accelerate framework: macOS with a C compiler")
class Accelerate(unittest.TestCase):
    def setUp(self):
        accelerate.enable()
        accelerate.drop()
        accelerate.reset_stats()
        self.addCleanup(warp_linear.unregister, accelerate.NAME)
        self.addCleanup(accelerate.drop)

    def check(self, A, K, seed=1):
        b = np.random.default_rng(seed).normal(size=(A.nrow, 3))
        expected = np.linalg.solve(K, b.reshape(-1)).reshape(-1, 3)
        x, iterations = solve(A, wp.array(b, dtype=wp.vec3d, device=DEVICE), accelerate.NAME)
        np.testing.assert_allclose(x.numpy(), expected, rtol=0, atol=1e-9 * abs(expected).max())
        self.assertEqual(iterations, 1)
        return b, expected

    def test_enabled_twice_is_one_method(self):
        accelerate.enable()
        self.assertEqual(warp_linear.methods().count(accelerate.NAME), 1)
        self.assertNotIn(accelerate.NAME, warp_linear.METHODS)
        self.assertEqual(warp_linear.registered_precision(accelerate.NAME), ("float64", 0))

    def test_positive_definite_is_cholesky(self):
        A, K = block_matrix()
        self.assertGreater(np.linalg.eigvalsh(K).min(), 0.0)
        self.check(A, K)
        self.assertEqual(
            accelerate.STATS, {"factorizations": 1, "analyses": 1, "grown": 0, "ldlt": 0, "unsymmetric": 0}
        )

    def test_indefinite_is_ldlt(self):
        A, K = block_matrix(shift=0.0, seed=3)
        eigenvalues = np.linalg.eigvalsh(K)
        self.assertLess(eigenvalues.min(), 0.0)
        self.assertGreater(eigenvalues.max(), 0.0)
        self.check(A, K)
        self.assertEqual(accelerate.STATS["ldlt"], 1)
        self.assertEqual(accelerate.STATS["unsymmetric"], 0)

    def test_cholesky_is_left_out_after_it_failed_and_tried_again(self):
        A, K = block_matrix(shift=0.0, seed=3)
        for _ in range(accelerate.SKIP_FIRST + 2):
            self.check(A, K)
        # Cholesky and LDL^T analysed once each; Cholesky tried at the first and at the last factorization only.
        self.assertEqual(accelerate.STATS["analyses"], 2)
        self.assertEqual(accelerate.STATS["ldlt"], accelerate.SKIP_FIRST + 2)
        positive, positive_dense = block_matrix()
        for _ in range(2 * accelerate.SKIP_FIRST + 1):
            self.check(positive, positive_dense)
        self.assertLess(accelerate.STATS["ldlt"], 3 * accelerate.SKIP_FIRST + 3)

    def test_unsymmetric_is_the_sparse_lu(self):
        A, K = block_matrix(symmetric=False)
        self.assertGreater(abs(K - K.T).max(), 0.1)
        b, expected = self.check(A, K)
        self.assertEqual(accelerate.STATS["unsymmetric"], 1)
        self.assertEqual(accelerate.STATS["analyses"], 0)
        X = factor(A, accelerate.NAME).back_solve_many(wp.array(np.stack([b, 2 * b]), dtype=wp.vec3d, device=DEVICE))
        np.testing.assert_allclose(X.numpy()[1], 2 * expected, rtol=0, atol=2e-9 * abs(expected).max())

    def test_several_right_hand_sides(self):
        A, K = block_matrix()
        b, expected = self.check(A, K)
        factors = factor(A, accelerate.NAME)
        X = factors.back_solve_many(wp.array(np.stack([b, 2 * b, -b]), dtype=wp.vec3d, device=DEVICE))
        for row, scale in enumerate((1.0, 2.0, -1.0)):
            np.testing.assert_allclose(X.numpy()[row], scale * expected, rtol=0, atol=2e-9 * abs(expected).max())
        np.testing.assert_allclose(
            factors.back_solve(wp.array(b, dtype=wp.vec3d, device=DEVICE)).numpy(),
            expected,
            rtol=0,
            atol=1e-9 * abs(expected).max(),
        )

    def test_the_analysis_is_kept_while_the_pattern_holds(self):
        for seed in range(4):  # other values, the same pattern
            self.check(*block_matrix(seed=seed))
        self.assertEqual(accelerate.STATS["factorizations"], 4)
        self.assertEqual(accelerate.STATS["analyses"], 1)
        self.assertEqual(accelerate.STATS["grown"], 0)

    def test_the_pattern_grows_and_serves_the_smaller_matrix_after(self):
        self.check(*block_matrix())
        self.check(*block_matrix(more=[(0, 3), (2, 9)]))  # entries outside the kept pattern: analysed again
        self.assertEqual((accelerate.STATS["analyses"], accelerate.STATS["grown"]), (2, 1))
        self.check(*block_matrix(seed=7))  # inside the grown pattern: zeros where it has no entry
        self.check(*block_matrix(more=[(2, 9)], seed=8))
        self.assertEqual((accelerate.STATS["analyses"], accelerate.STATS["grown"]), (2, 1))

    def test_earlier_factors_still_solve_after_the_pattern_grew(self):
        A, K = block_matrix()
        b, expected = self.check(A, K)
        factors = factor(A, accelerate.NAME)
        self.check(*block_matrix(more=[(0, 3)]))
        x = factors.back_solve(wp.array(b, dtype=wp.vec3d, device=DEVICE))
        np.testing.assert_allclose(x.numpy(), expected, rtol=0, atol=1e-9 * abs(expected).max())

    def test_a_much_smaller_matrix_starts_a_pattern_of_its_own(self):
        self.check(*block_matrix(more=[(i, j) for i in range(12) for j in range(i + 2, 12)]))
        self.check(*block_matrix())
        self.assertEqual((accelerate.STATS["analyses"], accelerate.STATS["grown"]), (2, 0))

    def test_singular_is_a_failed_step(self):
        A, _ = block_matrix(singular=True)
        with self.assertRaises(SolveError):
            solve(A, wp.array(np.ones((A.nrow, 3)), dtype=wp.vec3d, device=DEVICE), accelerate.NAME)


if __name__ == "__main__":
    unittest.main()

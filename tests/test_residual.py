"""Training/inference separation for the supervised controls."""

import unittest
import numpy as np
from scan_phase.residual import fit, predict


class ResidualChecks(unittest.TestCase):
    def test_feature_contract(self):
        rng = np.random.default_rng(17)
        n = 64
        f = np.tile(np.eye(4), (n, 1, 1))
        f[:, 0, 3] = np.arange(n) + rng.normal(scale=0.1, size=n)
        g = f.copy()
        g[:, 0, 3] = np.arange(n)
        m = rng.normal(scale=0.035, size=(n, 6, 6))
        t = (np.arange(n) * 100)[:, None] + np.array([0, 46, 92])
        train = [(f, m, t, g, np.ones(n, bool))]
        for mode in ["motion", "fixed", "phase"]:
            model = fit(train, mode)
            self.assertEqual(model[-1].shape, (6, 48 if mode == "motion" else 60))
            out = predict(model, f, m, t)
            self.assertTrue(np.isfinite(out).all())
            changed = predict(model, f, -m, t)
            if mode == "phase":
                self.assertGreater(np.max(abs(out - changed)), 1.0e-6)
            else:
                np.testing.assert_array_equal(out, changed)
            f2 = f.copy()
            f2[15, 1, 3] += 1
            np.testing.assert_array_equal(out[:14], predict(model, f2, m, t)[:14])


if __name__ == "__main__":
    unittest.main()

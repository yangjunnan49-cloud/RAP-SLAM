"""Dataset-free sweep-end checks using independent 4 x 4 matrix logarithms."""

import unittest

import numpy as np
from scipy.linalg import expm, logm

from scan_phase.endpoint import endpoint


def increment(a, b):
    return logm(np.linalg.solve(a, b)).real


def reference(poses, times, gains):
    """Slow reference for scalar operators A_i = gain_i I."""
    start, mid, end = times.T
    h = (end - mid) / (end - start)
    x = poses.copy()
    s = poses.copy()
    for i in range(2, len(poses)):
        prior = increment(poses[i - 2], poses[i - 1])
        x[i] = poses[i] @ expm(-h[i] * prior)
        v = increment(x[i - 1], x[i])
        s[i] = x[i] @ expm(gains[i] * (v - prior))

    out = poses.copy()
    for i in range(2, len(poses) - 1):
        a = (end[i] - mid[i]) / (mid[i + 1] - mid[i])
        out[i] = s[i] @ expm(a * increment(s[i], s[i + 1]))
    out[-1] = s[-1] @ expm(h[-1] * increment(x[-2], x[-1]))
    return out, s


class Endpoint(unittest.TestCase):
    def setUp(self):
        self.u = np.array(
            [
                [0.0, -0.12, 0.02, 0.6],
                [0.12, 0.0, -0.03, 0.1],
                [-0.02, 0.03, 0.0, 0.04],
                [0.0, 0.0, 0.0, 0.0],
            ]
        )
        bend = np.zeros((4, 4))
        bend[1, 2], bend[2, 1], bend[2, 3] = 0.01, -0.01, 0.03
        k = np.arange(10)
        self.f = np.stack([expm(i * self.u) @ expm(i**2 * bend) for i in k])
        self.g = np.linspace(-0.18, 0.26, len(k))
        self.m = self.g[:, None, None] * np.eye(6)
        # Nonuniform intervals and a large epoch expose premature float casts.
        self.t = (
            1_700_000_000_000_000_000
            + (k * 100_000_001 + k**2 * 40_007)[:, None]
            + np.array([0, 43_000_003, 98_000_019])
        )

    def test_zero_geometry_screw(self):
        out = endpoint(self.f, np.zeros_like(self.m), self.t)
        expected, _ = reference(self.f, self.t, self.g * 0)
        np.testing.assert_allclose(out, expected, atol=1e-11, rtol=0)
        np.testing.assert_array_equal(out[:2], self.f[:2])
        self.assertGreater(np.linalg.norm(out - self.f), 1e-3)
        shifted = self.t - self.t[0, 0]
        np.testing.assert_array_equal(out, endpoint(self.f, self.m * 0, shifted))

    def test_geometry_and_last_sweep(self):
        expected, s = reference(self.f, self.t, self.g)
        out = endpoint(self.f, self.m, self.t)
        np.testing.assert_allclose(out, expected, atol=1e-11, rtol=0)
        # Using corrected midpoints for the last velocity would change this pose.
        start, mid, end = self.t[-1]
        h = (end - mid) / (end - start)
        alternative = s[-1] @ expm(h * increment(s[-2], s[-1]))
        self.assertGreater(np.linalg.norm(out[-1] - alternative), 1e-5)
        short = endpoint(self.f[:4], self.m[:4], self.t[:4])
        target, _ = reference(self.f[:4], self.t[:4], self.g[:4])
        np.testing.assert_allclose(short, target, atol=1e-11, rtol=0)

    def test_constant_twist_and_startup(self):
        k = np.arange(len(self.f))
        poses = np.stack([expm(i * self.u) for i in k])
        times = k[:, None] * 100_000_000 + np.array([0, 50_000_000, 100_000_000])
        zero = endpoint(poses, self.m * 0, times)
        np.testing.assert_allclose(zero, poses, atol=1e-11, rtol=0)
        # X_1 = F_1 because the two initial motion priors are zero.
        # Consequently v_2 is half a step and S_2 alone has a startup offset.
        expected = poses.copy()
        expected[2] = poses[2] @ expm(-0.25 * self.g[2] * self.u)
        out = endpoint(poses, self.m, times)
        np.testing.assert_allclose(out, expected, atol=1e-11, rtol=0)

    def test_one_sweep_lookahead(self):
        full = endpoint(self.f, self.m, self.t)
        for n in range(4, len(full)):
            short = endpoint(self.f[:n], self.m[:n], self.t[:n])
            np.testing.assert_allclose(short[:-1], full[: n - 1], atol=1e-11, rtol=0)
        changed = self.m.copy()
        changed[6] += np.eye(6) * 0.1
        other = endpoint(self.f, changed, self.t)
        np.testing.assert_array_equal(other[:5], full[:5])
        self.assertGreater(np.linalg.norm(other[5] - full[5]), 1e-6)

    def test_world_frame_and_read_only_inputs(self):
        for arr in (self.f, self.m, self.t):
            arr.setflags(write=False)
        transform = expm(3.2 * self.u)
        out = endpoint(self.f, self.m, self.t)
        moved = endpoint(transform @ self.f, self.m, self.t)
        np.testing.assert_allclose(moved, transform @ out, atol=1e-11, rtol=0)

    def test_invalid_inputs(self):
        for epochs in (None, self.t.astype(float), self.t[:, :2], self.t[::-1]):
            with self.assertRaises(ValueError):
                endpoint(self.f, self.m, epochs)
        for offset in (0, 1000):
            bad = self.t.copy()
            bad[3, 2] = bad[4, 1] + offset
            with self.assertRaisesRegex(ValueError, "next midpoint"):
                endpoint(self.f, self.m, bad)
        with self.assertRaises(ValueError):
            endpoint(self.f[:3], self.m[:3], self.t[:3])
        with self.assertRaises(ValueError):
            endpoint(self.f, self.m[1:], self.t)


if __name__ == "__main__":
    unittest.main()

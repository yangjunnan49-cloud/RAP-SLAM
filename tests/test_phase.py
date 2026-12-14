"""Reference checks independent of a LiDAR dataset."""

import sys
import tempfile
import unittest
from pathlib import Path
from subprocess import run
import numpy as np
from scipy.linalg import expm
from scan_phase import phase_matrix, correct
from scan_phase.example import fixture


def skew(u):
    a, b, c = u
    return np.array([[0.0, -c, b], [c, 0.0, -a], [-b, a, 0.0]])


class ScanPhase(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(41)
        self.p = rng.normal(size=(300, 3)) * 7
        self.s = rng.uniform(-0.05, 0.05, len(self.p))
        self.ids = rng.choice(len(self.p), 120, replace=False)
        self.a = phase_matrix(self.p, self.s, self.ids)
        self.z = fixture(n=17)
        self.stack = np.tile(self.a, (17, 1, 1))

    def test_independent_least_squares(self):
        blocks = np.stack([np.hstack([np.eye(3), -skew(p)]) for p in self.p[self.ids]])
        s = (self.s[self.ids] - self.s.min()) / np.ptp(self.s) - 0.5
        full = blocks.reshape(-1, 6)
        target = -(s[:, None, None] * blocks).reshape(-1, 6)
        a = np.linalg.lstsq(full, target, rcond=None)[0]
        np.testing.assert_allclose(a, self.a, atol=1e-11)
        h = full.T @ full
        np.testing.assert_allclose(h @ a, a.T @ h, atol=1e-10)
        self.assertLessEqual(abs(np.linalg.eigvals(a)).max(), 0.5 + 1e-10)

    def test_reversal(self):
        np.testing.assert_allclose(
            self.a, -phase_matrix(self.p, -self.s, self.ids), atol=1e-11
        )

    def test_pose_support(self):
        f = self.z["poses"]
        u = np.zeros((4, 4))
        u[:3, :3] = skew([0.3, 0.5, 0.1])
        u[:3, 3] = [1.0, 2.0, 3.0]
        T = expm(u)
        for target in ("mid", "end"):
            for mode in ("split", "source", "center", "time", "time_pos"):
                kw = dict(target=target, mode=mode)
                v = correct(f, self.stack, **kw)
                np.testing.assert_allclose(
                    correct(T @ f, self.stack, **kw), T @ v, atol=1e-10
                )
                np.testing.assert_allclose(v[:2], f[:2], atol=1e-11)
                truncated = correct(f[:-4], self.stack[:-4], **kw)
                np.testing.assert_allclose(truncated[:-1], v[:-5], atol=1e-10)
            zero = correct(f, self.stack * 0, target=target)
            np.testing.assert_allclose(
                zero, correct(f, self.stack, target=target, mode="time_pos"), atol=1e-10
            )

    def test_invalid_inputs(self):
        for p in (self.p * 0, self.p * np.nan):
            with self.assertRaises(ValueError):
                phase_matrix(p, self.s, self.ids)
        t = self.z["epochs_ns"].copy()
        t[5, 1] = t[5, 0]
        with self.assertRaises(ValueError):
            correct(self.z["poses"], self.stack, t)
        with self.assertRaises(ValueError):
            correct(self.z["poses"], self.stack, target="start")
        with self.assertRaises(ValueError):
            correct(self.z["poses"][:3], self.stack[:3])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as t:
            src = Path(t) / "in.npz"
            dest = Path(t) / "out.npz"
            np.savez(src, **self.z)
            cmd = [
                sys.executable,
                "-m",
                "scan_phase",
                str(src),
                str(dest),
                "--all-points",
            ]
            run(cmd, check=True, capture_output=True)
            with np.load(dest) as z:
                np.testing.assert_array_equal(
                    z["timestamps_ns"], self.z["epochs_ns"][:, 2]
                )
                np.testing.assert_allclose(
                    z["poses"], correct(self.z["poses"], z["matrices"], target="end")
                )
            self.assertNotEqual(run(cmd, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()

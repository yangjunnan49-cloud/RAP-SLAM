"""Measure the local response to changed deskew on previously recorded sweeps.

This diagnostic requires kiss-icp 1.3.0. It does not read a reference trajectory.
Supply an end trajectory and the raw point/time arrays accepted by scan_phase.
"""

import argparse
import csv
from pathlib import Path
import numpy as np
from .core import _log, _exp, phase_matrix


def response(poses, epochs, scan, i):
    """Build a new six-sweep target, then change one component at a time."""
    from kiss_icp.kiss_icp import KissICP
    from kiss_icp.config import KISSConfig

    if not 8 <= i < len(poses):
        raise ValueError("A probe needs six earlier sweeps and two prior poses")
    cfg = KISSConfig()
    cfg.mapping.voxel_size = 1.0
    cfg.registration.max_num_threads = 1
    reg = KissICP(cfg)

    def prior(j):
        return np.linalg.solve(poses[j - 2], poses[j - 1])

    for j in range(i - 6, i):
        xyz, t = scan(j)
        cloud = reg.preprocessor.preprocess(xyz, t, prior(j))
        _, points = reg.voxelize(cloud)
        reg.local_map.update(points, poses[j])
    xyz, t = scan(i)
    twist = _log(prior(i)[None])[0]
    first, mid, last = epochs[i]
    h = (last - mid) / (last - first)
    start = poses[i] @ _exp(-h * twist[None])[0]
    operator = phase_matrix(xyz, t)

    def solve(w):
        transport = _exp(h * w[None])[0]
        frame = reg.preprocessor.preprocess(xyz, t, _exp(w[None])[0])
        pts, _ = reg.voxelize(frame)
        end = reg.registration.align_points_to_map(
            points=pts,
            voxel_map=reg.local_map,
            initial_guess=start @ transport,
            max_correspondance_distance=3.0,
            kernel=1.0,
        )
        return end @ np.linalg.inv(transport)

    out = {}
    for label, j, mag in [("yaw", 5, np.deg2rad(0.5)), ("x", 0, 0.1)]:
        delta = np.eye(6)[j] * mag
        neg = solve(twist - delta)
        pos = solve(twist + delta)
        actual = 0.5 * _log(np.linalg.solve(neg, pos)[None])[0]
        out[label] = (actual, operator @ delta)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--start", default=40, type=int)
    parser.add_argument("--step", default=80, type=int)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as z:
        poses, epochs, x, t, ptr = (
            z[k] for k in ["poses", "epochs_ns", "points", "offsets", "indptr"]
        )
    if (
        ptr.dtype.kind != "i"
        or ptr.shape != (len(poses) + 1,)
        or ptr[0] != 0
        or ptr[-1] != len(x)
        or x.shape != (len(t), 3)
        or np.any(np.diff(ptr) < 3)
        or epochs.shape != (len(poses), 3)
        or np.any(np.diff(epochs, axis=1) <= 0)
        or args.step <= 0
        or not 8 <= args.start < len(poses)
    ):
        parser.error("Check scan bounds, step and inputs")

    def read(i):
        a, b = ptr[i : i + 2]
        return np.ascontiguousarray(x[a:b], dtype=float), np.ascontiguousarray(
            t[a:b], dtype=float
        )

    rows = []
    for i in range(args.start, len(poses), args.step):
        for key, (actual, pred) in response(poses, epochs, read, i).items():
            rows.append([i, key, *actual, *pred])
    with args.csv.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["index", "perturbation"]
            + [
                a + "_" + b
                for a in ["observed", "predicted"]
                for b in ("x", "y", "z", "rx", "ry", "rz")
            ]
        )
        w.writerows(rows)


if __name__ == "__main__":
    main()

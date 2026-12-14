"""A one-scan-lookahead final-trajectory correction for spinning LiDAR.

All transforms map sensor coordinates to the world. Use SI units and
integer nanoseconds for the scan epochs. No ground truth or fitted weights.
"""

import numpy as np
from scipy.spatial.transform import Rotation


def _hat(v):
    x, y, z = np.moveaxis(v, -1, 0)
    a = 0.0 * x
    return np.stack([a, -z, y, z, a, -x, -y, x, a], -1).reshape(v.shape[:-1] + (3, 3))


def _jacobian(w):
    theta = np.linalg.norm(w, axis=1)
    a = 0.5 * np.sinc(theta / (2 * np.pi)) ** 2
    b = np.where(
        theta < 0.001,
        1 / 6 - theta**2 / 120 + theta**4 / 5040,
        (theta - np.sin(theta)) / np.maximum(theta**3, 1.0e-30),
    )
    h = _hat(w)
    return np.eye(3) + a[:, None, None] * h + b[:, None, None] * (h @ h)


def _exp(u):
    z = np.tile(np.eye(4), (len(u), 1, 1))
    z[:, :3, :3] = Rotation.from_rotvec(u[:, 3:]).as_matrix()
    z[:, :3, 3:] = _jacobian(u[:, 3:]) @ u[:, :3, None]
    return z


def _log(z):
    w = Rotation.from_matrix(z[:, :3, :3]).as_rotvec()
    v = np.linalg.solve(_jacobian(w), z[:, :3, 3:])
    return np.column_stack((v[:, :, 0], w))


def phase_matrix(points, offsets, indices=None):
    """Use whole-scan time bounds. Duplicate raw coordinates take the first timestamp.

    With explicit indices only NumPy is needed here. Otherwise use KISS-ICP
    voxel sampling on *raw* returns, without trajectory or deskew.
    """
    p = np.ascontiguousarray(points, dtype=np.float64)
    t = np.asarray(offsets, dtype=np.float64)
    if (
        t.ndim != 1
        or p.shape != (t.size, 3)
        or t.size < 3
        or not np.isfinite(p).all()
        or not np.isfinite(t).all()
        or t.min() >= t.max()
    ):
        raise ValueError(
            "Expected matched finite N x 3 points and nonconstant point times"
        )
    if indices is None:
        from kiss_icp.kiss_icp import voxel_down_sample

        sq = np.einsum("ij,ij->i", p, p)
        raw = p[(sq > 0) & (sq < 10000)]
        if len(raw) < 3:
            raise ValueError("Fewer than three returns in range")
        q = voxel_down_sample(voxel_down_sample(raw, 0.5), 1.5)
        index = {u.tobytes(): -1 for u in q}
        for k, v in enumerate(p):
            b = v.tobytes()
            if index.get(b, None) == -1:
                index[b] = k
        indices = np.array([index[u.tobytes()] for u in q], dtype=np.int64)
    ids = np.asarray(indices)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
        or np.any(ids >= len(t))
        or np.unique(ids).size != len(ids)
        or len(ids) < 3
    ):
        raise ValueError("Invalid source indices")
    x = p[ids]
    s = (t[ids] - t.min()) / (t.max() - t.min()) - 0.5

    def normal(total, first, second):
        h = _hat(first)
        return np.block(
            [[total * np.eye(3), -h], [h, np.trace(second) * np.eye(3) - second]]
        )

    H = normal(len(x), x.sum(0), x.T @ x)
    if np.linalg.cond(H) >= 1.0e12:
        raise ValueError("Degenerate return geometry")
    return -np.linalg.solve(H, normal(s.sum(), s @ x, x.T @ (s[:, None] * x)))


def correct(end_poses, operators, epochs_ns=None, *, mode="split", target="mid"):
    """Return estimated poses at the middle or end of each sweep.

    Use target="end" to return to the original timestamps. The end transport
    uses velocities of the uncorrected midpoint series. The one-step support
    applies to the correction, independent of any upstream graph optimization.
    mode="split" smooths the positions of one-sided estimates and takes
    orientations from two-sided estimates. "center" and "source" use one
    branch alone. "time" and "time_pos" are geometry-free controls.
    Assumes a continuous run with roughly equal scan periods.

    F[i] is an optimized sweep-end estimate. The first two sweeps have
    identity motion priors. Use an N x 3 [first, middle, last] table or
    omit it if the target is exactly halfway through each scan.
    """
    f = np.asarray(end_poses, dtype=float)
    A = np.asarray(operators, dtype=float)
    if f.ndim != 3:
        raise ValueError("Expected poses as N x 4 x 4")
    n = len(f)
    if (
        n < 4
        or f.shape != (n, 4, 4)
        or A.shape != (n, 6, 6)
        or not np.isfinite(A).all()
        or not np.isfinite(f).all()
        or not np.allclose(f[:, 3], [0, 0, 0, 1], rtol=0, atol=1e-8)
    ):
        raise ValueError("Expected at least four finite poses and 6 x 6 phase matrices")
    r = f[:, :3, :3]
    if (
        np.max(abs(np.linalg.det(r) - 1)) > 1e-5
        or np.max(abs(r.transpose(0, 2, 1) @ r - np.eye(3))) > 1e-5
    ):
        raise ValueError("Invalid orientation")
    a = np.full(n, 0.5)
    if epochs_ns is not None:
        t = np.asarray(epochs_ns)
        if (
            t.shape != (n, 3)
            or t.dtype.kind != "i"
            or not np.all(np.diff(t, axis=1) > 0)
            or not np.all(np.diff(t, axis=0) > 0)
        ):
            raise ValueError("Expected strictly ordered integer acquisition times")
        a = (t[:, 2] - t[:, 1]) / (t[:, 2] - t[:, 0])
    old = np.zeros((n, 6))
    old[2:] = _log(np.linalg.solve(f[:-2], f[1:-1]))
    x = f @ _exp(-a[:, None] * old)
    steps = _log(np.linalg.solve(x[1:-1], x[2:]))

    def update(motion):
        z = x.copy()
        z[2:] = x[2:] @ _exp((A[2:] @ (motion - old[2:])[:, :, None])[:, :, 0])
        return z

    # These second differences use one future frame. Smoothing the
    # two-sided estimate here would require one additional frame.
    centered = np.vstack(((steps[:-1] + steps[1:]) / 2, steps[-1:]))
    if mode in ("time", "time_pos"):
        past = x
        result = x.copy()
    elif mode in ("source", "center", "split"):
        past = update(steps)
        result = past if mode == "source" else update(centered)
    else:
        raise ValueError("Unknown mode")
    if mode in ("split", "time_pos"):
        delta = _log(np.linalg.solve(past[1:-1], past[2:]))
        sm = past[2:-1] @ _exp(np.diff(delta, axis=0) * 0.25)
        result[2:-1, :3, 3] = sm[:, :3, 3]
    if target == "end":
        result[2:] = result[2:] @ _exp(a[2:, None] * centered)
    elif target != "mid":
        raise ValueError("Expected target 'mid' or 'end'")
    return result

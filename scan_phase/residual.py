"""Supervised controls for the sweep-end estimator.

Fit with other complete drives. Never pass the test trajectory's reference to fit().
The primary endpoint() estimator has no parameters fitted from data.
"""

import numpy as np
from .core import _hat, _exp, _log
from .endpoint import endpoint

_SCALE = np.array([1.0, 1.0, 1.0, 10.0, 10.0, 10.0])


def _features(end, operators, times, mode, mean):
    n = len(end)
    baseline = endpoint(end, np.zeros_like(operators), times)
    first, mid, last = times.T
    fraction = ((last - mid) / (last - first))[:, None]
    steps = _log(np.linalg.inv(end[:-1]) @ end[1:])
    old = np.zeros((n, 6))
    old[2:] = steps[:-1]
    x = end @ _exp(-fraction * old)
    v = np.zeros_like(old)
    v[2:] = _log(np.linalg.inv(x[1:-1]) @ x[2:])
    mismatch = v - old
    acc = np.zeros_like(old)
    acc[2:] = np.diff(steps, axis=0)
    cols = [q[j : n - 3 + j] * _SCALE for q in (mismatch, acc) for j in (1, 2, 3)]
    cols.extend((v[2:-1] * _SCALE, v[3:] * _SCALE))
    if mode != "motion":
        m = operators if mode == "phase" else np.broadcast_to(mean, operators.shape)
        update = np.einsum("nij,nj->ni", m, mismatch) * _SCALE
        cols.extend((update[2:-1], update[3:]))
    features = np.zeros((n, len(cols) * 6))
    features[2:-1] = np.column_stack(cols)
    return baseline, features


def _statistics(z, x, reference, valid):
    valid = np.asarray(valid, dtype=bool).copy()
    if valid.shape != (len(z),) or reference.shape != z.shape:
        raise ValueError("Mismatched reference trajectory or mask")
    valid[0] = False
    i = np.flatnonzero(valid[1:] & valid[:-1])
    if not len(i):
        raise ValueError("No supported adjacent pairs")
    j = i + 1
    gt = np.linalg.inv(reference[i]) @ reference[j]
    rel = np.linalg.inv(z[i]) @ z[j]
    errors = _log(np.linalg.inv(gt) @ rel) * _SCALE
    norm = np.sum(errors**2)
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("Expected a finite, positive baseline error")
    inv = np.linalg.inv(rel)
    rot = inv[:, :3, :3]
    adj = np.zeros((len(i), 6, 6))
    adj[:, :3, :3] = rot
    adj[:, 3:, 3:] = rot
    adj[:, :3, 3:] = _hat(inv[:, :3, 3]) @ rot
    adj = adj * _SCALE[:, None] / _SCALE

    size = x.shape[1] * 6
    h = np.zeros((size, size))
    b = np.zeros(size)
    for start in range(0, len(i), 256):
        k = slice(start, start + 256)
        jac = (
            np.eye(6)[None, :, :, None] * x[j[k], None, None, :]
            - adj[k, :, :, None] * x[i[k], None, None, :]
        ).reshape(-1, size)
        h += jac.T @ jac
        b -= jac.T @ errors[k].ravel()
    return h / norm, b / norm


def fit(drives, mode="phase"):
    """Train on [(end_poses, operators, epochs_ns, reference_poses, valid_mask), ...].

    Use "motion" for 48 input features, "fixed" for the 60-feature
    training-mean control, or "phase" for all 60 scan-dependent features.
    """
    drives = list(drives)
    if not drives or mode not in ("motion", "fixed", "phase"):
        raise ValueError("Provide at least one drive and a valid feature mode")
    mean = np.vstack([d[1] for d in drives]).mean(axis=0) if mode == "fixed" else None
    stats = []
    for f, m, t, y, mask in drives:
        z, x = _features(f, m, t, mode, mean)
        stats.append(_statistics(z, x, y, mask))
    h, b = (sum(r[k] for r in stats) for k in (0, 1))
    h = h + np.eye(len(h)) * (1.0e-3 * np.trace(h) / len(h))
    weights = np.linalg.solve(h, b).reshape(6, -1)
    return mode, mean, weights


def predict(model, end_poses, operators, epochs_ns):
    """Apply one fitted control. No reference is used for prediction."""
    mode, mean, w = model
    z, x = _features(end_poses, operators, epochs_ns, mode, mean)
    return z @ _exp((x @ w.T) / _SCALE)

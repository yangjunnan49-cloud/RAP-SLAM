"""Estimate sweep-end poses by screw interpolation of corrected midpoints."""

import numpy as np

from .core import _exp, _log, correct


def endpoint(end_poses, operators, epochs_ns):
    """Return N sensor-to-world transforms at the original sweep-end times.

    Inputs follow correct(): N x 4 x 4 poses, N x 6 x 6 scan-phase
    operators, and N x 3 signed integer nanoseconds (first, middle, last).
    For each interior output i >= 2, the end must lie strictly between
    midpoints i and i+1. The first two poses pass through unchanged.
    The final pose uses a backward increment. At least four sweeps are needed.
    """
    f = np.asarray(end_poses, dtype=float)
    matrices = np.asarray(operators, dtype=float)
    times = np.asarray(epochs_ns)
    if times.dtype.kind != "i":
        raise ValueError("Expected signed integer sweep epochs in nanoseconds")
    times = times.astype(np.int64, copy=False)

    # Each source midpoint uses only the current and preceding sweeps.
    source = correct(f, matrices, times, mode="source")
    _, mid, end = times.T
    if np.any(end[2:-1] >= mid[3:]):
        raise ValueError("Each interpolated end must precede the next midpoint")
    # Form differences as integers before division, even for Unix timestamps.
    alpha = (end[2:-1] - mid[2:-1]) / (mid[3:] - mid[2:-1])
    left, right = source[2:-1], source[3:]
    twist = _log(np.linalg.solve(left, right))
    out = f.copy()
    out[2:-1] = left @ _exp(alpha[:, None] * twist)

    # At the last sweep, correct() transports the corrected midpoint by
    # the backward increment of the uncorrected midpoints. Four poses
    # reconstruct both motion priors needed for that final increment.
    tail = correct(f[-4:], matrices[-4:], times[-4:], mode="source", target="end")
    out[-1] = tail[-1]
    if not np.isfinite(out).all():
        raise ValueError("Non-finite sweep-end estimate")
    return out

# Input contract

Use a continuous, approximately periodic stream from a spinning LiDAR. Each exported pose maps the sensor frame to the world at the end of that sweep. The upstream estimator must have compensated motion using approximately the preceding sweep increment. A mid-sweep timestamp attached to an end pose can invalidate the result.

Install NumPy and SciPy with `python -m pip install -r scan_phase/requirements.txt`. For the two-stage voxel sampler and the optional ICP probe, install `kiss-icp==1.3.0` in the same environment. The legacy RAP pipeline has separate dependencies.

The [sweep-end interpolation estimator](ENDPOINT.md) needs explicit epochs. Run it with `--interpolate`. It writes the corrected `poses` and the matched baseline `time_only`. The two use the same timestamps and one future pose. The default command still uses the earlier two-branch correction.

## Packed NPZ

| Array | Shape | Meaning |
| --- | --- | --- |
| poses | (N, 4, 4) | Proper rigid transforms, at least four sweeps |
| epochs_ns | (N, 3) | Signed integer nanoseconds for first, target midpoint and last return |
| points | (P, 3) | Concatenated raw XYZ in meters, before deskew |
| offsets | (P,) | Per-return acquisition times in seconds relative to a fixed origin within each sweep |
| indptr | (N+1,) | Signed integer offsets into points, beginning at zero and ending at P |

Rows `indptr[i]:indptr[i+1]` contain sweep i. All points and times must be finite. Alternatively supply an array of `matrices` of shape (N, 6, 6) in place of points, offsets and indptr. If epochs are omitted, the correction assumes an exact midpoint. The probe requires epochs and raw sweeps.

```sh
python -m scan_phase recording.npz interpolated.npz --interpolate
python -m scan_phase recording.npz corrected.npz --target end
python -m scan_phase recording.npz midpoints.npz --target mid
python -m scan_phase.probe recording.npz responses.csv
```

Without `--interpolate`, trajectory commands save new poses, their control `time_pos`, the matrices and the target epoch. The probe exports response twists in meters and radians for two symmetric perturbations. It reads the whole NPZ into memory. For longer drives use `scan_phase.probe.response` with a callback that reads one sweep at a time. Existing output paths are refused.

## Python

```python
import numpy as np
from scan_phase import phase_matrix, correct

matrices = np.stack([phase_matrix(xyz, seconds) for xyz, seconds in sweeps])
mid = correct(end_poses, matrices, epochs_ns, target="mid")
end = correct(end_poses, matrices, epochs_ns, target="end")
control = correct(end_poses, matrices, epochs_ns, target="end", mode="time_pos")
```

By default the matrix uses raw returns strictly between 0 m and 100 m. Voxelization at 0.5 m and 1.5 m chooses spatial representatives. When coordinates repeat, the earliest array index supplies the time. Explicit `indices` bypass the range gate and voxel sampler. Time bounds always use the full supplied sweep. Reject missing point times and ill-conditioned geometry before processing. The CLI option `--all-points` is intended for quick checks. Its sampling differs from the reported measurements.

For each selected point p with phase s in [−0.5, 0.5], use the point Jacobian J = [I, −[p]×] with translation first. The implementation solves

```text
H = sum(J.T @ J)       K = sum(s * J.T @ J)
H A = -K               update = A @ (revised_twist - prior_twist)
```

The two correction branches use a backward estimate and a centered estimate of sweep motion. The default uses the three-point Lie-group position filter on the backward branch and takes rotation from the centered branch. The first two poses stay unchanged, even when requesting midpoints. The last sweep falls back to the backward estimate. Only the correction has one-sweep lookahead. An upstream graph optimizer may use the whole recording.

Use an unchanged reference convention when comparing outputs. For a raw sensor frame at another epoch, first determine whether the estimator exports starts, centers or ends. A continuous-time front end, an inertial deskew model, severe frame drops or a large graph update can violate this estimator's assumptions.

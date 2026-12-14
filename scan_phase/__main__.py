"""Apply the offline estimator to one NPZ file, retaining the original."""

import argparse
from pathlib import Path
import numpy as np
from .core import correct, phase_matrix
from .endpoint import endpoint


def load_arrays(path, all_points):
    with np.load(path, allow_pickle=False) as z:
        f = z["poses"]
        t = z["epochs_ns"] if "epochs_ns" in z else None
        if "matrices" in z:
            if all_points:
                raise ValueError("Supply raw sweeps when using --all-points")
            return f, t, z["matrices"]
        x, u, ptr = z["points"], z["offsets"], z["indptr"]
        if (
            ptr.dtype.kind != "i"
            or ptr.shape != (len(f) + 1,)
            or ptr[0] != 0
            or ptr[-1] != len(x)
            or len(x) != len(u)
            or np.any(np.diff(ptr) < 3)
        ):
            raise ValueError("Invalid packed sweep boundaries or time array")
        matrices = []
        for i, j in zip(ptr[:-1], ptr[1:]):
            idx = np.arange(j - i) if all_points else None
            matrices.append(phase_matrix(x[i:j], u[i:j], indices=idx))
        return f, t, np.stack(matrices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target", choices=["mid", "end"], default="end")
    parser.add_argument(
        "--all-points",
        action="store_true",
        help="Use every raw return, skipping voxel selection",
    )
    parser.add_argument(
        "--interpolate",
        action="store_true",
        help="Interpolate corrected midpoints at the original end timestamps",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    f, t, matrices = load_arrays(args.input, args.all_points)
    if args.interpolate:
        if args.target != "end" or t is None:
            parser.error("--interpolate needs --target end and epochs_ns")
        poses = endpoint(f, matrices, t)
        baseline = endpoint(f, np.zeros_like(matrices), t)
        fields = dict(poses=poses, time_only=baseline, matrices=matrices, target="end")
    else:
        poses = correct(f, matrices, t, target=args.target)
        control = correct(f, matrices, t, target=args.target, mode="time_pos")
        fields = dict(
            poses=poses, time_pos=control, matrices=matrices, target=args.target
        )
    if t is not None:
        fields["timestamps_ns"] = t[:, 1 if args.target == "mid" else 2]
    with args.output.open("xb") as handle:
        np.savez_compressed(handle, **fields)
    print(f"{len(f)} poses at sweep {args.target} written to {args.output}")


if __name__ == "__main__":
    main()

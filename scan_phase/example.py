"""A deterministic input fixture. It is not a trajectory accuracy benchmark."""

import argparse
from pathlib import Path
import numpy as np
from .core import _exp


def fixture(n=81, rays=512):
    # A nonuniform set of walls and a repeating vertical firing pattern.
    phase = np.linspace(0, 1, rays)
    theta = phase * 2 * np.pi
    sweep = np.arange(n)
    angle = theta[None, :] - 0.01 * sweep[:, None]
    radius = np.minimum(10 / np.maximum(abs(np.sin(angle)), 0.01), 22.0)
    x = np.stack(
        [
            radius * np.cos(angle),
            radius * np.sin(angle),
            np.broadcast_to(1.5 * np.sin(27 * theta), angle.shape),
        ],
        -1,
    )
    speed = 0.95 + 0.1 * np.sin(sweep / 8)
    yaw = 0.018 * np.sin(sweep / 5)
    velocity = np.zeros((n, 6))
    velocity[:, 0] = speed
    velocity[:, 5] = yaw
    poses = np.empty((n, 4, 4))
    poses[0] = np.eye(4)
    for i, step in enumerate(_exp(velocity[1:]), 1):
        poses[i] = poses[i - 1] @ step
    return dict(
        poses=poses,
        epochs_ns=(
            sweep[:, None] * 100_000_000 + np.array([0, 50_000_000, 100_000_000])
        ).astype(np.int64),
        points=x.reshape(-1, 3),
        offsets=np.tile(0.1 * phase, n),
        indptr=np.arange(n + 1, dtype=np.int64) * rays,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    output = p.parse_args().output
    with output.open("xb") as handle:
        np.savez_compressed(handle, **fixture())
    print(f"Wrote a synthetic input to {output}")

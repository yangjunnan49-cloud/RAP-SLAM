# Registration on short clips

[Clip selection](clips.csv) · [Scores](metrics.csv) · [Phase reductions](reductions.csv) · [CT-ICP](../continuous/protocol.md)

Each of the [five drives](../contest/README.md) contributes three 96-sweep clips. For a drive with N sweeps the first indices are floor((N − 96) q), with q equal to 1/6, 1/2 and 5/6. Every estimator starts at identity with zero motion. No pose, map or sensor state carries across resets. The same raw scans and point times enter all estimators.

## Estimators

Four small_gicp variants align the current sweep to the preceding sweep. Each uses its own previous increment for deskew and initialization. They keep points strictly between 2 and 90 m after deskew, sample at 0.6 m and use 15 neighbors. ICP, PLANE_ICP and GICP use a k-d tree. VGICP uses 1 m Gaussian voxels. The search radius is 5 m on the first transition and 1.5 m thereafter. Each runs on one thread for up to 24 iterations with 0.001 m and 0.0001 rad stopping thresholds.

KISS uses native KISS-ICP with a local map, 1 m mapping voxels and its own rejection and sampling. Its differences from the other four cannot be attributed to the registration objective alone.

## Reading the scores

Each export has Native (`raw`), Time (`control`) and Phase (`phase`) rows. The two corrections are applied offline. The primary window includes local indices 8 through 95. The startup check starts at 1. All pairs stay within one clip. The rows with site ALL and clip all pool squared errors before taking the root. Translation is in millimeters and rotation in degrees. Unconverged counts include startup. Finite outputs remain in the comparison. KISS-ICP does not supply this flag.

Percentage reductions equal 100 × (1 − Phase / baseline). A positive value favors Phase. The `both` flag compares pooled adjacent errors. The `clips_better` count compares them per clip. The `new10` column counts additional ten-step starts over 1 m.

At start 8, all four preceding-sweep estimators improved pooled adjacent translation under Phase versus Time, while rotation worsened. KISS-ICP improved both. These are local measurements from known routes.

# Sweep-end experiment

Run `python benchmarks/endpoints.py` from the repository root. Each line gives the percent reduction in adjacent translation RMSE and rotation RMSE, first for the training-free comparison, then for the supervised comparison. Negative values are regressions. All estimates refer to the same original sweep-end times. [Implementation](../scan_phase/ENDPOINT.md) · [Tabulated metrics](endpoints.csv)

![Sweep-end improvements over the same interpolation without point geometry](endpoints.png)

## Training-free comparison

- `native` is the upstream output at sweep end. Each method sees only that system's trajectory.
- `time` reconstructs midpoints using the previous end increment, then interpolates each pair of midpoints at the desired end time.
- `phase` updates each midpoint with the scan-phase matrix before applying the same interpolation. Both methods need the next pose.
- `delay` uses the previous scan's matrix. `block` drops the two off-diagonal blocks. These address different hypotheses. In Germany, delaying the matrix by one sweep has little effect, whereas removing cross-blocks increases translation error.

The [earlier experiment](README.md) uses a different output rule that combines filtered positions and centered rotations. Its temporal control and results are preserved separately. We adopted the new rule after inspecting stronger smoothing baselines on the development drives. The first four drives with sweep-end labels informed this design. Two CountryRoad recordings share a corridor.

We fixed the endpoint method before running InnerCity1, a separate 1.26 km urban drive on the same platform. Neither SLAM system accepted a loop there. The translation and rotation gains over the time control were about 26% and 24% on both systems. For VGICP, rotation improved by 23.09% but translation error increased by 1.93%. The paired interval for that translation change includes zero. The augmented runs computed the matrices and exported both trajectory variants. This added 11.7–16.1% to wall time across all three systems.

## Supervised comparison

The code in [residual.py](../scan_phase/residual.py) fits a residual on `time` at the output epoch. Each training item has five NumPy arrays. The reference poses use the same sensor-to-world convention as the inputs, and the valid mask is one Boolean per sweep.

```python
from scan_phase.residual import fit, predict

training = [(train_poses, train_matrices, train_epochs_ns, train_reference, valid)]
model = fit(training, mode="phase")
output = predict(model, test_poses, test_matrices, test_epochs_ns)
```

- `motion` uses only 48 temporal features from the exported poses. These include backward velocities, deviations from the prior and differences of successive end increments.
- `fixed` adds 12 features calculated with the mean scan-phase matrix of the training drives.
- `extended` uses the same 60 features with the current matrices. Select this variant with `mode="phase"`.

For each estimator use training run A from Suburb1 to evaluate either CountryRoad drive, both CountryRoad drives to evaluate Suburb1, and all three German development drives for Hong Kong and InnerCity1. The sequence being tested is never part of its own training set. In particular, training and testing on the two CountryRoad traversals separately would leak the corridor.

**Cross-platform caution.** Models fitted on German drives can yield many ten-step translation errors above 1 m on the Hong Kong recording. Inspect `bad10` in addition to relative gains. The calibration and navigation clock in Hong Kong are also less certain. The small angular change there is sensitive to the reference time.

## Reproduction boundaries

The three inputs are KISS-SLAM, Retro-SLAM and a test odometer using voxelized GICP. The two SLAM systems share the KISS-ICP front end. The odometer changes the matching objective and map but retains a previous-increment deskew model. A and B are separate executions on the same observations. Metrics use common valid indices, with index 0 left out. The plots show run A with paired 95% intervals from 5,000 resamples of blocks of 50 sweep starts. These intervals describe within-drive variation.

`ate_m` uses rigid alignment without scale. `drift100_pct` uses the first endpoint reaching 100 m of reference travel and divides by the actual distance. `rpe_m` and `rpe_deg` are adjacent relative pose RMSEs. `t10_m` spans ten consecutive intervals. A masked frame breaks a segment. The CSV files are aggregate measurements, sufficient to reproduce the reported ratios. They do not contain raw sensor recordings, trajectory references, or trained weights.

The [Odyssey](https://odyssey.uni-goettingen.de/) drives use an Ouster OS1-128. The [UrbanV2X](https://huggingface.co/datasets/polyutaslab/UrbanV2X) recording is `hkstp_l_01`. The Toronto interval in the earlier midpoint and perturbation experiments has no independent sweep-end reference in this protocol.

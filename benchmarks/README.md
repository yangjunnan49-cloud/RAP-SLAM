# Earlier two-branch experiment

For the current sweep-end interpolation method, see the [endpoint study](ENDPOINTS.md). This page preserves the original two-branch estimates and perturbation probes.

The tables contain aggregate errors for two recorded runs of each system. Each row compares estimates to observations at a specified time. Consecutive errors are correlated. A rerun of the same input is useful for assessing repeatability and does not add another route.

Run `python benchmarks/report.py` from the repository root to regenerate the main percentage comparisons. The script uses the two CSVs directly.

## Registration response

![Measured and predicted coupled pose changes](response.png)

[perturbations.csv](perturbations.csv) contains 353 positions sampled every 80 sweeps starting at index 40. For each position we inserted the six preceding sweeps into a new local KISS-ICP map using the exported KISS-SLAM trajectory from run A. We changed one component of the logarithm of the deskew transform by equal and opposite amounts, kept a common midpoint initialization, voxelized again and ran ICP for both signs. The measurement is half the log of the relative transform between the two resulting midpoint estimates.

- `yaw_to_xyz` uses ±0.5° of yaw and measures the 3D position response in millimeters.
- `x_to_rot` uses ±0.10 m along the sensor x axis and measures the rotation-vector response in degrees.
- `phase` uses the current matrix. `lagged` uses the preceding one. `frozen` averages the first 100, including one early probe. `lever` keeps just the phase-weighted first moment for the yaw input. `reversed` negates the matrix.
- `error` is the RMS of the vector prediction residuals. `observed` is the RMS magnitude of the measured response. Their ratio equals one for a zero predictor. `cos` pools the vector components within a route.

The scatter plots show two components. The table uses all three components of each output. The circled Hong Kong example accounts for 92% of the rotational residual energy on that drive, mostly in roll and pitch. The probe measures the response of a matched cloud. It makes no use of a reference trajectory.

## Exported trajectories

![Relative changes under matched time reconstruction](transfer.png)

[trajectories.csv](trajectories.csv) reports trajectory measurements. The inputs were the January drive from [Boreas](https://www.boreas.utias.utoronto.ca/), three [Odyssey](https://odyssey.uni-goettingen.de/) drives in Germany and [UrbanV2X](https://polyu-taslab.github.io/UrbanV2X/download/) in Hong Kong. The two CountryRoad drives follow the same road. The Canadian and German trajectories were known during development. Hong Kong was evaluated after the estimator was fixed. Both SLAM systems use KISS-ICP. Their agreement alone does not show transfer across different motion compensation mechanisms.

| Table name | Pose readout |
| --- | --- |
| native | Original sweep end |
| interpolated | Constant-twist interpolation between exported ends |
| raw | Reconstruct the midpoint from the preceding motion prior |
| raw_pos | Same reconstruction, with the three-sweep position filter |
| raw_smooth | Same reconstruction, filtering all pose components |
| smooth | Filter the original sweep ends directly |
| split | Filter positions after one-sided correction and use centered motion for orientation |
| motion, rich | Learned controls with 36 motion features or 42 motion and geometry features |

The regional regression controls use German training data for Toronto, Canadian training data for Germany, and both for Hong Kong. Their trained parameters and upstream maps are outside this package. End comparisons transport midpoint estimates back to the end using a shared velocity from the uncorrected midpoint series. Toronto supplies a midpoint reference only.

We exclude initialization and use continuous runs of valid reference poses. Adjacent and ten-step errors compare relative transforms. Translation is the norm of the relative translation difference in meters and rotation is the geodesic angle in degrees. Each is aggregated by root mean square. `bad10` counts ten-step position errors above one meter. ATE uses one rigid alignment without scale. For each starting index, drift uses the first valid endpoint at least 100 m away along the reference path, divides the translation error by the actual path length and averages the percentages. Raw navigation, scans and maps remain with their respective data providers.

Hong Kong has uncertainty in time offset and reference origin. The rotation error increases there at the midpoint. Even at the end, the small angular improvement relative to the matched control has a paired block interval containing zero. The 95% intervals in the figure describe 5,000 resamples of 50-sweep blocks within each drive. They do not quantify uncertainty across regions.

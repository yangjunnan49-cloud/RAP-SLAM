# Full-drive estimates

[Absolute metrics](metrics.csv) · [All ordered comparisons](ratios.csv) · [Ratios against Time](vs_time.csv) · [Fit times](fit_times.csv)

The five recordings are Odyssey CountryRoad1 (`COUNTRY`), CountryRoad2 (`RETURN`), Suburb1 (`SUB`), InnerCity1 (`CITY`) and UrbanV2X hkstp_l_01 (`HK`). Run A uses the original KISS-SLAM (`official`), Retro-SLAM (`retro`) and VGICP odometry (`vgicp`) outputs. All corrections use at most one future sweep. Upstream graph optimization may already use later observations.

## Methods

| Group | Method labels | What changes |
| --- | --- | --- |
| Pose export | Native, End binomial | Unchanged output or three-pose smoothing |
| Motion only | SmoothX, Time, Hermite | Midpoint smoothing, screw interpolation or cubic interpolation |
| Local fitting | Gaussian, SG2, CA | Six-point local line, five-point quadratic or eight-point constant-acceleration model |
| Scan geometry | Phase | Adjust each midpoint before screw interpolation |
| Fitted controls | CA-fit, Motion48, RF96, MLP | Fit CA's noise ratio, a 48-feature motion residual, a random-feature ridge model or a neural residual |
| Fitted extensions | Fixed60, Extended | Add 12 training-mean or scan-specific geometry features to Motion48 |
| Post hoc checks | Motion48R, FixedRF, PhaseRF | Match RF96's ridge penalty or add 12 fixed or scan-specific features to RF96 |

The [Time ratios](vs_time.csv) link each label to its CSV key. RF96 uses the key `nonlinear`. Each supervised fit uses other drives from the same estimator. Both CountryRoad traversals are held out together and trained on Suburb1. Suburb1 uses both traversals. HK and CITY use all three German development drives. Fit times measure in-memory training in seconds on an Apple M3 Pro with a two-thread library limit. They exclude ingestion and inference.

## Scoring

Exclude pose zero. A masked pose breaks an interval. Translation is in meters and geodesic rotation in degrees. Adjacent (`rpe`) and ten-step (`t10`) scores are RMSE. `bad10` counts ten-step translation errors above 1 m and `max10_m` gives the maximum over all ten-step errors. ATE uses rigid alignment without scaling. Drift is the mean percent translation error at the first crossing of 100 m, divided by actual reference distance.

In the comparison tables, divide each method by the baseline within the same drive and estimator. Ratios below one favor the method. Aggregates use an equal-weight geometric mean. The strict pass flag requires lower adjacent translation and rotation RMSE, at least one by 5%, no increase above 2% in ten-step translation, ATE or 100 m drift, and zero new ten-step errors above 1 m. Starts can overlap.

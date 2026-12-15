# Sweep-end correction on five LiDAR drives

**Time** reconstructs mid-sweep poses from the preceding motion estimate and interpolates between them at each sweep end. **Phase** adds a correction from the geometry and firing times of that sweep before the same interpolation. Both use one future sweep and leave the upstream map unchanged.

The primary measurement is the error in **relative motion between consecutive sweep ends**, compared with navigation poses. Phase reduced both translation and rotation RMSE in 11 of 15 drive–estimator combinations. The overall ratio for aligned absolute trajectory error was 0.99999, so the observed gain was local.

## Full drives

[Phase versus Time](contest/vs_time.csv), run A. Each ratio is the geometric mean of the three estimators’ error ratios on that drive. Values below 1 favor Phase.

| Drive | Translation ratio | Rotation ratio | Both lower |
| --- | ---: | ---: | ---: |
| CountryRoad1 | 0.894 | 0.843 | 3/3 |
| CountryRoad2 | 0.901 | 0.833 | 3/3 |
| Suburb1 | 0.887 | 0.733 | 3/3 |
| Hong Kong | 0.817 | 1.007 | 0/3 |
| InnerCity1 | 0.821 | 0.760 | 2/3 |

Rotation error rose slightly on all three Hong Kong runs. On InnerCity1 the VGICP odometer's translation error increased by 1.93%. InnerCity1 was held out when choosing Phase. The expanded comparison is retrospective. KISS-SLAM and Retro-SLAM share a front end, and the CountryRoad drives share a corridor.

## Explore the measurements

| Question | Methods and data |
| --- | --- |
| How do 18 trajectory corrections compare? | [Method guide](contest/README.md) · [Absolute scores](contest/metrics.csv) · [Pairwise ratios](contest/ratios.csv) |
| How far does a relative pose error move a return? | [Point placement](cloud/README.md) · [Drive totals](routes/drives.csv) · [Chronological blocks](routes/blocks.csv) |
| What changes across registration engines? | [15 reset clips](registration/protocol.md) · [Scores](registration/metrics.csv) · [Reductions](registration/reductions.csv) |
| Do nearby surfaces agree without navigation labels? | [Surface protocol](surface/protocol.md) · [Residuals](surface/pooled.csv) · [Gains](surface/gains.csv) |
| How does native CT-ICP compare? | [Continuous-time protocol](continuous/protocol.md) · [Scores](continuous/metrics.csv) · [Sensitivity to startup](start/README.md) |

The short clips reset odometry every 96 sweeps. Their scores describe local behavior and cannot establish a full-drive SLAM ranking.

## Verify the tables

From this directory, run `python3 verify.py` with Python 3.10 or newer. It uses only the standard library. The [checker](verify.py) validates the [manifest](manifest.csv), row counts, ratios, pooled errors and win counts. Checksums use LF line endings.

The 20 CSV data tables contain 15,479 rows, including overlapping summaries. Recomputing raw measurements requires the original observations and poses. This directory distributes aggregate measurements only.

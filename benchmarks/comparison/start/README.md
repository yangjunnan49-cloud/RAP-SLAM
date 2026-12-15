# Sensitivity to the first scored sweep

The comparison varies only which sweep indices are scored. The same 15 clips, each containing 96 consecutive sweeps, are used at every start. The four trajectories for each clip retain their original initializations. This post hoc grid follows the original evaluations at starts 8 and 1. Its 41 nested windows are highly dependent.

## Redrawing the curves

Read the 164 rows of [PLOT.csv](PLOT.csv). Group by engine and arm, then sort each series by numeric start (0 through 40). CT-ICP/raw is native CT-ICP. KISS/raw, KISS/control and KISS/phase are native KISS-ICP, Time and Phase, respectively. The four metric columns give adjacent and ten-step translation RMSE in millimeters and geodesic rotation RMSE in degrees. Lower values are better.

For start s, evaluate local indices s through 95 inclusive. Each pair must be fully inside the same clip. There are 95 − s adjacent pairs and 86 − s ten-step pairs per clip. Pool squared errors over pairs before taking the square root. The bad10 field counts ten-step translation errors strictly greater than 1 m. At start 20 the pooled support contains 1,125 adjacent and 990 ten-step pairs. Excluding the first 20 sweeps removes the initialization interval of the CT-ICP driving preset from scoring. It cannot remove its influence on subsequent states.

## Recovering individual comparisons

- [METRICS.csv](METRICS.csv) has 3,444 rows keyed by start, site, clip, engine and arm. Clips 0, 1 and 2 are the three fixed resets on each drive. A clip value of all pools those three clips. Site ALL and clip all pool the full set of 15. These 164 pooled rows are identical to [PLOT.csv](PLOT.csv). Filter the start column to 20 for the 84 rows of the post-initialization comparison.
- [WINS.csv](WINS.csv) has 246 rows. **All four metric columns in this file are counts.** The column names identify the metric compared. Each entry counts units with strictly lower error for KISS-ICP plus Phase than for the listed comparator. Scale site scores five pooled drives, and scale clip scores 15 individual clips. `both_adjacent` counts units winning on both adjacent errors. `all_four` requires four strict wins on the same unit. Ties do not count as wins.
- The [checker](../verify.py) reproduces all win counts from the metric rows, checks every pooled score, and matches the 168 rows at starts 1 and 8 to the registration and continuous-time tables.

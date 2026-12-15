# Local surface agreement

[Support counts](support.csv) · [Pair scores](pairs.csv) · [Pooled scores](pooled.csv) · [Paired gains](gains.csv)

This check uses the [same 15 clips](../registration/protocol.md) without navigation labels or external alignment. It reuses odometry scans and is insensitive to some tangential errors. It measures self-consistency on low, nearly horizontal surfaces.

## Common queries

Use both directions of adjacent pairs starting at local indices 8, 16, …, 88. Select raw points with horizontal range strictly between 3 and 20 m and height strictly between −2.8 and −1.1 m. Divide the horizontal plane into 2 m cells. For cells with at least 15 returns choose up to 48 evenly spaced returns by original index, including both endpoints.

Compute a centroid and a covariance normalized by sample count. Retain patches with RMS normal scatter at most 35 mm, second principal spread at least 70 mm and a normal within 15° of vertical in either direction. The raw return closest to the centroid in 3D is the query.

## Replay and scoring

Normalize return times over each whole scan. At phase a in sweep j, place the return with the end pose multiplied by `Exp((a − 1) Log(D))`. Prior uses the native pose and preceding motion increment D. Native, Time and Phase use the current increment of their respective trajectories. Express the two sweeps in the earlier end frame. Refit the target planes to the same compensated samples.

Select the closest target centroid horizontally in each replay. Require a match within 1.5 m under every combination of five engines and four replays. This retains 33,098 of 35,162 eligible source queries on 165 pairs. Vertical error plays no role in selection.

Pool absolute point-to-plane distances in both directions and cap at 500 mm for the median and 95th percentile. The tables record uncapped exceedance counts separately. The pooled quantiles weight individual queries. The win counts instead compare pair medians, and `pair_median_gain_mm` gives the median baseline-minus-Phase difference across pairs.

# Displacement of a shared spatial query

[All estimates](placement.csv) · [Paired comparisons](comparisons.csv) · [Retro-SLAM by drive](../routes/drives.csv) · [Blocks of 50 starts](../routes/blocks.csv)

Two relative transforms place the same raw return from the later sweep in the preceding sensor frame. One comes from the estimated trajectory and one from navigation. The distance between these placements measures propagation of transform error. It does not measure alignment between clouds.

For each adjacent pair, average squared displacements of all finite returns from 3 through 50 m. Average the resulting mean squares equally over pairs and take the square root. The tables give RMS and the 95th percentile of per-pair RMS in millimeters. The threshold is 100 mm. In paired comparisons, `better` counts lower errors, `below` counts crossings from above the threshold to at most 100 mm, and `above` counts the reverse.

For Retro-SLAM run A, 488 of 535 blocks improved. The five drives include 26,619 adjacent pairs and 4,337,076,519 query points. Each drive's final partial block is included. Block indices are inclusive pair starts. Weight squared block RMS by pair counts (`n`) to recover drive RMS. A positive `gain_pct` means lower RMS under Phase.

# Two ways to inspect a sweep

## Recorded sweeps

[Download the viewer](https://github.com/yangjunnan49-cloud/RAP-SLAM/raw/refs/heads/main/demo/compare.html) or open [compare.html](compare.html) after cloning. The single file works offline. English and Chinese are available. On a phone, tap the two-pane icon for stacked views.

[![Point displacement on sweep 619, InnerCity1](compare.png)](compare.html)

Drag the divider across the street. Each side shows the same returns colored by **point displacement**. A return is placed using the estimated relative pose, then placed again using the navigation reference. Color encodes the distance between those positions. The image saturates at 15 cm. The RMS numbers use every eligible return at 3–50 m, including those outside the crop, with no saturation.

- Select **Time** and **Phase** to isolate the geometric update. Both interpolate with one future pose. Each method sees the same Retro-SLAM run A export. CA is a constant-acceleration filter. RF96 and PhaseRF are fitted corrections. [Methods](../benchmarks/comparison/contest/)
- Drag a cloud to rotate it. Scroll or use the zoom controls. Double-click to reset. Use the arrow keys to switch pairs or to move the focused divider.
- The thumbnails show the later sweep index. These eight pairs were selected after scoring. Suburb1 at 2660 retains a large displacement. On InnerCity1 at 1631, Time outperforms Phase. [Full-drive scores](../benchmarks/comparison/cloud/)

The opening street in the [project overview](../README.md) uses a different measure. It compares median heights on a fixed patch in sweeps 619 and 620. The first viewer scene ends one sweep earlier, at 619. The 25-sweep context and low-return selection in the opening illustration use navigation. The gap on that patch cannot establish map accuracy.

### Display format

Each scan stores a spatial sample of up to 42,000 points. Display coordinates use 11, 11 and 10 bits per axis. For each method the viewer evaluates the squared displacement using the symmetric matrix formed by multiplying the relative-transform difference by its transpose in the order DᵀD. The recorded RMS uses the full unquantized support. The viewer carries no global reference trajectory.

## Data sources

The display points in [compare.html](compare.html), [its preview](compare.png), [the opening illustration](teaser.png) and [the pipeline](pipeline.png) are adapted from **Odyssey** by Aaron Kurda, Simon Steuernagel, Lukas Jung and Marcus Baum. [Dataset and license notice](https://odyssey.uni-goettingen.de/download/) · [IJRR 2026](https://doi.org/10.1177/02783649261495584) · [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)

We used InnerCity1, Suburb1, CountryRoad1 and CountryRoad2. We selected, cropped, subsampled, quantized, projected and colored the returns for comparison. The data license applies to the Odyssey material. The simulation below constructs its own scene.

The pipeline in [Figure 2 of the paper](../paper/Scan-Phase-Correction-v3.pdf) shows CountryRoad1 sweep 3471 with schematic pose icons. For the replay, we used navigation to identify road patches and selected one with a large improvement on Retro-SLAM run A. Both methods use the same 188 low returns from sweep 3470 and 174 from sweep 3471. The labels show the absolute difference between their median heights. Figure 8 includes a case where the correction increases the gap.

## Simulation

Open [index.html](index.html) locally in a modern browser. The page is self-contained and works offline. You can also view the [desktop preview](desktop.png) and [mobile preview](mobile.png).

**This simulation uses known motion and exact point matches.** The errors describe a single synthetic sweep. Real trajectories require a motion estimate from neighboring poses.

### Try it

1. Start with **Turning**. Compare the fitted and corrected midpoint errors. Switch from **6 × 6 matrix** to **Mean phase** to remove point geometry while keeping the same motion and matches.
2. Change **First ray azimuth** with **Color by phase** on. The timing of returns shifts around the street. **Steady** matches the previous motion and should yield zero error.
3. Drag to rotate, pinch or scroll to zoom, or switch to **Plan**. When the scene has keyboard focus, use the arrow keys, plus, minus or Home. Play or scrub to move the sensor and azimuth pointer. The cloud and errors always cover the entire sweep.
4. Open **Model and assumptions** to inspect the horizontal offsets, select a response matrix entry, or download the current calculation as JSON.

### What is measured

The sensor fires 40 beams at 720 equally spaced instants over 100 ms, including both endpoints. Returns are the nearest intersections with stationary geometry within 27 m horizontal range. Each retained point has equal weight. Braking represents a drop in speed between revolutions. Each revolution has constant body twist.

Let `p` denote a raw return and `s` its normalized firing phase in [−0.5, 0.5]. With twists in meters and radians per sweep, the ideal hit is `Exp(s ξ) p`. Deskew instead uses the previous motion `Exp(s ξ₀) p`. A unit-quaternion least-squares fit maps these deskewed positions to the ideal hits using exact matches. Its transform `E` measures the rigid bias relative to the true midpoint pose, which is the identity.

The page forms `J = [I, −[p]×]` from each raw point, accumulates `H = Σ JᵀJ` and `G = Σ s JᵀJ`, and solves `H A = −G`. The corrected pose is `E Exp(A (ξ − ξ₀))`. The mean-phase control uses `A = −mean(s) I`. The midpoint comparison reports the norm of the 3D translation and the rotation angle. The small plot shows only the horizontal translation.

A trajectory application infers motion from nearby poses. Here the true motion is supplied directly. The simulation omits voxel selection, measurement noise, correspondence search, the trajectory readout and temporal smoothing. A rigid pose correction cannot remove all within-scan distortion.

### Quick numerical check

Press **Reset** to set the first ray to 25°. The following values are rounded outputs of the simulation.

| Motion | Speed | Yaw rate | Operator | Fitted position error | Corrected position error | Corrected angle |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Steady | 10 m/s | 0°/s | Matrix | 0.00 mm | 0.00 mm | 0.000° |
| Braking | 4 m/s | 0°/s | Matrix | 41.65 mm | 0.54 mm | 0.003° |
| Turning | 7 m/s | 25°/s | Matrix | 89.33 mm | 0.81 mm | 0.018° |
| Turning | 7 m/s | 25°/s | Mean phase | 89.33 mm | 62.09 mm | 0.076° |

The exported `H`, `G`, `A`, motion and pose fields allow direct checks. In matrix mode, verify that `H A + G` is zero to numerical precision. Both modes must satisfy `correction_twist = A (motion − prior)`. Each pose consists of a rotation `R` and a translation `t` in meters.

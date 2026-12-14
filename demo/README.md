# Scan-phase correction

Open [index.html](index.html) locally in a modern browser. The page is self-contained and works offline. You can also view the [desktop preview](desktop.png) and [mobile preview](mobile.png).

**This is an oracle simulation.** It isolates the geometry of one rotation using known motion and exact point correspondences. The results describe this synthetic street only. They do not measure SLAM performance on real data.

## Try it

1. Choose **Steady**. A 10 m/s straight sweep matches the motion assumed during deskew. Both pose errors should vanish.
2. Choose **Braking** or **Turning**. Compare **6 × 6 matrix** with **Mean phase**. Both use the same returns, motion and rigid fit.
3. Change **First ray azimuth** while holding motion fixed. Select **Color by phase** to see where early and late hits fall. Rotating the start of the sweep changes which echoes are associated with each time.
4. Drag to orbit, pinch or use the zoom buttons. With the plot focused, use the arrow keys, plus, minus or Home. Play or scrub to inspect the moving sensor. The point cloud contains true simulated hits from the full sweep. The orange pointer illustrates azimuth.
5. Select a matrix entry to see its value and units. Expand **Model and assumptions** to download the numerical example as JSON.

## What is measured

The sensor fires 40 beams at 720 equally spaced instants over 100 ms, including both endpoints. Returns are the nearest intersections with stationary geometry within 27 m horizontal range. Each retained point has equal weight. Braking represents a drop in speed between revolutions. Each revolution has constant body twist.

Let `p` denote a raw return and `s` its normalized firing phase in [−0.5, 0.5]. With twists in meters and radians per sweep, the ideal hit is `Exp(s ξ) p`. Deskew instead uses the previous motion `Exp(s ξ₀) p`. A unit-quaternion least-squares fit maps these deskewed positions to the ideal hits using exact matches. Its transform `E` measures the rigid bias relative to the true midpoint pose, which is the identity.

The page forms `J = [I, −[p]×]` from each raw point, accumulates `H = Σ JᵀJ` and `G = Σ s JᵀJ`, and solves `H A = −G`. The corrected pose is `E Exp(A (ξ − ξ₀))`. The mean-phase control uses `A = −mean(s) I`. The table reports the norm of the 3D translation and the rotation angle. The small plot shows only the horizontal translation.

A trajectory application infers motion from nearby poses. Here the true motion is supplied directly. The simulation omits voxel selection, measurement noise, correspondence search, the trajectory readout and temporal smoothing. A rigid pose correction cannot remove all within-scan distortion.

## Quick numerical check

Press **Reset** to set the first ray to 25°. The following values are rounded outputs of the simulation.

| Motion | Speed | Yaw rate | Operator | Fitted position error | Corrected position error | Corrected angle |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Steady | 10 m/s | 0°/s | Matrix | 0.00 mm | 0.00 mm | 0.000° |
| Braking | 4 m/s | 0°/s | Matrix | 41.65 mm | 0.54 mm | 0.003° |
| Turning | 7 m/s | 25°/s | Matrix | 89.33 mm | 0.81 mm | 0.018° |
| Turning | 7 m/s | 25°/s | Mean phase | 89.33 mm | 62.09 mm | 0.076° |

The exported `H`, `G`, `A`, motion and pose fields allow direct checks. In matrix mode, verify that `H A + G` is zero to numerical precision. Both modes must satisfy `correction_twist = A (motion − prior)`. Each pose consists of a rotation `R` and a translation `t` in meters.

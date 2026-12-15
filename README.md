# RAP-SLAM

Offline LiDAR registration, mapping and scan-phase correction.

**Paper** · [Scan-Phase Correction for Exported LiDAR Trajectories](paper/Scan-Phase-Correction-v3.pdf) (v3 draft, PDF)

[**Compare recorded sweeps**](https://github.com/yangjunnan49-cloud/RAP-SLAM/raw/refs/heads/main/demo/compare.html) · [Simulate a turn](https://github.com/yangjunnan49-cloud/RAP-SLAM/raw/refs/heads/main/demo/index.html) · [Measurements](benchmarks/comparison/) · [Python guide](scan_phase/) · [原版 RAP 使用说明](README_legacy.md)

[![A measured street corner with four cross-sections through two successive LiDAR sweeps](demo/teaser.png)](demo/README.md)

*One patch of pavement, two sweeps.* The median height gap is 4.6 cm with the original motion prior and 20.5 cm when replaying the exported end poses with the current increment. Interpolating reconstructed midpoints gives 7.1 cm. Adding scan geometry brings it to 0.6 cm. This selected section uses the same 87 and 88 low returns from Odyssey InnerCity1, sweeps 619 and 620. Navigation locates the patch and places the surrounding street for context. [Source and selection](demo/README.md#recorded-sweeps)

## Try it

Save either HTML file and open it in a browser. Both work offline, with no server or model weights. After cloning, open [demo/compare.html](demo/compare.html) or [demo/index.html](demo/index.html).

| [Recorded sweeps](demo/README.md#recorded-sweeps) | [Synthetic street](demo/README.md#simulation) |
| :--- | :--- |
| [![A sliding comparison of point displacement on InnerCity1](demo/compare.png)](demo/compare.html) | [![Interactive single-sweep rigid fit under known motion](demo/desktop.png)](demo/index.html) |
| Slide across the same returns, rotate the scene, or compare six pose estimates side by side. | Change the turn rate or first ray to see how deskew affects the fitted pose. |

## Correct an exported trajectory

A spinning sensor sees opposite sides of a street at different times. When motion compensation is slightly wrong, rigid registration can absorb part of the distortion by shifting the fitted pose. The correction estimates that shift from the timing and geometry of one sweep.

[![Timed LiDAR returns and exported poses determine the midpoint correction and the interpolated sweep-end pose](demo/pipeline.png)](paper/Scan-Phase-Correction-v3.pdf)

*Figure 2 from the paper.* On a selected patch of CountryRoad1, the median height gap between two sweeps drops from 124.0 mm with interpolation alone to 1.2 mm with scan-phase correction. [How the patch was selected](demo/README.md#data-sources)

The estimator takes raw sweeps with per-return times and an exported trajectory. It assumes that deskew used the previous sweep increment. Each corrected end pose needs the next sweep and its pose. The map and loop closures stay unchanged. The [original RAP registration and pose graph](README_legacy.md) can be used separately.

Run the small synthetic example from the repository root with Python 3.10 or later.

~~~sh
python -m pip install -r scan_phase/requirements.txt
python -m scan_phase.example sample.npz
python -m scan_phase sample.npz corrected.npz --all-points --interpolate
python -m unittest discover -s tests -v
~~~

See the [recording guide](scan_phase/README.md) for timestamps, pose conventions, voxel sampling and a probe that repeats registration.

## What changes on real drives?

**Time** interpolates reconstructed midpoints. **Phase** uses the same interpolation and adds scan geometry. Across five drives and three upstream estimators, Phase reduces both adjacent translation and rotation RMSE in 11 of 15 comparisons. Absolute trajectory error changes little. Angular error rises slightly on the Hong Kong drive.

| Measurement | Time | Phase |
| --- | ---: | ---: |
| Point displacement on Retro-SLAM run A, 26,619 pairs | 26.35 mm | 22.99 mm |
| Adjacent translation on 15 reset KISS-ICP clips | 18.76 mm | 13.93 mm |
| Adjacent rotation on those clips | 0.0852° | 0.0842° |

The clip comparison scores indices 8–95. Native CT-ICP gives 18.15 mm and 0.1210° on that window. Including startup reverses the translation ranking. [Per-clip scores and startup analysis](benchmarks/comparison/start/README.md)

![Adjacent errors relative to CT-ICP for each clip and as the first scored sweep changes](benchmarks/ct-comparison.png)

The [comparison tables](benchmarks/comparison/) cover 18 trajectory estimators, five registration front ends, native CT-ICP and a surface check without navigation. The [endpoint study](benchmarks/ENDPOINTS.md) reports both runs and the held-out drive. The [earlier analysis](benchmarks/README.md) includes controlled deskew perturbations at 353 locations.

~~~sh
python benchmarks/endpoints.py
python benchmarks/comparison/verify.py
~~~

## Data and references

The display samples, street views and pipeline illustration use [Odyssey](https://odyssey.uni-goettingen.de/download/), by Aaron Kurda, Simon Steuernagel, Lukas Jung and Marcus Baum, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We cropped, subsampled, transformed and colored the data. [Attribution and modifications](demo/README.md#data-sources) · [Odyssey paper](https://doi.org/10.1177/02783649261495584)

The Hong Kong results use [UrbanV2X](https://polyu-taslab.github.io/UrbanV2X/download/) by PolyU TAS Lab, [Qin et al.](https://doi.org/10.1109/ITSC60802.2025.11423762). The public viewer contains Odyssey scenes only.

The experiments build on [KISS-ICP](https://github.com/PRBonn/kiss-icp), [KISS-SLAM](https://github.com/PRBonn/kiss-slam), [Retro-SLAM](https://arxiv.org/abs/2607.13516), [small_gicp](https://github.com/koide3/small_gicp) and [CT-ICP](https://github.com/jedeschaud/ct_icp). [VICET](https://arxiv.org/abs/2308.13694) describes the related coupling between pose and within-sweep motion.

# RAP-SLAM

**Offline LiDAR mapping and trajectory estimation.** This repository contains the original RAP registration and pose-graph pipeline, plus a standalone experiment on correcting motion errors in exported trajectories.

[Interactive demo](#try-the-demo) · [Python interface](scan_phase/README.md) · [Measurements](benchmarks/ENDPOINTS.md) · [原版 RAP 管线与运行说明](README_legacy.md)

## What moves when deskew changes?

A spinning LiDAR sees one side of a street before the other. If the vehicle turns more sharply than the deskew model predicts, the registration can absorb part of the error as a **position shift**. Where the early and late returns land matters as much as when they were acquired.

[![Interactive experiment showing a simulated street, deskew error and the matrix that maps motion changes to a rigid correction](demo/desktop.png)](demo/README.md)

### Try the demo

Download [the single HTML file](https://raw.githubusercontent.com/yangjunnan49-cloud/RAP-SLAM/main/demo/index.html) and open it locally, or run `open demo/index.html` on macOS after cloning. If the browser displays source, save the file as `index.html`. No server, model weights or dataset needed.

Choose **Turning**, change the first ray azimuth, then toggle **6 × 6 matrix** and **Mean phase**. Both fits see exactly the same returns. The simulation supplies the true motion and exact correspondences so the effect of the observation geometry can be inspected in isolation. [Model, numerical checks and mobile preview](demo/README.md)

### Run the trajectory code

Use Python 3.10 or later. In the repository root, run the following commands in a fresh environment.

```sh
python -m pip install -r scan_phase/requirements.txt
python -m scan_phase.example sample.npz
python -m scan_phase sample.npz corrected.npz --all-points --interpolate
python -m unittest discover -s tests -v
python benchmarks/endpoints.py
```

The small example checks the file interface on deterministic synthetic data. The [recording guide](scan_phase/README.md) describes the two-stage voxel sampler, the exact array format and the optional re-registration probe.

### What the measurements show

We changed the deskew motion in opposite directions at 353 locations and ran point-to-map registration again for both signs. The response of the fitted pose is measurable without labeling the vehicle trajectory. The figure compares that response with the change predicted from a single raw sweep.

![Comparison with fresh ICP solutions under controlled perturbations at 353 locations](benchmarks/response.png)

For the sweep-end experiment, both estimators recover the same intermediate poses and use the same interpolation. The only change is the scan-dependent update before interpolation. On Retro-SLAM run A the adjacent errors are

| Drive | Translation (mm) | Rotation (degrees) |
| --- | ---: | ---: |
| CountryRoad1 | 15.30 → 13.07 | 0.0401 → 0.0325 |
| CountryRoad2 | 17.05 → 14.73 | 0.0409 → 0.0326 |
| Suburb1 | 17.66 → 14.86 | 0.0656 → 0.0485 |
| Hong Kong | 28.61 → 21.23 | 0.1557 → 0.1568 |
| InnerCity1 | 13.29 → 9.79 | 0.0521 → 0.0393 |

InnerCity1 was evaluated after the method was frozen. The two SLAM systems share a front end and accepted no loops on this route. A separate VGICP odometer reduced rotation error there but increased translation error by 1.93%.

The angular error increases slightly in Hong Kong. Absolute trajectory error changes little. The [endpoint study](benchmarks/ENDPOINTS.md) includes both repetitions, a third registration engine, controls fitted on disjoint drives and the cases where transfer failed. The [earlier two-branch estimator](benchmarks/README.md) is still available without `--interpolate`.

### Where this fits

| Component | Role |
| --- | --- |
| [scan_phase](scan_phase/) | Reads raw returns, their timestamps and exported end poses. Writes a corrected trajectory without rebuilding the upstream map. |
| [demo](demo/) | Self-contained browser experiment with adjustable scan timing and motion. |
| [rap_slam](rap_slam/) | Original offline pipeline with keyframes, place recognition, RAP registration and graph optimization. |
| [scripts](scripts/) and [ros2](ros2/) | Original tools and integration code. See the [archived project guide](README_legacy.md) for their environment and data layout. |

The correction assumes the previous scan increment was used for motion compensation. Its local calculation needs one future pose. A graph-optimized input can already depend on the full drive. The correction changes the pose readout only. It is independent of the RAP model and does not update loop closures.

The experiments build on [KISS-ICP](https://github.com/PRBonn/kiss-icp), [KISS-SLAM](https://github.com/PRBonn/kiss-slam) and [Retro-SLAM](https://arxiv.org/abs/2607.13516). [VICET](https://arxiv.org/abs/2308.13694) describes the related coupling between pose and within-sweep motion. Raw scans, navigation files and pretrained weights are distributed by their respective providers.

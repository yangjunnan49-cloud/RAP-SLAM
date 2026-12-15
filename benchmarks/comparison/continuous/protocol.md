# Native CT-ICP on reset clips

[Completion](completion.csv) · [Scores](metrics.csv) · [Other estimators](../registration/protocol.md) · [Startup sensitivity](../start/README.md)

The authors’ CT-ICP odometry completed all 15 clips with its `DefaultDrivingProfile`, one solver thread and the original point order. The tested upstream revision was `70cea30713d8189a1693ea62fb22c980d8b30e6e`. Phase and Time were applied only to the discrete estimators.

CT-ICP normalizes time over the observed sweep span. We use its native end pose at phase one, retaining its second-sweep initialization. The comparison uses the same physical endpoint references and validity masks as the other estimators. At the primary start index 8, each estimator contributes 1,305 adjacent and 1,170 ten-step pairs. Translation and rotation RMSE are in millimeters and degrees. Pool squared errors before taking the root.

The profile initializes over 20 sweeps. The primary window still includes initialization. Starting the score later leaves the earlier motion history intact. Short resets and different motion and map models limit interpretation of the comparison.

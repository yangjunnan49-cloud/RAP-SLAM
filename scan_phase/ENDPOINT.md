# Sweep-end interpolation

`endpoint` returns corrected sensor-to-world poses at the original sweep-end timestamps. It needs NumPy and SciPy plus the same scan-phase operators as `correct`. Supply at least four sweeps, 4×4 poses in meters, 6×6 operators, and signed integer nanoseconds in columns `[first, midpoint, last]`.

```python
import numpy as np
from scan_phase.endpoint import endpoint

adjusted = endpoint(end_poses, operators, epochs_ns)
control = endpoint(end_poses, np.zeros_like(operators), epochs_ns)
```

The control uses the same timing and interpolation with geometry disabled. Both outputs have shape `(N, 4, 4)`. The existing `correct(..., target="end")` uses a different transport rule.

## Method

Let `F` be the exported end poses and `A` the operators. Let `b, m, e` denote the first, middle and last times. With zero-based indexing, the backward branch of `correct` computes

```text
h_i = (e_i - m_i) / (e_i - b_i)
d_i = Log(inv(F_{i-2}) F_{i-1})
X_i = F_i Exp(-h_i d_i)
v_i = Log(inv(X_{i-1}) X_i)
S_i = X_i Exp(A_i (v_i - d_i))
```

For `i = 2 ... N-2`, interpolate between adjacent corrected midpoints on SE(3). Each end must fall strictly between these midpoints.

```text
a_i = (e_i - m_i) / (m_{i+1} - m_i)
E_i = S_i Exp(a_i Log(inv(S_i) S_{i+1}))
```

The first two poses pass through with zero motion prior. This can introduce a startup transient at index 2. The last output is `S_i Exp(h_i v_i)`, using the backward increment of the **uncorrected** midpoints. The correction uses one future sweep. An upstream optimizer may use a longer history or future observations.

Use an uninterrupted, roughly periodic stream deskewed with the preceding sweep increment. Large gaps, abrupt changes in scan period, graph updates or a different deskew model can invalidate this approximation. The interpolation accounts for actual timestamps, while the motion increments still assume comparable scan periods.

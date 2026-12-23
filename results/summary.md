| Arm | n | Test loss mean ± std (nats/char) | 95% CI | Train s / run | Diverged | Tuning: best val / median val (12 trials) |
|---|---|---|---|---|---|---|
| ln | 10 | 1.618 ± 0.014 | [1.608, 1.628] | 121 | 0 | 1.414 / 1.507 |
| rezero | 10 | 1.672 ± 0.018 | [1.659, 1.685] | 109 | 0 | 1.469 / 2.294 |
| scaled_res | 10 | 1.615 ± 0.017 | [1.603, 1.627] | 106 | 0 | 1.455 / 2.163 |

Difference vs `ln` (nats per character; Welch; Holm over 2 comparisons; TOST margin ±0.02 nats)

| Arm | Δ loss (nats) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| scaled_res | -0.003 | [-0.018, +0.012] | -0.18 | 0.6968 | 0.6968 | 0.0131 | yes |
| rezero | +0.054 | [+0.039, +0.070] | +3.31 | 0.0000 | 0.0000 | 0.9999 | no |

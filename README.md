# E000016 — Fixed scaled residual without normalization vs LayerNorm over 10 000 training steps

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000016 |
| Techniques | normalization-free transformer, scaled residual, ReZero, LayerNorm |
| References | [1], [2], [3], [4] |
| Pros / cons | + Fixed scaled residual is equivalent to LayerNorm at 10000 steps (-0.003 nats/char); Simpler and 12% faster per run in eager PyTorch / − ReZero stays 0.054 nats/char worse; Normalization-free arms far less tolerant of random hyperparameters; Only 4 layers and 10000 steps |
| Potential benefits | Dropping normalization layers in small transformers |
| Processing time | 01:14:57 |
| Conclusion | At 10000 steps the fixed scaled residual without normalization is equivalent to LayerNorm (-0.003, within 0.02); ReZero remains worse (+0.054) |
| Concluded on | 2026-12-21 |
| Fields that may benefit | language model architecture, training stability |
| Relevance at conclusion | 2.20N 1 · E 4 · R 2.5 · T 1.25 · A 1 · C 3 |
| Relevance at last commit | 2.30N 1 · E 3.5 · R 3 · T 1.25 · A 2 · C 3 |
| DOI (Zenodo) | [10.5281/zenodo.25572991](https://doi.org/10.5281/zenodo.25572991) (all versions); v1.0.1: [10.5281/zenodo.25701644](https://doi.org/10.5281/zenodo.25701644); v1.0.0: [10.5281/zenodo.25572992](https://doi.org/10.5281/zenodo.25572992) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000016](https://huggingface.co/datasets/Vigomba/experimentsAI-E000016) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

> **ERS re-scored on 2026-12-27:** ERS at conclusion 2.43 to 2.20 (A 2.5 to 1.0 in the conclusion score). Results, code and data are unchanged; only the relevance score was revised after a review of identical score vectors (see section 5 and `experiment.yaml`, `rescored_on`). The six components (N novelty, E evidence, R reproducibility, T readiness, A applicability, C timeliness) are shown under each ERS in the tables.

Status: **concluded** · Concluded on: 2026-12-21 · ERS at conclusion: 2.20 · ERS at last commit: 2.30 · Total processing time: 01:14:57 (all runs in `logs/runs.jsonl`, smoke tests included)

Follow-up of E000008, where at 1 500 steps the normalization-free transformer with a fixed residual scale 1/√(2·layers) was inconclusive against LayerNorm (+0.004 nats/char, TOST p = 0.17). `derived_from`: E000008.

## 1. Intention and hypothesis

Normalization-free variants may behave differently when training is long enough for residual-stream growth and slow instabilities to matter, which is the setting where recent work argues that efficient normalization replacements stay fragile [1]. E000008 tested only 1 500 steps, and its scaled-residual arm was inconclusive. This experiment repeats the comparison at 10 000 steps (6.7× longer) with a tuning proxy of 3 000 steps.

- **H1 (confirmatory family of 2, Holm):** the mean test loss (nats/char) of the scaled-residual network differs from the LayerNorm network at 10 000 steps by at least **0.02 nats** (two-sided); same statement for the ReZero ablation.
- **H0 (equivalence version):** a difference beyond the margin is rejected only if TOST at α = 0.05 (margin ±0.02 nats) shows the true difference lies inside it; otherwise "inconclusive".
- **Exploratory (not corrected):** comparison with E000008's 1 500-step differences (scaled residual +0.004, ReZero +0.112 nats/char), as a descriptive check on whether the gap changes with training length (different experiment, different tuning proxy).
- **Pre-registered on 2026-12-21**, by the git commit whose message starts with `E000016 pre-registration`, before any tuning or final run (a 100-step smoke test per arm may follow it; logged, counted, loss unused).

## 2. Methodology

### 2.1 Data
Tiny Shakespeare (Karpathy, char-rnn), 1 115 394 characters, vocabulary 65, downloaded on first use (about 1.1 MB). Contiguous split 90/5/5% train/validation/test. Validation only for tuning, the test split only in final runs. Loss = cross-entropy in nats/character over non-overlapping 128-character windows covering the split.

### 2.2 Model and arms
GPT of E000005/E000008: 4 layers, d = 128, 4 heads, context 128, GELU MLP (4×), dropout 0.1, learned positional embeddings, untied head, no biases in linear layers, normal(0, 0.02) init, about 0.84M parameters; batch 64 × 128 characters, bf16 autocast, AdamW with decoupled weight decay on the 16 hidden matrices, linear warm-up over 5% of steps then cosine to 10% of peak.

| Arm | Normalization and residual treatment |
|---|---|
| `ln` (baseline) | pre-LayerNorm (before attention, before MLP, and final) |
| `scaled_res` (treatment) | no normalization at all; each residual branch multiplied by the fixed constant 1/√(2·layers) |
| `rezero` (A1) | no normalization; each residual branch multiplied by a learnable scalar initialised to 0 |

### 2.3 Tuning (equal budget)
12 random-search trials per arm, trial *i* identical across arms (sampler seed 20261219): lr log-U[1e-4, 1e-2], weight decay log-U[1e-3, 0.3], β₂ U[0.9, 0.999]; **3 000 steps**, one seed (1000), selection by validation loss. Final runs: **10 000 steps**, seeds 0-9, best configuration per arm, test loss after the last step. The proxy is 30% of the final length: configurations that look best at 3 000 steps may not be best at 10 000 (a known limitation; the same for all arms).

### 2.4 Metrics
**Primary (one):** test loss (nats/char) after the last step. **Secondary:** seconds per run, divergences, tuning spread.

### 2.5 Statistics
Per arm: mean ± std, 95% t-interval. Confirmatory (treatment minus `ln`): Welch two-sided, 95% CI, Cohen's d (pooled SD), Holm over 2, TOST margin ±0.02 nats. Diverged runs are scored at 10 nats and counted; no run is discarded; every run is in `logs/runs.jsonl`. Rule fixed in advance: Holm-significant and |Δ| ≥ 0.02 → difference; TOST significant → equivalent; neither → inconclusive.

### 2.6 Reproduce
```bash
cd experiments/E000016-scaled-residual-long
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.7 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0 (see `uv.lock`). Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan without deviations. Test loss after the last step (10 000), 10 seeds per arm, best of 12 tuning trials per arm (tuned at 3 000 steps).

### 3.1 Main result

| Arm | n | Test loss mean ± std (nats/char) | 95% CI | min / max | Train s / run | Diverged | Tuning: best val / median val |
|---|---|---|---|---|---|---|---|
| `ln` | 10 | 1.618 ± 0.014 | [1.608, 1.628] | 1.593 / 1.638 | 121 | 0 | 1.414 / 1.507 |
| `scaled_res` | 10 | 1.615 ± 0.017 | [1.603, 1.627] | 1.586 / 1.641 | 106 | 0 | 1.455 / 2.163 |
| `rezero` (A1) | 10 | 1.672 ± 0.018 | [1.659, 1.685] | 1.651 / 1.704 | 109 | 0 | 1.469 / 2.294 |

Confirmatory comparisons (treatment minus `ln`; Welch two-sided; Holm over 2; TOST margin ±0.02 nats):

| Comparison | Δ loss (nats/char) | 95% CI | Cohen's d | p (Holm) | p (TOST) | Verdict |
|---|---|---|---|---|---|---|
| `scaled_res` − `ln` | −0.003 | [−0.018, +0.012] | −0.18 | 0.70 | 0.013 | **equivalent** within ±0.02 nats |
| `rezero` − `ln` | +0.054 | [+0.039, +0.070] | +3.31 | < 1e−5 | 1.0 | **difference: ReZero worse** |

**Verdict under the pre-registered rules:** after 10 000 steps the fixed scaled-residual transformer without any normalization is equivalent to the pre-LayerNorm one (Δ = −0.003 nats/char, 95% CI [−0.018, +0.012]); ReZero is 0.054 nats/char worse. At 1 500 steps (E000008) the scaled-residual comparison was inconclusive (+0.004) and ReZero was 0.112 worse, so longer training resolved the first question toward equivalence and halved the ReZero gap.

### 3.2 Exploratory
- **Wall-clock:** `scaled_res` took 106 s per run against 121 s for `ln` (12% less) in eager PyTorch; no normalization layers, no custom kernels.
- **Comparison with E000008 (different experiment; descriptive only):** scaled residual +0.004 → −0.003; ReZero +0.112 → +0.054; LayerNorm test loss 1.68 → 1.618 (E000008's `ln` reached about 1.68 at 1 500 steps in that experiment).
- **Tuning robustness:** the median tuning trial of `ln` (1.507) is much better than of `scaled_res` (2.163) and `rezero` (2.294): LayerNorm tolerated the sampled hyperparameters far better; normalization-free networks needed a narrower learning-rate and decay range (selected: `scaled_res` lr 0.0085, weight decay 0.009, β₂ 0.929; `ln` lr 0.0053, weight decay 0.086, β₂ 0.988).
- Validation losses (tuning, 3 000 steps) are not comparable with test losses (different split and length).

### 3.3 Negative and unexpected findings
- The robustness gap in the tuning median (LayerNorm far more tolerant) persisted at the longer horizon even though the tuned best configurations are equivalent.
- No arm diverged and no instability appeared at 10 000 steps in the tuned configurations; the tuning stage itself had worse medians for normalization-free arms, but divergences are counted only in final runs here (0).

### 3.4 Threats to validity
1. 0.84M-parameter, 4-layer model: residual-stream growth that motivates the concern [1] grows with depth, and 10 000 steps is short compared with real pretraining.
2. The tuning proxy (3 000 steps) is 30% of the final length; the best configurations may differ at 10 000 steps for all arms.
3. Three arms with identical search spaces but the normalization-free ones would perhaps benefit from a lower learning-rate range; the range was fixed in advance from E000008.
4. One dataset; the small corpus (1 MB) means longer training approaches overfitting regimes, which may favour or penalize arms differently.
5. Not bit-deterministic; single machine; wall-clock differences are indicative only.

### 3.5 Findings registered
- **F-042 (null / equivalence):** scaled residual (fixed 1/√(2·layers), no normalization) vs pre-LayerNorm at 10 000 steps, 0.84M char-level GPT: Δ = −0.003 nats/char (95% CI [−0.018, +0.012], n = 10 seeds per arm, d = −0.18, Holm p = 0.70, TOST ±0.02 p = 0.013): equivalent. Follow-up of F-023 (E000008, inconclusive at 1 500 steps).
- **F-043 (negative, shrinking):** ReZero (no normalization, learnable zero-initialised residual gates) vs pre-LayerNorm at 10 000 steps: Δ = +0.054 nats/char (95% CI [+0.039, +0.070], d = +3.31, Holm p < 1e−5), against +0.112 at 1 500 steps in E000008 (uncontrolled comparison across experiments).

## 4. Paper draft

**Abstract.** Normalization-free transformers are often tested only for short training. In a 0.84M-parameter character-level GPT, with equal tuning budgets (12 trials per arm) and 10 seeds, a fixed residual scale of 1/√(2·layers) without any normalization matches pre-LayerNorm after 10 000 steps (Δ = −0.003 nats/char, 95% CI −0.018 to +0.012, equivalent within ±0.02), whereas ReZero remains 0.054 nats/char worse. The normalization-free networks were much less tolerant of random hyperparameters than LayerNorm.

**Introduction.** Dynamic Tanh [2] and related methods replace normalization; later work argues that such replacements stay fragile at depth because residual growth is uncontrolled [1]. A fixed residual scale is the simplest control of that growth.

**Methods / Results.** See sections 2-3.

**Discussion.** The result extends E000008 to a 6.7× longer horizon: the fixed scaled residual is not worse than LayerNorm at this scale and length. It says nothing about deep models, where the sources we found [1] locate the fragility.

**Conclusion.** At 4 layers and 10 000 steps a fixed residual scale suffices to drop LayerNorm without a measurable loss, provided the learning rate is tuned. Next steps: deeper models (12+ layers) and longer horizons.

## 5. Relevance score

Both dates: 2026-12-21. ERS = **2.20** (N 1.0, E 4.0, R 2.5, TRL 3 -> T 1.25, A 1.0, C 3.0). Re-scored on 2026-12-27 (was 2.43): A applicability 2.5 to 1.0.

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 1.0 | Scaled residuals and ReZero are known; the contribution is a longer-horizon equivalence test in one small setting. 1 web query, abstract-level; no head-to-head long-horizon study found. |
| E evidence | 4.0 | 10 seeds per arm, three arms. At 10000 steps the fixed scaled residual without normalization differs from pre-LayerNorm by -0.003 nats/char (CI -0.018 to +0.012, d = -0.18, Holm p = 0.70) and equivalence within 0.02 is shown (TOST p = 0.013); ReZero is worse by +0.054 (CI +0.039 to +0.070, d = 3.31, Holm p < 1e-5), confirmed. One equivalence and one confirmed effect; one small model and dataset and a tuning proxy shorter than the final run keep it at 4. |
| R reproducibility | 2.5 | Code, pinned `uv.lock`, public dataset, logs; not run from a fresh clone, not bit-deterministic. |
| T readiness | TRL 3 (T = 1.25) | Experimental proof of concept. |
| A applicability | 1.0 | Simplifies small transformers if confirmed at depth; unverified there. Re-scored on 2026-12-27 from 2.5 to 1.0 in the conclusion score: the justification says the result simplifies small transformers only if confirmed at depth and that this is unverified, which is a narrow setting (anchor 1); the last-commit score had already lowered A to 2.0 and is left unchanged. |
| C timeliness | 3.0 | Normalization-free transformers are a current topic. |

Search query: "normalization-free transformer scaled residual vs LayerNorm longer training stability language model Dynamic Tanh comparison".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-27: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000013 | 1.0 | 4.0 | 2.5 | 3 | 1.25 | 2.0 | 2.5 | 2.30 |
| E000013-r2 | 1.5 | 3.5 | 3.0 | 3 | 1.25 | 1.5 | 2.5 | 2.30 |
| E000014 | 0.5 | 3.5 | 2.5 | 3 | 1.25 | 1.5 | 2.0 | 1.93 |
| E000014-r2 | 1.5 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 2.0 | 2.18 |
| E000015 | 0.5 | 4.0 | 2.5 | 3 | 1.25 | 3.0 | 3.5 | 2.43 |
| **E000016 (this)** | 1.0 | 4.0 | 2.5 | 3 | 1.25 | 1.0 | 3.0 | 2.20 |

- WARN: justification A does not mention direct usability or a practical gain/limit
- WARN: R: justification text identical to E000013  [+2 more previous experiments]
- WARN: T: justification text identical to E000013  [+2 more previous experiments]

<!-- END:ers-validation -->

## 6. References

Ordered from most to least relevant. Seen as search results (titles, abstracts or snippets), not read in full.

1. *Bounded Hyperbolic Tangent: A Stable and Efficient Alternative to Pre-Layer Normalization in Large Language Models*, arXiv:2601.09719 (preprint) — argues Dynamic Tanh and similar methods are fragile at depth because they do not control residual growth.
2. Zhu et al., *Transformers without Normalization*, arXiv:2503.10622 (CVPR 2025) — Dynamic Tanh.
3. Bachlechner et al., *ReZero is All You Need: Fast Convergence at Large Depth*, 2020.
4. Ancestor in this project: E000008. A. Karpathy, char-rnn, Tiny Shakespeare dataset.

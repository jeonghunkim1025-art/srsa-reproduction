# Generality and compatibility in the true table and in the predictions of F

![Shares of generality and compatibility](../figs/retrieval_share.png)

**What the figure shows.** For candidates competing for the same target, how much of the difference between them comes from the policies' general transferability ("generality") and how much from the specific source–target pair ("compatibility").
- Left: in the true transfer table, 24% generality and 76% compatibility.
- Right: in the scores of the predictor F, 73% generality and 27% compatibility.

## How it was measured

**Two-way decomposition.** Each transfer success is written as

  y(s, t) = μ + a_s + b_t + γ_st

| Term | Name | Meaning |
|---|---|---|
| a_s | generality (row effect) | how well source policy s transfers to any target |
| b_t | target ease (column effect) | how well target t accepts any policy |
| γ_st | compatibility (interaction) | what this pair adds beyond the two |

μ, a and b minimise Σ(y − μ − a_s − b_t)² over the observed cells. The diagonal is missing, so we use alternating least squares. γ is the residual.

**Why only a and γ matter for selection.** Within one target, μ + b_t is the same for every candidate. Which policy is best is therefore decided only by a_s + γ_st.

**Shares.**
- **True table (left bar):** the public 100 × 100 table. Within each target, a and γ are centred over the candidates. The generality share is Σa_c² / (Σa_c² + Σγ_c²) over all targets, which gives 0.240.
- **F (right bar):** F was retrained with the released code, 5-fold cross-validation (80 training tasks, 20 held-out targets), 3 seeds. Its predictions on the 80 × 20 evaluation cells of each fold were decomposed in the same way.
  - R = 1 − Σγ̂² / Σf̃², where f̃ is F's score centred within each target.
  - R = 0.732 ± 0.005 over seeds.

**How much true compatibility F captures.** The correlation between F's compatibility γ̂ and the true γ on the same cells is P = 0.152 ± 0.010.
- Upper bound: compatibility is reproducible but noisy. Rebuilding a 10 × 10 table with policies retrained under another seed gives a correlation of γ of +0.64, so no predictor can be expected to exceed about √0.64 ≈ 0.80.
- Selecting by F's γ̂ alone gives a loss of 0.343, about the same as random (0.339).

**Example (target 01053).**
- Policy 01029: compatibility +0.522, true success 0.967 (the best policy for this target).
- Policy 00141: the most general policy (a = +0.160), but compatibility +0.039 and success 0.568.

**Checks.** On the logit scale the true generality share is 0.29 and F's is 0.54. The conclusion does not depend on the scale.

## Reproduce

```bash
python retrieval_analysis/pub_analysis.py /path/to/SRSA/data/eval_transfer
```

Full analysis: [docs/06](../docs/06_skill_retrieval.md), sections 6.4–6.6.

**Limitations.** The ground truth uses the official check. The upper bound 0.80 is an approximation from classical test theory.

# 6. Skill Retrieval: What the Transfer-Success Predictor F Actually Learns

Notation: **[measured]** = confirmed from run outputs or code; **[inferred]** = reasoning that has not been verified.
Numbers in sections 6.4–6.8 can be regenerated from the public SRSA table and the recorded predictions in this repository with [`retrieval_analysis/pub_analysis.py`](../retrieval_analysis/pub_analysis.py) (section 6.10).

## 6.1 Question

SRSA retrieves a source policy for a new task with a predictor F that takes the features of a source task and a target task (geometry, dynamics, expert actions) and predicts the zero-shot transfer success of the pair. The paper describes the method as one that retrieves "policies for similar tasks" (Sec. 1) and uses "the high transfer success rate as a heuristic indicator of similar dynamics" (Sec. 4.1). It also states that predicting transfer success can "implicitly capture other transfer-related factors from tasks" (Conclusion).

**Does F select a policy that suits the new part's geometry, or does it recognise policies that transfer well to almost any task?** The paper's baselines (Signature, Behavior, Forward, Geometry and the distances of Appendix A.10) all select the most similar task by some embedding, so they cannot separate these two explanations.

## 6.2 Retrieval with the public table [measured]

Training F on the public 100×100 table with the released code, the top-1 retrieved policy for the 10 test tasks has a ground-truth transfer success of **0.906 ± 0.010** (3 seeds). Random selection gives 0.764 and the best possible choice gives 0.950. The paper reports retrieval only as a figure, so this cannot be compared numerically.

## 6.3 A generalist policy in a self-built 30×30 table [measured]

We trained 30 specialists from scratch (AutoMate default settings, 1500 epochs) and evaluated all 870 source–target pairs with 1024 deterministic episodes, under both the official and the strict criterion ([docs/03](03_strict_criterion.md)). The table is in [`data/transfer_30x30.tsv`](../data/transfer_30x30.tsv).

![30x30 transfer tables](../figs/transfer_30x30_heatmaps.png)

- One policy, 00783, has the highest mean transfer to the other 29 targets (row mean **0.611** under the strict criterion; median of the 30 policies 0.311). In the public table, 00141 plays the same role.
- We call "always use the policy with the highest row mean" the **generalist rule**.
- Leaving each target out of the table in turn, the generalist rule had a smaller mean selection loss than F (0.122 vs 0.150; difference +0.028, 95% interval [+0.003, +0.066]). F chose 00783 in 79 of 90 selections (30 targets × 3 seeds).
- Selection loss = success rate of the best policy for the target − success rate of the selected policy.

This observation motivated the analysis below. All results from here on use the public 100×100 table.

## 6.4 Two-way decomposition

Each cell is decomposed with the additive two-way model (the main-effects model of two-way ANOVA):

**y(s, t) = μ + a_s + b_t + γ_st**

| Term | Name | Meaning |
|---|---|---|
| a_s | generality (row effect) | how well source policy s transfers to any target |
| b_t | target ease (column effect) | how well target t accepts any policy |
| γ_st | compatibility (interaction) | what this particular pair adds beyond the two |

μ, a and b minimise Σ(y − μ − a_s − b_t)² over the observed cells (the diagonal is missing, so we use alternating least squares), and γ is the residual. Within one target, μ + b_t is the same for every candidate, so **the choice depends only on a_s + γ_st**. "Learning the relation between shapes" means predicting γ.

Example, target 01053 (public table):

| Term | 01029 → 01053 | 00141 → 01053 |
|---|---|---|
| μ | 0.528 | 0.528 |
| a_s | +0.075 | **+0.160** (most general) |
| b_t | −0.158 | −0.158 |
| γ_st | **+0.522** | +0.039 |
| y | **0.967** (best) | 0.568 |

## 6.5 The ground truth is mostly compatibility [measured]

- Within each target, the share of generality in the differences between candidates, Σa_c² / (Σa_c² + Σγ_c²) with values centred within the target, is **0.240** in the public table (0.303 in our strict 30×30 table). About three quarters of what separates candidates is compatibility.
- The generalist rule picks the best policy for only **22 of 100** targets (5-fold).
- Compatibility is reproducible: rebuilding a 10×10 table with policies retrained under another seed gives a correlation of γ of **+0.64** (strict +0.71). The correlation of any predictor with the measured γ is therefore bounded by about √0.64 ≈ **0.80** [inferred: classical test-theory approximation].
- A logit-scale decomposition gives a generality share of 0.29; the conclusion does not depend on the scale.

## 6.6 F's scores are mostly generality [measured]

F was retrained with the released structure and settings, holding out the test targets (5 folds: 80 tasks for training, 20 for testing; 3 seeds). F's predictions were decomposed in the same way on the same cells.

![Shares of generality and compatibility](../figs/retrieval_share.png)

| Quantity | Value |
|---|---|
| R: generality share of F's within-target score differences | **0.732 ± 0.005** (ground truth 0.240) |
| P: correlation of F's γ̂ with the true γ | **0.152 ± 0.010** (bound ≈ 0.80) |
| Selection loss when choosing by F's γ̂ alone | 0.343 (random 0.339) |

F is about three times more weighted towards generality than the ground truth (1.8 times on the logit scale), and the compatibility it predicts has almost no value for selection.

**Selection performance (100 targets).**

![Selection loss](../figs/retrieval_loss.png)

| Method | Mean success of chosen policy | Top-1 loss | Targets with loss ≥ 0.1 | After top-5 re-evaluation |
|---|---|---|---|---|
| Best | 0.867 | 0 | 0/100 | — |
| Generalist rule | 0.676 | 0.191 | 49/100 | 0.088 |
| F (SRSA) | 0.664 | 0.203 | 54/100 | 0.083 |
| Random | 0.528 | 0.339 | 82/100 | — |

- F − generalist = **+0.012** (95% interval [−0.020, +0.040]): not distinguishable.
- 186 of F's 300 selections are among the five most general policies of the table (00062, 00141, 00426, 00638, 00783).
- On the paper's own split (10 test tasks), F is 0.033 better than the generalist rule, but the 95% interval [−0.111, +0.011] includes zero.
- A model whose only input is the source index (one-hot) makes exactly the generalist choices (loss 0.191), and is not distinguishable from F. Removing the geometry input lowers P from 0.20 to 0.07, so geometry carries some compatibility signal, but no input combination brought the loss below the generalist rule.

## 6.7 Swapping the target input [measured]

For a target t, F's predictions over the candidates, F(s, t), were compared with predictions where the target features were replaced by those of another target t', F(s, t') (500 pairs). Rank correlation of the two lists:

| | Rank correlation between targets t and t' |
|---|---|
| True transfer success | 0.26 (the order of good policies changes a lot) |
| F's predictions | **0.63** (the order hardly changes) |

F's predictions are driven mostly by which source is being scored, not by the target.

## 6.8 Generality is not predicted from shape [measured]

The public table was split 50/50 ten times. A regression from task features (geometry, dynamics, actions) to generality (row mean) was learned on one half and used to rank the unseen policies of the other half. The selection loss was **0.320**, the same as random selection (0.320). Generality has to be measured in the table; it cannot be read from the features. F's advantage therefore comes from remembering which of the already measured policies are general, not from the geometry of the new task [inferred from 6.6–6.8].

## 6.9 Interpretation and proposal

- **Confirmed:** starting from a policy with high zero-shot success speeds up adaptation (0.9 strict success reached at 0.68 M instead of 0.98 M frames, 8 of 10 runs), and F is better than random or similarity-based selection.
- **New:** F's selection is not distinguishable from the generalist rule, and the compatibility that decides the best policy is largely not learned.
- **Proposal (not tested):** score(s, t) = â_s + g(s, t), where the generality â_s is measured from the table and g learns only compatibility from the relation between the two parts' shapes. It can be checked with the public table alone: P should move towards 0.80 and the loss should fall below 0.191.

**Limitations.** The embedding encoders were trained on all 100 tasks, so "unseen" means unseen transfer labels only. F's architecture was kept as in the paper. The public table uses the official success check, which counts some non-insertions as successes ([docs/03](03_strict_criterion.md)); whether the paper's experiments used the same check is not stated in the paper.

## 6.10 Reproducing these numbers

```bash
git clone https://github.com/NVlabs/SRSA.git && cd SRSA && git checkout 2bed3f7 && git lfs pull && tar -xf data.tar.gz && cd ..
python retrieval_analysis/pub_analysis.py SRSA/data/eval_transfer     # numpy only, a few seconds
diff <(python retrieval_analysis/pub_analysis.py SRSA/data/eval_transfer) retrieval_analysis/expected_output.txt
```

The script decomposes the public table and evaluates the recorded predictions of F (`retrieval_analysis/predictions/`, 5 folds × 3 seeds). Retraining F is not deterministic even with a fixed seed when the geometry (PointNet) input is used. In our runs the top-1 choice changed for 30% of targets between identical runs, so conclusions are stated as seed means with intervals.

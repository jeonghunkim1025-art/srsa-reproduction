# Selection loss of the predictor F and of the generalist rule (public 100×100 table)

![Selection loss](../figs/retrieval_loss.png)

**What the figure shows.** For each target task, a method selects one source policy. The selection loss is the true transfer success of the best available policy minus that of the selected policy, averaged over 100 targets (lower is better).

| Method | Mean top-1 selection loss |
|---|---|
| Best (oracle) | 0 |
| Generalist rule | 0.191 |
| SRSA predictor F | 0.203 |
| Random | 0.339 |

- F − generalist = +0.012, 95% interval [−0.020, +0.040] (bootstrap over targets, 2000 resamples): not distinguishable.
- The mean success of the best policy is 0.867. The generalist rule's choice is the best policy for 22 of 100 targets.

## How it was measured

**Ground truth.** The public SRSA transfer table (`data/eval_transfer`, 100 × 100, official check), with the diagonal excluded.

**Predictor F.** F was retrained with the released SRSA code, architecture and settings (batch 64, Adadelta, 50 epochs). It used the geometry, dynamics and action embeddings trained with the released embedding code (geometry checkpoint 23000).
- 5-fold cross-validation: the 100 tasks were split into 5 folds of 20.
- For each fold, F was trained on the transfer cells among the other 80 tasks. It then predicted the success of each of the 80 candidate policies on each of the 20 held-out targets.
- This was repeated with 3 seeds. The F loss is averaged over all 300 selections.

**Generalist rule.** In each fold, rank the 80 candidates by their mean transfer success over the training cells (row mean, diagonal excluded), and always select the top one. No task features are used.

**Random.** Expected loss of a uniformly random choice among the 80 candidates (best − mean).

**Other observations.**
- 186 of F's 300 selections are among the five most general policies of the whole table (00062, 00141, 00426, 00638, 00783).
- When the top 5 candidates are re-evaluated in simulation and the best one is kept (the paper's procedure), the losses are 0.083 (F) and 0.088 (generalist).

## Reproduce

```bash
python retrieval_analysis/pub_analysis.py /path/to/SRSA/data/eval_transfer
```

The script uses the recorded F predictions in `retrieval_analysis/predictions/` (5 folds × 3 seeds) and prints these numbers; `retrieval_analysis/expected_output.txt` is the reference output. Full analysis: [docs/06](../docs/06_skill_retrieval.md), section 6.6.

**Limitations.** The ground truth uses the official check. The embedding encoders were trained on all 100 tasks, so "held-out" means held-out transfer labels only.

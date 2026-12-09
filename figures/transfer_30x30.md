# Self-built 30×30 zero-shot transfer table

![30x30 transfer tables](../figs/transfer_30x30_heatmaps.png)

**What the figure shows.** Zero-shot transfer success of 30 specialist policies (rows, source) to 30 tasks (columns, target), measured three ways on the same 870 source–target pairs.
- Left: the public SRSA table (official check), restricted to the same 30 tasks.
- Middle: our measurement with the official check.
- Right: our measurement with the strict criterion.
- Orange box: best source for each target. Lines separate the first 10 tasks from the other 20; `*` marks the paper's test tasks.

## How the table was built

**Tasks.**
- 10 tasks from an earlier stage of the project.
- 20 tasks drawn at random (`random.Random(20261122).sample`) from the remaining 89. Task 00211 was excluded by a project rule.

**Training the 30 specialists.**
- AutoMate default settings in Isaac Lab v2.3.0 (dense reward with the imitation term), trained from scratch: 128 environments, 1500 epochs, seed 0.
- Hardware: NVIDIA L40 and NVIDIA A100. Of the 20 added policies, 16 were trained on the A100 (8 at a time, 20.3–29.7 h each) and 4 on the L40 (one at a time, 11.5–15.2 h each).
- Checkpoint selection: the checkpoints at epochs 300–1500 and the reward-best checkpoint were each evaluated on the policy's own task with the strict criterion (1024 deterministic episodes), and the best one was kept. Weak policies were not discarded: 9 of the 20 added policies have a strict self-success below 0.85.

**Evaluation.**
- All 870 off-diagonal pairs.
- Each pair: 1024 parallel episodes, deterministic actions, 5 s episodes, `fixed_asset_z_offset` 0.1435.
- Every episode was scored with both the official check and the strict criterion using `tools/strict_play.py` and `tools/strict_score.py`. The official check itself is unchanged.

**Summary values over the 870 pairs.** Mean success: public table 0.641, ours (official) 0.593, ours (strict) 0.309. 48% of our official successes are not insertions.

**What we observed with F on this table.** F was retrained on the strict table with the released code and settings (batch 64, Adadelta lr 1.0, StepLR(1, 0.7), 50 epochs; embeddings: geometry 23000.pth, dynamics 200, action 200).
- Training: for each target t, F was trained on the 29 × 28 = 812 cells without t (as source or target) and predicted the column of t. This was done for 3 seeds.
- Selection loss (best success − success of the chosen policy, strict):

| Method | Mean selection loss |
|---|---|
| F | 0.150 |
| Generalist rule (highest row mean in the training cells) | 0.122 |
| Nearest geometry embedding | 0.335 |
| Random (expected) | 0.434 |

- Difference F − generalist: +0.028 (95% interval [+0.003, +0.066], bootstrap over targets).
- F chose policy 00783 in 79 of its 90 selections (30 targets × 3 seeds). Policy 00783 has the highest mean strict transfer to the other 29 targets (0.611; median of the 30 policies 0.311).

## Data

Cell values (official and strict): [`data/transfer_30x30.tsv`](../data/transfer_30x30.tsv). Full analysis: [docs/06](../docs/06_skill_retrieval.md), section 6.3.

**Limitations.** One seed per specialist; 30 policies instead of the paper's 90.

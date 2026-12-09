# Reproducing and Verifying SRSA

Independent reproduction and verification of
[SRSA: Skill Retrieval and Adaptation for Robotic Assembly Tasks](https://arxiv.org/abs/2503.04538)
(ICLR 2025; code at [NVlabs/SRSA](https://github.com/NVlabs/SRSA)), using only the publicly released code, data and checkpoints.
Undergraduate capstone project, Department of Computer Science and Engineering, Kyung Hee University (2026).

| | |
|---|---|
| Final presentation (in Korean) | [report/slides.pdf](report/slides.pdf) ([.pptx](report/slides.pptx)) |
| Final report (draft, KCC two-column format; in Korean) | [report/report_draft.pdf](report/report_draft.pdf) ([.docx](report/report_draft.docx)) |
| Analysis documents | [docs/](docs/) (summary table below) |

## Overview

SRSA selects a source policy from a policy library for a new robotic assembly task and fine-tunes it. Its core component is a predictor F that estimates the zero-shot transfer success between tasks from their geometry, dynamics and action features. This repository records what we found while reproducing SRSA with only the publicly released code and data.

- **A loophole in the success check.** The official check counts an episode as a success once the plug enters a hemisphere of radius 15 mm around the goal, so a plug beside or on top of the socket also counts. In a self-built 30×30 transfer table, 48% of official successes were not insertions.
- **Effect on adaptation.** Fine-tuning with a sparse reward based on this check reached true insertion in only 3 of 12 pairs; with the reward changed to the strict check, 10 of 12 did. Once the check is fixed, the paper's adaptation benefit is reproduced.
- **What the predictor F does.** We decomposed transfer success into source generality, target ease and pair compatibility (public 100×100 table).
  - 76% of the differences that decide the best policy for a target is compatibility.
  - 73% of the differences in F's scores is generality.
  - F's selection loss (0.203) cannot be distinguished from a rule that always picks the policy with the highest mean transfer (0.191).
  - F therefore acts less as a finder of similar tasks, as the paper describes it, and more as a recogniser of general policies among those already measured.
- **Direction for improvement.** Measure generality directly from the table, and let the predictor learn only the compatibility between parts (proposal, not tested).

## Summary of findings

| Topic | Finding | Document |
|---|---|---|
| Environment setup | The soft-DTW imitation reward of AutoMate can silently fall back to the CPU. Training then runs at about 18 fps. Matching numba-cuda and PyTorch to the installed CUDA version restores the GPU path, at about 76 fps. | [docs/01](docs/01_environment.md) |
| Official success check | In every task, the success region of `check_plug_inserted_in_socket` is a hemisphere of radius 15 mm centred on the goal position and capped at the disassembly distance d_dis. The document includes a proof and a numerical verification. | [docs/02](docs/02_official_success_check.md) |
| Strict insertion criterion | The strict criterion adds two per-task conditions to the official check: a lateral bound (clearance + 1 mm) and a depth bound (plug bottom below socket top). Across 257 re-evaluations, 54% of official successes do not meet the strict criterion. In a self-built 30×30 transfer table (870 pairs), 48% do not. | [docs/03](docs/03_strict_criterion.md) |
| Reward design for fine-tuning | With the official sparse reward, fine-tuning reaches true insertion in only 3 of 12 source–target pairs. With the dense reward (unmodified paper code) or a strict sparse reward, 10 of 12 pairs reach true insertion faster than training from scratch. | [docs/04](docs/04_reward_finetuning.md) |
| Videos of false successes | Two episodes counted as successes by the official check without insertion: a plug standing beside the socket and a plug resting next to the hole of a shallow socket, each shown as an Isaac Sim render and as a replay of recorded poses. | [docs/05](docs/05_false_success_videos.md), [videos](https://jeonghunkim1025-art.github.io/srsa-reproduction/videos.html) |
| Skill retrieval and the predictor F | In the public table, 76% of the within-target differences between candidates is pair compatibility, but 73% of F's score differences is source generality. F's compatibility estimates correlate 0.15 with the truth (bound ≈ 0.80). Its selection loss (0.203) cannot be distinguished from a rule that always picks the most general policy (0.191). | [docs/06](docs/06_skill_retrieval.md) |

Every document distinguishes measured results (**[measured]**) from inferences that have not been verified (**[inferred]**).

## Repository layout

```
report/   Final presentation (pdf, pptx) and final report draft (pdf, docx)
docs/     Analysis documents (see table above)
videos/   Videos for docs/05
retrieval_analysis/
  pub_analysis.py       Two-way decomposition of the public table and evaluation of F (docs/06)
  predictions/          Recorded F predictions, public table 5-fold x 3 seeds
  expected_output.txt   Output of pub_analysis.py on SRSA commit 2bed3f7
tools/
  strict_play.py        Modified Isaac Lab play.py. Records Δz, lateral distance, keypoint error and
                        success at every step to an .npz file. The success check itself is unchanged.
  strict_score.py       Computes official and strict success rates from one .npz file
  strict_geom.py        Computes per-task thresholds T (lateral) and D_ins (depth) from the part meshes
  verify_hemisphere.py  Numerical check that the mean keypoint error is at least the origin distance
  fig_judge_*.py        Figures of the success region
  srsa_strict/          Strict sparse-reward environment (subclass of SRSA AssemblySparseEnv)
                        and its training script
data/
  strict_geom.json/.md  Geometry values (T, D_ins, etc.) for all 100 tasks
  strict_results.tsv    Raw results of the 257 re-evaluations
  transfer_30x30.tsv    Self-built 30x30 transfer table (official and strict success, 1024 episodes per pair)
env/      conda and pip package lists, environment creation scripts
figs/     Figures used in the documents
figures/  One page per key figure with a detailed description of how it was produced
```

## Usage

```bash
# 1) Per-task thresholds (requires SRSA data/mesh, numpy, scipy)
SRSA_MESH=/path/to/SRSA/data/mesh python tools/strict_geom.py

# 2) Evaluate while recording poses (Isaac Lab v2.3.0 AutoMate environment; same arguments as play.py).
#    Set assembly_id in assembly_tasks_cfg.py beforehand, as run_w_id.py does.
python tools/strict_play.py --task=Isaac-AutoMate-Assembly-Direct-v0 --checkpoint=<ckpt.pth> \
    --num_envs=1024 --headless --out=runs/<name>

# 3) Official and strict success rates
python tools/strict_score.py runs/<name>.npz

# 4) Retrieval analysis of docs/06 (numpy only, CPU, a few seconds)
python retrieval_analysis/pub_analysis.py /path/to/SRSA/data/eval_transfer
```

## Experimental conditions

- **Software:** Isaac Lab v2.3.0, Isaac Sim 5.1, SRSA commit `2bed3f7`, NVIDIA driver 580.178.04 (CUDA 13.0)
- **Hardware:** NVIDIA L40 (48 GB) and NVIDIA A100 (40 GB)
- **Evaluation:** deterministic policy, 1024 parallel environments, 5 s episodes
- **Fine-tuning:** 128 environments × 200 epochs, one seed per pair. This is smaller than the paper's setting (256 environments × 1000 epochs, five seeds).
- **Predictor F:** retrained with the released structure and settings (batch 64, Adadelta, 50 epochs), 3 seeds

## Limitations

- Most training runs use one seed, and 30 specialists were trained from scratch (the paper uses 90).
- The embedding encoders were trained on all 100 tasks, so "unseen task" means unseen transfer labels only.
- The paper does not define its evaluation success criterion, so whether its experiments used the released check is not confirmed.

## License

Original code and documents in this repository are released under the [BSD 3-Clause License](LICENSE).
Files adapted from Isaac Lab and SRSA retain their original BSD 3-Clause copyright notices; see [NOTICE](NOTICE.md).

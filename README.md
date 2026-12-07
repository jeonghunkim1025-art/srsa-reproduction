# Reproducing and Verifying SRSA

Independent reproduction and verification of
[SRSA: Skill Retrieval and Adaptation for Robotic Assembly Tasks](https://arxiv.org/abs/2503.04538)
(ICLR 2025; code at [NVlabs/SRSA](https://github.com/NVlabs/SRSA)), using only the publicly released code, data and checkpoints.
Undergraduate capstone project, Department of Computer Science and Engineering, Kyung Hee University (2026).

| | |
|---|---|
| Final presentation | [report/slides.pdf](report/slides.pdf) ([.pptx](report/slides.pptx)) |
| Final report (draft, KCC two-column format, Korean) | [report/report_draft.pdf](report/report_draft.pdf) ([.docx](report/report_draft.docx)) |
| Analysis documents | [docs/](docs/) (summary table below) |

## 요약 (Korean summary)

SRSA는 새 로봇 조립 과제에 대해 정책 라이브러리에서 출발 정책을 고르고 미세조정하는 방법이다. 핵심은 과제의 형상·동역학·행동 특징으로 정책 간 zero-shot 전이 성공률을 예측하는 예측기 F이다. 본 저장소는 공개 코드와 자료만으로 SRSA를 재현하면서 확인한 내용을 정리한다.

- **성공 판정의 허점.** 공식 판정은 목표 위치 기준 반경 15 mm 반구 안에 한 번만 들어오면 성공으로 처리한다. 그래서 socket 옆이나 위에 있는 plug도 성공이 된다. 직접 구축한 30×30 전이표에서 공식 성공의 48%가 실제 미삽입이었다.
- **적응 결과에 미친 영향.** 이 판정을 그대로 쓰는 sparse 보상으로 미세조정하면 12쌍 중 3쌍만 실제 삽입에 도달했다. 보상만 엄격 판정으로 바꾸면 10쌍이 도달했다. 판정을 바로잡으면 논문의 적응 이점은 재현된다.
- **예측기 F의 실제 역할.** 전이 성공률을 범용성, 목표 쉬움, 궁합으로 이원 분해했다(공개 100×100 표).
  - 최선 정책을 가르는 차이의 76%는 궁합이었다.
  - F가 매긴 점수 차이의 73%는 범용성이었다.
  - F의 선택 손실(0.203)은 "평균 전이가 가장 높은 정책을 항상 고르는 규칙"(0.191)과 구별되지 않았다.
  - 범용성은 형상 특징으로 예측되지 않았다.
  - 즉 F는 논문의 설명처럼 비슷한 과제를 찾기보다, 이미 측정된 정책 중 범용 정책을 알아보는 역할을 한다.
- **개선 방향.** 범용성은 표에서 직접 측정하고, 예측기는 형상 간 궁합만 학습하도록 분리하는 구조를 제안한다.

## Summary of findings

| Topic | Finding | Document |
|---|---|---|
| Environment setup | The soft-DTW imitation reward of AutoMate can silently fall back to the CPU. Training then runs at about 18 fps. Matching numba-cuda and PyTorch to the installed CUDA version restores the GPU path, at about 76 fps. | [docs/01](docs/01_environment.md) |
| Official success check | In every task, the success region of `check_plug_inserted_in_socket` is a hemisphere of radius 15 mm centred on the goal position and capped at the disassembly distance d_dis. The document includes a proof and a numerical verification. | [docs/02](docs/02_official_success_check.md) |
| Strict insertion criterion | The strict criterion adds two per-task conditions to the official check: a lateral bound (clearance + 1 mm) and a depth bound (plug bottom below socket top). Across 257 re-evaluations, 54% of official successes do not meet the strict criterion. In a self-built 30×30 transfer table (870 pairs), 48% do not. | [docs/03](docs/03_strict_criterion.md) |
| Reward design for fine-tuning | With the official sparse reward, fine-tuning reaches true insertion in only 3 of 12 source–target pairs. With the dense reward (unmodified paper code) or a strict sparse reward, 10 of 12 pairs reach true insertion faster than training from scratch. | [docs/04](docs/04_reward_finetuning.md) |
| Videos of false successes | Two episodes counted as successes by the official check without insertion: a plug standing beside the socket (Isaac Sim render) and a plug resting next to the hole of a shallow socket (pose replay). | [docs/05](docs/05_false_success_videos.md) |
| Skill retrieval and the predictor F | In the public table, 76% of the within-target differences between candidates is pair compatibility, but 73% of F's score differences is source generality. F's compatibility estimates correlate 0.15 with the truth (bound ≈ 0.80). Its selection loss (0.203) cannot be distinguished from a rule that always picks the most general policy (0.191). Generality is not predicted from task features. | [docs/06](docs/06_skill_retrieval.md) |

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

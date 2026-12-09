# Official success region of `check_plug_inserted_in_socket`

![Side view of the official success region](../figs/judge_side.png)

**What the figure shows.** Side view of the region in which the official check of AutoMate/SRSA (Isaac Lab v2.3.0) counts an episode as a success, for a deep task (01132, left) and a shallow task (01079, right). The horizontal axis is the lateral distance of the plug origin from the goal, and the vertical axis is the height Δz of the plug above the goal position.
- Dashed line: radius 15 mm around the goal.
- Blue: true insertion (lateral offset below the clearance).
- Grey: positions that overlap the socket wall and are physically impossible.
- Red: positions that the check accepts although the plug is not inserted: (a) beside the socket, (b) above the hole or resting on top.

## How the region was derived

**Code examined.** SRSA commit `2bed3f7` (NVlabs/SRSA) and Isaac Lab tag `v2.3.0`. SRSA's dense and sparse environments both call `check_plug_inserted_in_socket` from the AutoMate implementation.

**Parameters in the code.**
- `close_error_thresh = 0.015` (15 mm), identical for every task.
- 4 keypoints on the local z-axis of each part at −75, −25, +25 and +75 mm (`num_keypoints = 4`, `keypoint_scale = 0.15`).
- `run_w_id.py` changes only `assembly_id` and logging options, never these values.

**The check.** At each step, an environment is successful if the mean distance between corresponding plug and socket keypoints is below 15 mm and 0 < Δz < d_dis, where d_dis is the per-task disassembly distance (`disassembly_dist.json`, downloaded from Nucleus). Once the check passes, the episode is counted as a success.

**Why this is a hemisphere.** Let Δ be the plug origin minus the socket origin, and let the keypoint offsets o_m sum to zero. The mean keypoint error is mean‖Δ + (R_p − R_s)o_m‖ ≥ ‖Δ‖ by the triangle inequality. So a success requires ‖Δ‖ < 15 mm and 0 < Δz < d_dis.
- With no relative tilt, equality holds and the success region is exactly a hemisphere of radius 15 mm cut at height d_dis.
- Tilt only shrinks the region (1° adds 0.87 mm of error, 5° adds 4.36 mm).
- No part dimension enters the check.

**Two accepted failure modes.**
- **(a) Beside the socket:** if socket outer radius + plug radius < 15 mm, a plug standing beside the socket is inside the region. Example 01132: 9.4 + 4.5 = 13.9 mm; observed keypoint errors 14.1–14.9 mm.
- **(b) Shallow tasks:** if the insertion depth ≤ Δz < min(d_dis, 15 mm), the plug tip is still above the socket top. Example 01079: insertion depth 12.1 mm, d_dis 14 mm.

**Numerical verification.** `tools/verify_hemisphere.py` tested 200,000 random poses (translation σ = 10 mm, random socket orientation, relative rotation 0–0.5 rad). The minimum of (mean keypoint error − ‖Δ‖) was 1.3 × 10⁻¹³ m, i.e. non-negative up to floating-point error. In 257 recorded evaluations, recomputing the check from logged values matched the environment's own result in every environment instance.

**How often it matters.** We added a strict criterion: official check AND lateral error < clearance + 1 mm AND plug bottom below the socket top. 48% of the official successes in our 30×30 transfer table did not meet it (54% over the 257 re-evaluations, which over-sample suspicious cases). See [docs/03](../docs/03_strict_criterion.md).

## Reproduce

```bash
python tools/fig_judge_side.py          # this figure
python tools/verify_hemisphere.py       # numerical check
```

Full derivation: [docs/02](../docs/02_official_success_check.md). Videos of cases (a) and (b): [video page](https://jeonghunkim1025-art.github.io/srsa-reproduction/videos.html).

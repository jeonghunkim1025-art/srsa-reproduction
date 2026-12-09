# 05. Videos of official successes that are not insertions

Two episodes that the official check (`check_plug_inserted_in_socket`, Isaac Lab v2.3.0) counts as successes, although the plug is not inserted. Both use deterministic policies. The success rates over 1024 episodes are **[measured]** with `tools/strict_play.py` and `tools/strict_score.py` (see [docs/03](03_strict_criterion.md) for the strict criterion).

| Scene | Policy → task | Official / strict success (1024 episodes) | What the video shows |
|---|---|---|---|
| A | policy fine-tuned from 00141 with the official sparse reward → 01132 | 0.981 / 0.000 | At the end the plug stands beside the socket body: 13.9 mm from the goal horizontally, Δz 0.6 mm. The mean keypoint error (13.9 mm) is below 15 mm and the height is within 0–58 mm (d_dis), so the check passes. |
| B | 01053 specialist → 01125 (shallow task, d_dis 9 mm) | 0.988 / 0.013 | From 0.2 s the plug rests on the socket 7.0 mm from the hole axis (hole radius 3.5 mm), Δz 5–7 mm, then falls from about 1.4 s. The check passed at that moment, and success is kept for the rest of the episode. |

Each scene is shown in two ways: an **Isaac Sim render** (5 s, real time, Isaac Sim 5.1 RTX, driver 580.178.04) and a **replay of recorded poses** (0.5× speed). The replay is not a renderer image: plug and socket poses recorded from Isaac Lab physics are drawn with the task meshes, together with the official region (green, radius 15 mm, height up to d_dis) and the strict region (red).

All four videos can also be played in the browser: [https://jeonghunkim1025-art.github.io/srsa-reproduction/videos.html](https://jeonghunkim1025-art.github.io/srsa-reproduction/videos.html)

## Scene A — plug standing beside the socket

### Isaac Sim render

![Scene A, Isaac Sim render](../figs/A_isaacsim_00141ft_to_01132.gif)

[mp4 file](../videos/A_isaacsim_00141ft_to_01132.mp4)

### Replay of recorded poses

![Scene A, pose replay](../figs/A_pose_replay_00141ft_to_01132.gif)

[mp4 file](../videos/A_pose_replay_00141ft_to_01132.mp4)

![Scene A, last frame of the render](../figs/false_success_A_isaacsim.png)

## Scene B — plug resting next to the hole of a shallow socket

### Isaac Sim render

![Scene B, Isaac Sim render](../figs/B_isaacsim_01053_to_01125.gif)

[mp4 file](../videos/B_isaacsim_01053_to_01125.mp4)

### Replay of recorded poses

![Scene B, pose replay](../figs/B_pose_replay_01053_to_01125.gif)

[mp4 file](../videos/B_pose_replay_01053_to_01125.mp4)

![Scene B, first official success in the replay](../figs/false_success_B_replay.png)

## Conditions

- Isaac Lab v2.3.0, Isaac Sim 5.1, SRSA commit `2bed3f7`, `fixed_asset_z_offset` 0.1435, episode length 5 s, deterministic actions.
- The videos show one environment each (A: env 9, B: env 14) out of 16 recorded; all 16 passed the official check in B and 15 of 16 in A.

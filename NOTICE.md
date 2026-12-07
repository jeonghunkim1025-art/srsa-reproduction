# Notice

The following files are adapted from third-party code and remain subject to the original BSD 3-Clause License and copyright notices.

| File | Origin |
|---|---|
| `tools/strict_play.py` | Isaac Lab `scripts/reinforcement_learning/rl_games/play.py` (v2.3.0), Copyright (c) The Isaac Lab Project Developers |
| `tools/srsa_strict/train_strict.py` | Isaac Lab / SRSA rl_games training script, Copyright (c) The Isaac Lab Project Developers |
| `tools/srsa_strict/assembly_strict_env.py` | Subclasses NVlabs/SRSA `AssemblySparseEnv` (no original code is included), Copyright (c) NVIDIA CORPORATION & AFFILIATES |

- The geometry values in `data/strict_geom.*` were computed from the meshes in NVlabs/SRSA `data/mesh`. The mesh files themselves are not included.
- No SRSA data (released checkpoints, meshes, transfer success table) is redistributed here. Please obtain these from [NVlabs/SRSA](https://github.com/NVlabs/SRSA).
- `retrieval_analysis/predictions/` holds outputs of the SRSA predictor retrained by us on the public transfer table. `data/transfer_30x30.tsv` holds our own measurements. Neither file contains values copied from the SRSA table.

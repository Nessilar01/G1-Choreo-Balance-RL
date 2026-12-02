#!/usr/bin/env bash
# Train one G1WholeBodyTracking policy (PPO, RSL-RL), 3000 iterations.
# Run from a mujoco_playground checkout that already has the reward patch applied (see ../patches).
# usage: bash train_one.sh <logdir> <motion.npz> <seed>
set -euo pipefail
LOGDIR=$1; MOTION=$2; SEED=${3:-0}

# The seed must be passed with --seed (it overrides any seed inside --overrides).
uv run --extra rl playground train rsl_rl \
  --env=G1WholeBodyTracking \
  --env_overrides="{\"trajectory_path\": \"$MOTION\"}" \
  --overrides='{"max_iterations": 3000}' \
  --seed="$SEED" \
  --logdir="$LOGDIR"

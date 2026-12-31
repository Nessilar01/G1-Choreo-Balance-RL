# G1 Choreo-Balance (RL)

**1st Place, Robot Coding Competition @ Bangkok 2026** (MIT Media Lab and Bangkok Bank), team of two.

![Team receiving the Robot Coding Competition Champion award](media/award.jpg)

| Real Unitree G1 | On stage at the event |
|---|---|
| ![G1 moving on the real robot](media/g1_real_robot.gif) | ![Team preparing the G1 on stage](media/stage.jpg) |

[Watch the clip](media/g1_real_robot.mp4). The robot is attached to a safety hoist.
The policy on the real robot comes from the competition final (23-joint G1). It is not one of the walk and dance variants compared below.
**All numbers are from simulation, except the table in the next section.**

## Real robot runs (18 Dec 2026)

Ten logged runs on a 23-joint Unitree G1 at 40 Hz. The first eight runs used a safety rope. We have no record of the safety setup for the last two. A full dance is 85.5 s.

| Policy | Full dance completed | Peak body rotation speed (rad/s) |
|---|---|---|
| `r2zl` (highest score in simulation) | 3 of 5 | 6.6 to 8.5 |
| `r2y` (almost no foot lift) | 4 of 5 | 2.9 to 4.4 |

- The other three runs stopped early. The logs do not record why, and one of them was probably stopped by the operator.
- This was not a controlled experiment. `r2y` was steadier, but it does not lift the foot as the reference motion does.
- `r2zl` was trained on a reference motion that the team modified.
- The policies ran through the public launcher [fjkrch/temple-r2-three-cycles](https://github.com/fjkrch/temple-r2-three-cycles), which is not our work.

Per-run table: [`final_round/runs_summary.csv`](final_round/runs_summary.csv), made from the robot logs with
[`final_round/summarize_real_runs.py`](final_round/summarize_real_runs.py). The raw logs are not included.

## Final-round code

[`final_round/`](final_round/) holds the training and test code of the team for the competition final, shared with the agreement of both members.

- [`train_fast.py`](final_round/train_fast.py): PPO on MuJoCo Warp with a policy that adds a learned correction to the reference pose. It contains the rewards, the domain randomization and the ONNX export.
- [`tools/`](final_round/tools/): `balance_ref.py` shifts the reference so that the body stays over the standing foot. The `r2_*.py` scripts test a policy under delay, sensor bias, start-pose errors and harder physics.
- [`launcher_changes/`](final_round/launcher_changes/): our only changes to the public launcher, which are the model hashes.

| Setting | `r2zl` | `r2y` |
|---|---|---|
| Parallel environments | 6,144 | 6,144 |
| Control rate | 40 Hz | 40 Hz |
| Command delay (`--delay`, `--delay2`) | 0.3, 0.2 | 0.3, 0.2 |
| Sensor delay (`--obs_delay`, `--obs_delay2`) | 0.4, 0.2 | 0.4, 0.2 |
| Randomization width (`--dr`) | 1.0 | 1.15 |
| Reference motion | modified with `balance_ref.py` | not modified |
| Foot-lift reward | yes | no |

The delay values are shares of the simulated robots. One step of delay is 25 ms.
About a third of the robots copied a Round 1 competition environment (`--tier_frac 0.35`), and those had no command delay.
The organizers sent our team these test settings as feedback after Round 1. The values themselves are not included here.
Each policy was trained in several stages, and these are the settings of the last stage, so one run with them does not reproduce the policy.
The code needs the organizers' competition kit, which is not included. The reference motions, the trained models and the organizers' test values are not included either.

## Reward experiment (simulation)

Balance recovery of a dancing Unitree G1 humanoid under external pushes.
We train whole-body motion-tracking policies with
[MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground)
(`G1WholeBodyTracking`, PPO via RSL-RL) and test how a change to the
`motion_global_root_pos` reward affects tracking error and survival under pushes.

- **RL training:** Waikoonnart Jariyasuthamkul (KMITL, Robotics and AI Engineering)
- **Benchmark and verification:** Preeyapat Pongthawepath. The benchmark harness
  (`eval/benchmark.py`) lives in the teammate's repository,
  <https://github.com/Calllmeprin/G1_choreo_balance>, and is **not copied here**.

## Scope

This repository holds only what is **not** in the teammate's repository: the reward patches, the
training command, TensorBoard curve readers, our multi-variant, two-seed benchmark summary, and the final-round code in `final_round/`. The benchmark
code and the baseline results are in <https://github.com/Calllmeprin/G1_choreo_balance>.

## Reward variants

All variants change only `motion_global_root_pos` in
`mujoco_playground/tasks/whole_body/tracking/task.py`.

| Variant | std | weight | Patch |
|---|---|---|---|
| baseline (upstream default) | 0.3 | 0.5 | none |
| `rootpos` | 0.15 | 1.0 | `patches/root_pos_std015_w1.patch` |
| `w1` | 0.3 | 1.0 | `patches/root_pos_w1_only.patch` |

The patches were made against the upstream `main` of mujoco_playground at the
time of our experiments (commit `e8fd2fb`).

## Reproduce

1. Clone mujoco_playground, check out the commit above, and apply one patch:
   `git apply patches/root_pos_w1_only.patch`
2. Obtain the motion data yourself (see *Data and license*), retarget/convert it to
   the `.npz` format the task expects.
3. Train: `bash scripts/train_one.sh <logdir> <motion.npz> <seed>` (run inside the checkout).
4. Benchmark with the teammate's `eval/benchmark.py` (from their repository, unchanged) using
   `--push_scales=0,0.5,1,1.5,2,3 --repeats=30 --impl=warp --device=cuda:0 --nworld=16`
   and `--checkpoints=baseline=<a.pt>,rootpos=<b.pt>,w1=<c.pt>`.
5. Turn `results.csv` into tables with the teammate's `tools/results_table.py`.

Setup used: 3000 PPO iterations per policy; two training seeds (0 and 1) per variant;
Warp GPU backend, 16 worlds, push scales 0 to 3.

## Results (summary)

Full tables: [`results/bench_summary.md`](results/bench_summary.md) (generated from the benchmark CSVs with a local script).
Mean anchor position error (m), averaged over 2 training seeds. Error is averaged over
worlds that survived, so compare it only where survival is similar.

Walk (10 s episodes, 256 episodes per setting):

| Variant | no push | x1 | x2 | x3 |
|---|---|---|---|---|
| baseline | 0.081 | 0.137 | 0.287 | 0.465 |
| rootpos | 0.232 | 0.297 | 0.516 | 0.788 |
| w1 | 0.043 | 0.087 | 0.178 | 0.299 |

Dance (first 20 s, 256 episodes per setting):

| Variant | no push | x1 | x2 | x3 |
|---|---|---|---|---|
| baseline | 0.055 | 0.109 | 0.253 | 0.431 |
| rootpos | 0.035 | 0.057 | 0.135 | 0.249 |
| w1 | 0.041 | 0.076 | 0.175 | 0.312 |

What the data support, and what it does not:

- The tracking-error ordering is the same for both training seeds in these runs:
  on walk, `w1` is lowest and `rootpos` is highest; on dance, `rootpos` has the lowest
  anchor error.
- Survival differences between variants are **not established**: confidence intervals
  overlap and results change between seeds.
- Only two training seeds per variant were run.
- GPU (Warp) evaluation is not bit-reproducible: re-running the same configuration and
  seeds changed survival by up to about 3 percentage points and anchor error by up to
  about 5 mm at the strongest push. These GPU results are reported separately and are
  not merged with the teammate's CPU numbers.

## Data and license

The motions come from the LAFAN1 dataset (Ubisoft La Forge), licensed
**CC BY-NC-ND 4.0**. The motion files (retargeted or not) and the trained checkpoints are
therefore **not included** in this repository, and `.gitignore` excludes them.
`results/checkpoints.sha256` lists the SHA-256 of the checkpoints we evaluated.

Credits: Unitree G1 robot model, MuJoCo Playground (Google DeepMind), RSL-RL, LAFAN1.

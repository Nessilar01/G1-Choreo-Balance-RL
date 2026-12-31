"""Safety proxies on Temple rollouts (the organizer's private safety check is unknown): per model,
torque demand = |kp*(target-q)-kd*qd| over the joint's actuator force limit, joint-limit margin, joint speed, target jerk.
MISSING FILE: official-like-R2.json, next to this script. It holds the organizer's test values, so it is not published.
Format: {"scenarios": [{"label", "friction", "gain", "mass", "noise_rad", "push", "roughness", "domain_seed", "terrain_seed",
optional "gyro_bias" (rad/s) and "latency" (sensor delay in ticks)}, ...]}
usage: ~/dance-r2/kit/.venv/bin/python tools/r2_safety.py model.onnx [...]"""
import pathlib, sys
from multiprocessing import Pool
import numpy as np, onnxruntime as ort, mujoco
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import r2_stress as S

NAMES = __import__("os").environ.get("SCEN", "Baseline,Randomized B,Hard,Severe").split(",")
SUITE = [s for s in __import__("json").load(open(pathlib.Path(__file__).with_name("official-like-R2.json")))["scenarios"] if s["label"] in NAMES]


def run(task):
    path, k, i = task
    sc, ref = SUITE[k], list(S.starts())[i]
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    rec, acts = [], []
    orig = mujoco.mj_step

    def step(model, data, *a):
        if not rec or True:
            j = model.actuator_trnid[:, 0]
            rec.append((np.abs(data.ctrl) / model.jnt_actfrcrange[j, 1], data.qpos[model.jnt_qposadr[j]].copy(), np.abs(data.qvel[model.jnt_dofadr[j]]), model.jnt_range[j].copy()))
        return orig(model, data, *a)
    mujoco.mj_step = step
    try:
        def infer(o):
            a = s.run(None, {"obs": o.astype(np.float32)})[0][0]; acts.append(a); return a
        item, _, _, _ = S.R.rollout(S.ASSET, S.C, ref, sc, infer)
    finally:
        mujoco.mj_step = orig
    tq = np.array([r[0] for r in rec]); q = np.array([r[1] for r in rec]); rng = rec[0][3]
    margin = np.degrees(np.minimum(q - rng[:, 0], rng[:, 1] - q)).min(0)
    return path, item["stop_reason"] == "clip_complete", tq.max(), np.percentile(tq, 99.9), (tq > 1).mean(), margin.min(), np.max([r[2] for r in rec]), float(np.abs(np.diff(np.array(acts), axis=0)).max())


if __name__ == "__main__":
    paths = sys.argv[1:]
    with Pool(8) as pool:
        out = pool.map(run, [(p, k, i) for p in paths for k in range(len(SUITE)) for i in range(4)])
    print(f"{'model':28s} finishes  peak_torque  p99.9  over_limit  min_joint_margin_deg  peak_speed  max_action_step")
    for p in paths:
        r = [x for x in out if x[0] == p]
        print(f"{pathlib.Path(p).name:28s} {sum(x[1] for x in r):2d}/{len(r)}      {max(x[2] for x in r):6.2f}   {np.mean([x[3] for x in r]):5.2f}   {100*np.mean([x[4] for x in r]):6.2f}%    {min(x[5] for x in r):8.2f}            {max(x[6] for x in r):6.2f}      {max(x[7] for x in r):6.2f}")

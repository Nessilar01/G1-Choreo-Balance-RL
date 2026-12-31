"""Deploy-abort proxies over the r2_stress cases x 4 starts: max |action|, max joint speed, tremor.
usage: ~/dance-r2/kit/.venv/bin/python tools/r2_deploy_metrics.py model.onnx [...]
limits (organizer deploy sample): |action| < 10, joint speed < 25 rad/s. tremor = RMS of joint_pos minus its 5-tick moving mean, deg (our definition)."""
import pathlib, sys
from multiprocessing import Pool
import numpy as np, onnxruntime as ort
import r2_stress as S
R = S.R

def run(task):
    path, name, i = task
    sc, slag, clag, bk = S.CASES[name]
    ref = list(S.starts())[i]
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(7)
    bias = np.zeros(80, np.float32)
    bias[0:3], bias[3:6], bias[11:34] = rng.choice([-1, 1], 3) * .1 * bk, rng.choice([-1, 1], 3) * .05 * bk, rng.choice([-1, 1], 23) * .03 * bk
    seen, acts, jp, jv, last = [], [], [], [], np.zeros(23, np.float32)
    def infer(o):
        nonlocal last
        o = o + bias; seen.append(o.copy())
        o[0, S.SENSOR] = seen[max(0, len(seen) - 1 - slag)][0, S.SENSOR]
        o[0, 57:80] = last
        jp.append(o[0, 11:34].copy()); jv.append(o[0, 34:57].copy())
        last = s.run(None, {"obs": o.astype(np.float32)})[0][0]
        acts.append(last)
        return acts[max(0, len(acts) - 1 - clag)]
    item, _, _, _ = R.rollout(S.ASSET, S.C, ref, sc, infer)
    a, v, p = np.abs(np.array(acts)), np.abs(np.array(jv)), np.array(jp)
    k = np.ones(5) / 5
    tr = np.array([p[:, j] - np.convolve(p[:, j], k, "same") for j in range(23)])[:, 2:-2]
    return path, name, a.max(), v.max(), np.degrees(np.sqrt((tr ** 2).mean())), item["stop_reason"] == "clip_complete"

if __name__ == "__main__":
    paths = [str(pathlib.Path(p).resolve()) for p in sys.argv[1:]]
    with Pool(8) as pool:
        out = pool.map(run, [(p, n, i) for p in paths for n in S.CASES for i in range(4)])
    for p in paths:
        r = [x for x in out if x[0] == p]
        w = max(r, key=lambda x: x[2]); w2 = max(r, key=lambda x: x[3])
        print(f"{pathlib.Path(p).name}: max|action| {max(x[2] for x in r):.2f} ({w[1]})  max joint speed {max(x[3] for x in r):.1f} rad/s ({w2[1]})  "
              f"tremor mean {np.mean([x[4] for x in r]):.3f} deg  finished {sum(x[5] for x in r)}/{len(r)}  "
              f"{'OK' if max(x[2] for x in r) < 10 and max(x[3] for x in r) < 25 else 'ABORT-RISK'}")

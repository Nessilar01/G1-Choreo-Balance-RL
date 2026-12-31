"""Start-pose error test: every joint of the initial pose is offset by +-DEG degrees (random sign), baseline env.
usage: DEG=6 SEEDS=4 ~/dance-r2/kit/.venv/bin/python tools/r2_startpose.py model.onnx [...]"""
import copy, os, pathlib, sys
from multiprocessing import Pool
import numpy as np, onnxruntime as ort
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import r2_stress as S

DEG, SEEDS = float(os.environ.get("DEG", "6")), int(os.environ.get("SEEDS", "4"))
ARMKNEE = os.environ.get("ONLY")  # "arms" -> shoulders/elbows/knees only


def run(task):
    path, i, j = task
    ref, c = copy.deepcopy(list(S.starts())[i]), copy.deepcopy(S.C)
    rng = np.random.default_rng(100 + j)
    d = np.deg2rad(DEG) * rng.choice([-1, 1], 23)
    if ref.get("offset", 0):
        q = np.array(ref["initial"]["qpos"], float); q[7:] += d; ref["initial"]["qpos"] = q
    else:
        c["reset"]["joint_rad"] = list(np.array(c["reset"]["joint_rad"]) + d)
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    sc = dict(S.P["Baseline"])
    item, _, _, raw = S.R.rollout(S.ASSET, c, ref, sc, lambda o: s.run(None, {"obs": o.astype(np.float32)})[0][0])
    lift = [r["right_sole_height_m"] for r in raw if "right_sole_height_m" in r]
    return path, i, item, (max(lift) * 100 if lift else 0)


if __name__ == "__main__":
    paths = sys.argv[1:]
    with Pool(8) as pool:
        out = pool.map(run, [(p, i, j) for p in paths for i in range(4) for j in range(SEEDS)])
    for p in paths:
        r = [x for x in out if x[0] == p]
        st = [x for x in r if x[1] == 0]
        print(f"DEG {DEG:>4} {pathlib.Path(p).name:24s} finished {sum(x[2]['stop_reason']=='clip_complete' for x in r)}/{len(r)}"
              f" technical {np.mean([x[2]['technical'] for x in r]):.2f}  standing-start lift>=3cm {sum(x[3]>=3 for x in st)}/{len(st)}"
              f" median lift {np.median([x[3] for x in st]):.1f}cm")

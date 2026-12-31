"""Temple stress suite on the official rollout: conditions harsher than practice.json.
usage: ~/dance-r2/kit/.venv/bin/python tools/r2_stress.py model.onnx [...]   (finishes out of 4 starts)"""
import json, os, pathlib, sys
from multiprocessing import Pool
import numpy as np, onnxruntime as ort
KIT = pathlib.Path(os.environ.get("T05_KIT", pathlib.Path.home() / "dance-r2/kit"))
sys.path.insert(0, str(KIT))
import runner as R
C, REF = json.load(open(KIT / "interface.json")), json.load(open(KIT / "reference-R2.json"))
P = {s["label"]: s for s in json.load(open(KIT / "practice.json"))["scenarios"]}
ASSET = (KIT / "assets/unitree/g1_23dof.xml").resolve()
SENSOR = np.r_[0:6, 11:57]
HARD = dict(P["Practice B"], friction=.5, gain=.78, push=.4, noise_rad=.028, roughness=.025, mass=1.12)
# name: (scenario, sensor lag ticks, command lag ticks, bias k)
CASES = {"practiceB": (P["Practice B"], 0, 0, 0), "sensor1": (P["Sensor delay"], 0, 0, 0),
         "sensor2": (dict(P["Sensor delay"], sensor_lag=0), 2, 0, 0), "sensor3": (dict(P["Sensor delay"], sensor_lag=0), 3, 0, 0),
         "cmd1": (P["Practice A"], 0, 1, 0), "cmd2": (P["Practice A"], 0, 2, 0),
         "bias": (P["Practice A"], 0, 0, 1), "hard": (HARD, 0, 0, 0), "hard+s1+c1": (HARD, 1, 1, .5),
         "stance1.5": (dict(P["Entry stance"], entry_scale=1.5), 0, 0, 0), "stance2": (dict(P["Entry stance"], entry_scale=2.0), 0, 0, 0),
         "support2x": (dict(P["Support transfer"], support_fraction=.1, transition_dv=.12, entry_scale=.5), 0, 0, 0)}


def starts():
    yield REF
    for p in REF["pose_starts"]:
        t = p["tick"]
        yield dict(REF, initial=p, offset=t, **{k: REF[k][t:] for k in ("joints", "stance", "base_up")})


def run(task):
    path, name, i = task
    sc, slag, clag, bk = CASES[name]
    ref = list(starts())[i]
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(7)
    bias = np.zeros(80, np.float32)
    bias[0:3], bias[3:6], bias[11:34] = rng.choice([-1, 1], 3) * .1 * bk, rng.choice([-1, 1], 3) * .05 * bk, rng.choice([-1, 1], 23) * .03 * bk
    seen, acts, last = [], [], np.zeros(23, np.float32)

    def infer(o):
        nonlocal last
        o = o + bias
        seen.append(o.copy())
        o[0, SENSOR] = seen[max(0, len(seen) - 1 - slag)][0, SENSOR]
        o[0, 57:80] = last  # the policy's own last output, even when the robot gets an older command
        last = s.run(None, {"obs": o.astype(np.float32)})[0][0]
        acts.append(last)
        return acts[max(0, len(acts) - 1 - clag)]
    item, _, _, raw = R.rollout(ASSET, C, ref, sc, infer)
    lift = [r["right_sole_height_m"] for r in raw if "right_sole_height_m" in r]
    return path, name, ref.get("offset", 0), item["stop_reason"] == "clip_complete", item["completed_frames"], lift


if __name__ == "__main__":
    paths = sys.argv[1:]
    with Pool(8) as pool:
        out = pool.map(run, [(p, n, i) for p in paths for n in CASES for i in range(4)])
    for p in paths:
        rows = [r for r in out if r[0] == p]
        print(f"\n{pathlib.Path(p).name}: finished {sum(r[3] for r in rows)}/{len(rows)}")
        for n in CASES:
            rs = [r for r in rows if r[1] == n]
            lift = next((r[5] for r in rs if r[2] == 0 and r[5]), [])
            print(f"  {n:12s} {sum(r[3] for r in rs)}/4  falls {[(r[2], round(r[4] / 40, 2)) for r in rs if not r[3]]}"
                  f"  right sole 7-9s cm min {min(lift, default=0) * 100:.1f} med {np.median(lift or [0]) * 100:.1f}")

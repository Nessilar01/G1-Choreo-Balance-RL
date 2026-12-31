"""Official-like suite (R1 hidden env values on Temple): per-model finishes, technical and right-foot lift.
MISSING FILE: official-like-R2.json, next to this script. It holds the organizer's test values, so it is not published.
Format: {"scenarios": [{"label", "friction", "gain", "mass", "noise_rad", "push", "roughness", "domain_seed", "terrain_seed",
optional "gyro_bias" (rad/s) and "latency" (sensor delay in ticks)}, ...]}
usage: ~/dance-r2/kit/.venv/bin/python tools/[SEEDS=5] r2_official.py model.onnx [...]"""
import json, os, pathlib, sys
from multiprocessing import Pool
import numpy as np, onnxruntime as ort
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import r2_stress as S

SEEDS = int(os.environ.get("SEEDS", "1"))  # >1: extra random draws of every environment (falls in Extreme are chaotic)
SCALE = float(os.environ.get("SCALE", "1"))  # multiplies every environment's distance from Baseline (friction 0.9, gain 1, mass 1, others 0)
SUITE = json.load(open(pathlib.Path(__file__).with_name("official-like-R2.json")))["scenarios"]


def run(task):
    path, k, i, j = task
    sc, ref = dict(SUITE[k]), list(S.starts())[i]
    if SCALE != 1:
        sc["friction"] = max(0.08, 0.9 - SCALE * (0.9 - sc["friction"]))
        for key in ("gain", "mass"):
            sc[key] = 1 + SCALE * (sc[key] - 1)
        for key in ("noise_rad", "push", "roughness", "gyro_bias"):
            sc[key] = sc.get(key, 0) * SCALE
        sc["latency"] = int(round(sc.get("latency", 0) * SCALE))
    sc["push"] = sc.get("push", 0) * float(os.environ.get("PUSHMUL", "1"))
    sc["domain_seed"] += 1009 * j
    sc["terrain_seed"] += 1013 * j
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(sc["domain_seed"] % 2**32 + i)
    bias = np.zeros(80, np.float32); bias[0:3] = rng.uniform(-1, 1, 3) * sc.get("gyro_bias", 0)
    seen, lag = [], sc.get("latency", 0)

    def infer(o):
        seen.append(o + bias)
        x = seen[-1].copy()
        x[0, S.SENSOR] = seen[max(0, len(seen) - 1 - lag)][0, S.SENSOR]
        return s.run(None, {"obs": x.astype(np.float32)})[0][0]
    item, _, _, raw = S.R.rollout(S.ASSET, S.C, ref, sc, infer)
    lift = [r["right_sole_height_m"] for r in raw if "right_sole_height_m" in r]
    return path, k, ref.get("offset", 0), item, lift


if __name__ == "__main__":
    paths = sys.argv[1:]
    with Pool(8) as pool:
        out = pool.map(run, [(p, k, i, j) for p in paths for k in range(len(SUITE)) for i in range(4) for j in range(SEEDS)])
    for p in paths:
        rows = [r for r in out if r[0] == p]
        done = sum(r[3]["stop_reason"] == "clip_complete" for r in rows)
        keys = rows[0][3]["metrics"]
        lifted = [max(r[4]) * 100 for r in rows if r[2] == 0 and r[4]]
        print(f"\n{pathlib.Path(p).name}: finished {done}/{len(rows)}  technical {np.mean([r[3]['technical'] for r in rows]):.2f}  "
              + " ".join(f"{k} {np.mean([r[3]['metrics'][k] for r in rows]):.2f}" for k in keys)
              + f"  lift>=3cm standing {sum(v >= 3 for v in lifted)}/{len(lifted)}")
        print("  falls:", [(SUITE[r[1]]["label"], r[2], round(r[3]["completed_frames"] / 40, 1)) for r in rows if r[3]["stop_reason"] != "clip_complete"])

"""Summarize real-robot dance logs (dance-*.npz) into one CSV row per run.

usage: python summarize_real_runs.py LOG_DIR [LOG_DIR ...] [--out runs_summary.csv]

The launcher writes one .npz per session. Each row of its arrays is one 40 Hz control tick:
  model_sha256             SHA-256 of the ONNX policy the launcher loaded
  run, frame               run number inside the session, tick number inside the run
  read_time_s, sent_time_s monotonic clock (seconds since boot, NOT a date)
  gyro (3)                 body angular velocity, rad/s
  quat (4)                 body orientation, w x y z
  q, dq, action, target    23 joints each
Files that appear in several folders (copied folders) are counted once, by content hash.
"""
import argparse
import csv
import hashlib
import pathlib
from datetime import datetime, timedelta, timezone

import numpy as np

# The policy name comes from the hash stored inside the log, never from the folder name.
POLICIES = {
    "d900c4be05e3c9cf50e76dd699fe767848b637129db2f9282a63ec11ceabfe10": "r2zl",
    "83e4fa29b088f10a8f38200ae8585b5d809eb8859e42f16da9da6a81692ab274": "r2y",
}
FULL_FRAMES = 3420  # 85.5 s at 40 Hz: 0-30.5 s once, then 3-30.5 s twice
LOCAL = timezone(timedelta(hours=7))  # Bangkok
FIELDS = ["file", "run", "policy", "policy_source", "start_time", "log_saved_at", "frames", "rate_hz",
          "duration_s", "full_dance", "peak_body_rate_rad_s", "peak_body_rate_time_s",
          "max_tilt_deg", "tilt_at_last_frame_deg"]


def summarize(path):
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    sha = str(d["model_sha256"])
    # The file name is time.time_ns() at SAVE time (after the standing hold and damping).
    # The logs hold no wall-clock start time, so start_time stays empty.
    saved = datetime.fromtimestamp(int(path.stem.split("-")[1]) / 1e9, LOCAL)
    for run in np.unique(d["run"]):
        k = d["run"] == run
        frame, t = d["frame"][k], d["read_time_s"][k]
        if not np.array_equal(frame, np.arange(len(frame))):
            raise SystemExit(f"{path.name} run {run}: frames are missing or out of order")
        rate = (len(t) - 1) / (t[-1] - t[0])
        speed = np.linalg.norm(d["gyro"][k], axis=1)
        q = d["quat"][k] / np.linalg.norm(d["quat"][k], axis=1, keepdims=True)
        # angle between the body z axis and vertical; heading does not matter
        tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1, 1)))
        yield {
            "file": path.stem, "run": int(run), "policy": POLICIES.get(sha, ""),
            "policy_source": f"model_sha256 in log = {sha[:8]}", "start_time": "",
            "log_saved_at": saved.strftime("%Y-%m-%d %H:%M:%S%z"), "frames": len(frame),
            "rate_hz": f"{rate:.2f}", "duration_s": f"{t[-1] - t[0] + 1 / rate:.2f}",
            "full_dance": "yes" if len(frame) == FULL_FRAMES else "no",
            "peak_body_rate_rad_s": f"{speed.max():.2f}", "peak_body_rate_time_s": f"{t[speed.argmax()] - t[0]:.1f}",
            "max_tilt_deg": f"{tilt.max():.1f}", "tilt_at_last_frame_deg": f"{tilt[-1]:.1f}",
        }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log_dir", nargs="+", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("runs_summary.csv"))
    args = ap.parse_args()
    unique = {}
    for folder in args.log_dir:
        for path in sorted(folder.glob("dance-*.npz")):
            unique.setdefault(hashlib.sha256(path.read_bytes()).hexdigest(), path)
    rows = [row for path in sorted(unique.values(), key=lambda p: p.stem) for row in summarize(path)]
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(unique)} unique files, {len(rows)} runs -> {args.out}")
    for name in sorted({r["policy"] for r in rows}):
        r = [x for x in rows if x["policy"] == name]
        peak = [float(x["peak_body_rate_rad_s"]) for x in r]
        print(f"{name or 'unknown policy'}: full dance {sum(x['full_dance'] == 'yes' for x in r)}/{len(r)}, "
              f"peak body rate {min(peak):.1f}-{max(peak):.1f} rad/s")


if __name__ == "__main__":
    main()

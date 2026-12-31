"""Make the single-support parts of the Temple reference statically balanceable: lean the body over the
stance foot with opposite ankle/hip offsets (pelvis orientation unchanged). Training target only.
usage: ~/dance-r2/kit/.venv/bin/python tools/balance_ref.py OUT.json"""
import json, sys
import mujoco as m, numpy as np
sys.path.insert(0, "tools")
import r2_stress as S

md = S.R.scene(S.ASSET, S.P["Baseline"]); d = m.MjData(md)
qa = md.jnt_qposadr[md.actuator_trnid[:, 0]]
lim = md.jnt_range[md.actuator_trnid[:, 0]]
feet = [m.mj_name2id(md, m.mjtObj.mjOBJ_BODY, f"{x}_ankle_roll_link") for x in ("left", "right")]
spheres = [[g for g in range(md.ngeom) if md.geom_bodyid[g] == f and md.geom_type[g] == m.mjtGeom.mjGEOM_SPHERE] for f in feet]
LEG = [dict(hp=0, hr=1, ap=4, ar=5), dict(hp=6, hr=7, ap=10, ar=11)]
TARGET_FWD, TARGET_LAT = 0.025, 0.012  # how far off the sole centre the CoM may stay (m)


def com_rel(q, up, side):
    up = np.array(up) / np.linalg.norm(up)
    ax, an = np.cross([0, 0, 1], up), float(np.arccos(np.clip(up[2], -1, 1)))
    quat = np.array([1.0, 0, 0, 0])
    if an > 1e-6:
        m.mju_axisAngle2Quat(quat, ax / np.linalg.norm(ax), an)
    d.qpos[:3], d.qpos[3:7], d.qpos[qa] = [0, 0, 1], quat, q
    m.mj_forward(md, d)
    centre = d.geom_xpos[spheres[side]].mean(0)
    return ((d.subtree_com[1] - centre) @ d.xmat[feet[side]].reshape(3, 3))[:2]


def shift(q, side, pitch, roll):
    q = q.copy(); j = LEG[side]
    q[j["ap"]] += pitch; q[j["hp"]] -= pitch
    q[j["ar"]] += roll; q[j["hr"]] -= roll
    return np.clip(q, lim[:, 0], lim[:, 1])


def solve(q, up, side):
    x = np.zeros(2)
    for _ in range(15):
        c = com_rel(shift(q, side, *x), up, side)
        err = c - np.clip(c, [-TARGET_FWD, -TARGET_LAT], [TARGET_FWD, TARGET_LAT])
        if np.abs(err).max() < 2e-3:
            break
        J = np.stack([(com_rel(shift(q, side, *(x + e)), up, side) - c) / 1e-3 for e in np.eye(2) * 1e-3], 1)
        x = np.clip(x - np.linalg.solve(J.T @ J + 1e-3 * np.eye(2), J.T @ err), -0.5, 0.5)
    return x


ref = S.REF
Q, st, T = np.array(ref["joints"]), ref["stance"], len(ref["joints"])
X = np.full((T, 2, 2), np.nan)  # per tick, per leg: (pitch, roll) offset
for k in range(T):
    if st[k][0] != st[k][1]:
        side = 0 if st[k][0] else 1
        X[k] = 0
        X[k, side] = solve(Q[k], ref["base_up"][k], side)
# ramps: 0.6 s before and after a single-support run the weight moves with both legs still down
single = ~np.isnan(X[:, 0, 0])
F = np.nan_to_num(X)
R = 24
for k in range(T):
    if not single[k]:
        near = [(abs(i - k), i) for i in range(max(0, k - R), min(T, k + R + 1)) if single[i]]
        if near:
            dist, i = min(near)
            side = 0 if st[i][0] else 1
            w = 0.5 - 0.5 * np.cos(np.pi * (1 - dist / (R + 1)))
            F[k] = w * F[i, side]
# smooth so the joint targets never jump
kern = np.hanning(17); kern /= kern.sum()
F = np.stack([np.stack([np.convolve(F[:, s, a], kern, "same") for a in range(2)], 1) for s in range(2)], 1)
out = Q.copy()
for k in range(T):
    for s in range(2):
        out[k] = shift(out[k], s, *F[k, s])
for t in (240, 320, 400, 500):
    side = 0 if st[t][0] else 1
    print("tick", t, "CoM off centre cm before", (com_rel(Q[t], ref["base_up"][t], side) * 100).round(1),
          "after", (com_rel(out[t], ref["base_up"][t], side) * 100).round(1))
print("max change deg", np.degrees(np.abs(out - Q)).max().round(1), "max step deg/tick", np.degrees(np.abs(np.diff(out, axis=0))).max().round(2))
json.dump(dict(ref, joints=out.tolist()), open(sys.argv[1], "w"))

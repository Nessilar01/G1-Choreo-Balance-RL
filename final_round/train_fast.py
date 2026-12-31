"""PPO on MuJoCo Warp against the organizer's scene, observation and score (kit/runner.py).

Policy = reference pose looked up from the clock in obs + an MLP residual. The lookup is
inside the ONNX, so the submitted file needs only the 80-d obs.

Publication copy: numbers that belong to the organizer (--tier_frac environments, --entry offsets) were
moved out to organizer_values.json, which is not published. Nothing else in the logic changed.
"""
import argparse, json, math, os, pathlib, subprocess, sys, time

import mujoco
import mujoco_warp as mjw
import numpy as np
import onnx
import torch
import warp as wp
from onnx import TensorProto as T, helper as H, numpy_helper

ROOT = pathlib.Path(__file__).resolve().parent
KIT = pathlib.Path(os.environ.get("T05_KIT", ROOT / "kit")).resolve()  # Round 2: T05_KIT=~/dance-r2/kit
sys.path.insert(0, str(KIT))
import runner as R  # noqa: E402  organizer evaluator: single source of constants

ap = argparse.ArgumentParser()
ap.add_argument("--envs", type=int, default=4096)
ap.add_argument("--iters", type=int, default=4000)
ap.add_argument("--out", default="runs/a")
ap.add_argument("--resume", default=None)
ap.add_argument("--export", default=None, help="only write the ONNX policy of --resume to this path, then exit")
ap.add_argument("--std0", type=float, default=0.0, help="on resume, reset the exploration std to this (learn a new move); 0 = keep")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--eval_every", type=int, default=100)
ap.add_argument("--dr", type=float, default=1.0, help="domain randomization width")
ap.add_argument("--delay", type=float, default=0.0, help="fraction of worlds whose applied action lags the policy output by one control tick")
ap.add_argument("--open_frac", type=float, default=0.0, help="fraction of worlds with the opening-move failure mix: low friction, heavy mass, rough floor, push and weak actuators together")
ap.add_argument("--xtr_frac", type=float, default=0.0, help="fraction of worlds where each factor is independently pushed far past the practice range (push 0.45-0.75, gain 0.5-0.7, rough 0.035-0.055, noise 0.03-0.06, friction 0.25-0.4, mass 1.15-1.35)")
ap.add_argument("--act_rate", type=float, default=0.0, help="shaping penalty W * mean((a_t - a_{t-1})^2) on raw actions: smoother, less buzz under sensor noise (artistry, real robot); 0 = off")
ap.add_argument("--obs_bias", type=float, default=0.0, help="constant per-episode sensor bias, scale S: gyro +-0.1S rad/s, projected gravity +-0.05S (~3 deg), joint position +-0.03S rad, in 60% of worlds; 0 = off")
ap.add_argument("--tight", type=float, default=0.0, help="extra shaping W for very small joint error (~2 deg) and torso tilt (~2 deg), for a scorer stricter than practice; 0 = off")
ap.add_argument("--delay3", type=float, default=0.0, help="fraction of the 2-tick delayed worlds whose command is 3 ticks late")
ap.add_argument("--tight_sc", type=float, default=2.5, help="error scale (deg) of the joint term of --tight; large (e.g. 12) keeps a gradient when error is 7 deg, e.g. a lift that is not followed")
ap.add_argument("--swing_w", type=float, default=0.0, help="weight of a separate right knee + right hip-pitch tracking reward exp(-|err deg|/swing_sc), not averaged with other joints, on ticks --swing_win; 0 = off")
ap.add_argument("--swing_sc", type=float, default=25.0, help="L1-exp scale (deg) of --swing_w")
ap.add_argument("--swing_win", type=int, nargs=2, default=[160, 480], metavar=("A", "B"), help="ticks of --swing_w (default 4-12 s)")
ap.add_argument("--slip_w", type=float, default=0.0, help="weight of dense foot-slip shaping exp(-speed_cm_s/3) on feet in wanted stance (score is flat below 3 cm/s); 0 = off")
ap.add_argument("--tight_win", type=int, nargs=2, default=None, metavar=("A", "B"), help="apply --tight only on ticks [A, B) (e.g. 200 520 = the weight transfer and lift, 5-13 s)")
ap.add_argument("--slack", type=float, default=0.0, help="degrees of joint/tilt error the tracking shaping ignores; the official joint and tilt terms are full up to 5 deg")
ap.add_argument("--fall_pen", type=float, default=0.0, help="extra reward subtracted on the step a world falls")
ap.add_argument("--ref", default="reference-R1.json", help="reference clip in the kit folder (Round 2: reference-R2.json)")
ap.add_argument("--seg", type=int, default=0, help="specialist: only practise the clip from tick 0 up to this tick")
ap.add_argument("--delay2", type=float, default=0.0, help="fraction of delayed worlds whose command lag is 2 ticks instead of 1")
ap.add_argument("--pose_frac", type=float, default=0.3, help="share of non-buffer resets that begin at a mid-routine pose start (falls in their first 40 ticks never reach the failure buffer)")
ap.add_argument("--lift", type=float, default=0.0, help="weight of the raised-foot shaping: on single-support frames, follow the reference's right-minus-left ankle height and keep the swing foot off the floor")
ap.add_argument("--lift_cap", type=float, default=1.0, help="cap (m) on the foot-height difference the --lift reward follows: low lift that still unloads the foot")
ap.add_argument("--lift_term", type=float, default=0.0, help="end the episode (as a fall) when the reference foot-height difference exceeds this (m) and the robot lags it by more than this; 0 = off")
ap.add_argument("--up_fix", action="store_true", help="compare tilt heading-free (gravity in base frame): base_up is a world vector at the reference's own heading (~124 deg), the standing reset faces 0")
ap.add_argument("--obs_delay2", type=float, default=0.0, help="fraction of the sensor-delayed worlds whose sensors are two ticks old")
ap.add_argument("--fric_lo", type=float, default=0.0, help="fraction of worlds with floor friction U(0.17, 0.3)")
ap.add_argument("--push_lift", type=float, default=0.0, help="chance per pass through ticks 200-300 (weight transfer to the left leg) of an extra 0.3-0.5 m/s push; also replays buffer states from ticks 150-240 more often")
ap.add_argument("--tier_scale", type=float, default=1.0, help="with --tier_frac: each tier world multiplies its distance from the nominal environment by U(1, S) (latency capped at 2 ticks)")
ap.add_argument("--tier_frac", type=float, default=0.0, help="fraction of worlds that copy a whole Round 1 official hidden environment (Hard/Severe/Extreme, +-10%): friction, gain, mass, noise, push, bumps, gyro bias and sensor delay together")
ap.add_argument("--entry", type=float, default=0.0, help="R2 Entry stance: max scale of runner.temple_entry's arm/knee offset at reset (kit uses 1.0 standing, 0.18x at pose starts)")
ap.add_argument("--support", type=float, default=0.0, help="R2 Support transfer: max upward force at the base as a fraction of weight, fading over the first 20 ticks; also a lateral nudge of up to 0.12 m/s at ticks 12 and 152")
ap.add_argument("--obs_delay", type=float, default=0.0, help="fraction of worlds whose sensors (gyro, gravity, joints) are one tick old")
ap.add_argument("--qvel_scale", type=float, default=0.0, help="per-world joint-velocity sensor scale drawn from 1 +/- this")
ap.add_argument("--graph", type=int, default=1, help="replay the physics substeps as one CUDA graph (0 = plain Python loop)")
args = ap.parse_args()
OUT = ROOT / args.out
OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(args.seed)
dev = "cuda:0"
torch.set_float32_matmul_precision("high")
N = args.envs

ref = R.read(KIT / args.ref)
TICKS = len(ref["joints"])
SEG = args.seg or TICKS
t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)
DEF, SCALE, KP, KD = t(R.DEFAULT), t(R.SCALE), t(R.KP), t(R.KD)
Q = t(ref["joints"])
STANCE = t(ref["stance"])
UP = t(ref["base_up"])
STANCE_PER_FRAME = float(STANCE.sum() / TICKS)



def ahead(x, k):
    return x[torch.clamp(torch.arange(TICKS, device=dev) + k, max=TICKS - 1)]


# reference features per tick; first 23 columns are the residual base (raw action units)
FEAT = torch.cat([(ahead(Q, 1) - DEF) / SCALE]
                 + [ahead(Q, k) - DEF for k in (4, 10, 20, 32)]
                 + [ahead(STANCE, k) for k in (1, 6, 12, 20, 32)]
                 + [ahead(UP, k) for k in (1, 20)], 1)
NF = FEAT.shape[1]

# ---------------- simulator ----------------
ROUGH = 0.022  # tallest bump; the practice suite tops out at 0.016, private seeds are unknown
scene = dict(friction=0.9, roughness=ROUGH, terrain_seed=10)
mjm = R.scene(R.ASSETS / "g1_23dof.xml", scene)
joints = mjm.actuator_trnid[:, 0]
assert list(mjm.jnt_qposadr[joints]) == list(range(7, 30))  # actuator order == qpos order
LIM = t(mjm.jnt_range[joints])
FRC = t(mjm.jnt_actfrcrange[joints])
bid = lambda n: mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, n)
FEET = [bid("left_ankle_roll_link"), bid("right_ankle_roll_link")]
TORSO, BASE = bid("torso_link"), int(mjm.jnt_bodyid[0])
patch = [i for i in range(mjm.ngeom) if (mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("patch_")]
PATCH_T = torch.tensor(patch, dtype=torch.long, device=dev)

wp.init()
with wp.ScopedDevice(dev):
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=N, nconmax=48, naccdmax=12 * N, njmax=250)

    def expand(name, dtype):
        a = np.asarray(getattr(mjm, name))
        arr = wp.array(np.broadcast_to(a, (N,) + a.shape).astype(np.float32).copy(), dtype=dtype)
        setattr(m, name, arr)
        return wp.to_torch(arr)

    friction = expand("geom_friction", wp.vec3)
    mass = expand("body_mass", float)
    inertia = expand("body_inertia", wp.vec3)
    gpos = expand("geom_pos", wp.vec3)

T_ = wp.to_torch
qpos, qvel, ctrl = T_(d.qpos), T_(d.qvel), T_(d.ctrl)
xfrc = T_(d.xfrc_applied)
xpos = T_(d.xpos)


def _ref_foot_dz():
    """Reference right-minus-left ankle height per tick, by forward kinematics with the reference tilt."""
    md = mujoco.MjData(mjm)
    ids = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, f"{s_}_ankle_roll_link") for s_ in ("left", "right")]
    qa_ = mjm.jnt_qposadr[mjm.actuator_trnid[:, 0]]
    out = []
    for q_, up in zip(ref["joints"], ref["base_up"]):
        up = np.array(up) / np.linalg.norm(up)
        axis, ang = np.cross([0, 0, 1], up), float(np.arccos(np.clip(up[2], -1, 1)))
        quat = np.array([1.0, 0, 0, 0])
        if ang > 1e-6:
            mujoco.mju_axisAngle2Quat(quat, axis / np.linalg.norm(axis), ang)
        md.qpos[:3], md.qpos[3:7], md.qpos[qa_] = [0, 0, 1], quat, q_
        mujoco.mj_forward(mjm, md)
        out.append(md.xpos[ids[1], 2] - md.xpos[ids[0], 2])
    return out, ids


REF_DZ, ANKLE_IDS = _ref_foot_dz()
REF_DZ = t(REF_DZ)
xquat, cvel, subcom = T_(d.xquat), T_(d.cvel), T_(d.subtree_com)


def up_of(body):
    """Third column of the body rotation matrix (its z axis in world)."""
    w, x, y, z = xquat[:, body].unbind(1)
    return torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], 1)
mass0, inertia0, gpos0 = mass[0].clone(), inertia[0].clone(), gpos[0].clone()
GP0_Z = gpos0[PATCH_T, 2]
geom_body = torch.tensor(mjm.geom_bodyid, device=dev, dtype=torch.long)
floor_geoms = torch.nonzero(geom_body == 0).flatten()
foot_of_body = torch.full((mjm.nbody,), -1, device=dev, dtype=torch.long)
foot_of_body[FEET[0]], foot_of_body[FEET[1]] = 0, 1


def u(lo, hi, shape):
    return lo + (hi - lo) * torch.rand(shape, device=dev)


gain, noise, push, fric, rough, sup = (torch.zeros(N, device=dev) for _ in range(6))


def put(x, v, mk):
    x.copy_(torch.where(mk.view(-1, *[1] * (x.dim() - 1)), v, x))


# Round 1 official hidden envs: friction, gain, mass, noise, push, roughness, gyro bias, sensor delay (ticks)
# MISSING FILE: organizer_values.json, next to this script. It holds the organizer's numbers, so it is not published.
# Format: {"tiers": [3 rows (Hard, Severe, Extreme) x 8 columns in the order above],
#          "entry_delta_rad": [23 start-pose joint offsets in rad, in actuator order]}
# Only --tier_frac and --entry use it; without the file those two flags stop with an error.
_org_file = ROOT / "organizer_values.json"
ORG = json.loads(_org_file.read_text()) if _org_file.exists() else {}
if (args.tier_frac > 0 or args.entry > 0) and not ORG:
    sys.exit("--tier_frac and --entry need organizer_values.json (not published)")
TIER = torch.tensor(ORG.get("tiers", [[0.0] * 8] * 3), device=dev)
TIER_W = torch.tensor([1.0, 1.0, 2.0], device=dev)


def randomize(mk):
    """Wider than the public practice suite; a tenth of the worlds are nominal."""
    n = N
    put(dly, torch.rand(n, device=dev) < args.delay, mk)
    put(dly2, dly & (torch.rand(n, device=dev) < args.delay2), mk)
    put(dly3, dly2 & (torch.rand(n, device=dev) < args.delay3), mk)
    put(odly, torch.rand(n, device=dev) < args.obs_delay, mk)
    put(odly2, odly & (torch.rand(n, device=dev) < args.obs_delay2), mk)
    put(sup, u(0, args.support, n), mk)
    put(vsc, 1 + (2 * torch.rand(n, device=dev) - 1) * args.qvel_scale, mk)
    if args.obs_bias > 0:
        b_ = (2 * torch.rand(n, 29, device=dev) - 1) * args.obs_bias * (torch.rand(n, 1, device=dev) < 0.6)
        put(bias, b_ * BIAS_S, mk)
    nom = torch.rand(n, device=dev) < 0.1
    tm = (torch.rand(n, device=dev) < args.tier_frac) & ~nom
    ti = torch.multinomial(TIER_W, n, replacement=True)
    ts = 1 + (args.tier_scale - 1) * torch.rand(n, device=dev)
    NOM_T = [0.9, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    def tv(c):
        x = TIER[ti, c] * u(0.9, 1.1, n)
        if args.tier_scale > 1:
            x = NOM_T[c] + ts * (x - NOM_T[c])
            if c == 0: x = x.clamp(min=0.1)
        return x
    if args.tier_frac > 0:
        put(dly, dly & ~tm, mk); put(dly2, dly2 & ~tm, mk); put(dly3, dly3 & ~tm, mk)
        lat = torch.clamp(torch.round(TIER[ti, 7] * ts), max=2) if args.tier_scale > 1 else TIER[ti, 7]
        put(odly, torch.where(tm, lat > 0, odly), mk)
        put(odly2, torch.where(tm, lat > 1, odly2), mk)
        if args.obs_bias > 0:
            gb = torch.zeros(n, 29, device=dev)
            gb[:, 0:3] = (2 * torch.rand(n, 3, device=dev) - 1) * TIER[ti, 6:7]
            put(bias, torch.where(tm[:, None], gb, bias), mk)
    r_ = torch.rand(n, device=dev)
    corner = (r_ < 0.15) & ~nom  # the practice-B neighbourhood, where the opening move fails
    hard = (r_ >= 0.15) & (r_ < 0.30) & ~nom
    coh = (r_ >= 0.30) & (r_ < 0.55) & ~nom  # every factor pushed together by one severity factor (1.0 = practice B)
    opn = (r_ >= 0.55) & (r_ < 0.55 + args.open_frac) & ~nom
    xtr = (r_ >= 0.55 + args.open_frac) & (r_ < 0.55 + args.open_frac + args.xtr_frac) & ~nom
    ex = lambda lo, hi: xtr & (torch.rand(n, device=dev) < 0.45) & True  # picks the factors that go far out in this world
    xs = lambda lo, hi: u(lo, hi, n)
    sev = u(1.0, 1.9, n)
    jit = lambda: u(0.92, 1.08, n)  # everything bad at once: the organizer's hidden environments fell 8 of 12 runs
    put(gain, torch.where(nom, 1.0, torch.where(corner, u(0.84, 0.9, n), torch.where(hard, u(0.62, 0.86, n), torch.where(coh, (1 - 0.13 * sev) * jit(), torch.where(ex(0.5, 0.7), xs(0.5, 0.7), torch.where(opn, u(0.78, 0.9, n), u(1 - 0.18 * args.dr, 1 + 0.08 * args.dr, n))))))), mk)
    put(noise, torch.where(nom, 0.0, torch.where(corner, u(0.014, 0.02, n), torch.where(hard, u(0.02, 0.04, n), torch.where(coh, 0.018 * sev * jit(), torch.where(ex(0.03, 0.06), xs(0.03, 0.06), torch.where(opn, u(0.014, 0.03, n), u(0.0, 0.024 * args.dr, n))))))), mk)
    put(push, torch.where(nom, 0.0, torch.where(corner, u(0.15, 0.28, n), torch.where(hard, u(0.3, 0.5, n), torch.where(coh, 0.22 * sev * jit(), torch.where(ex(0.45, 0.75), xs(0.45, 0.75), torch.where(opn, u(0.25, 0.42, n), u(0.0, 0.32 * args.dr, n))))))), mk)
    put(fric, torch.where(nom, 0.9, torch.where(corner, u(0.6, 0.7, n), torch.where(hard, u(0.4, 0.6, n), torch.where(coh, (0.9 - 0.25 * sev) * jit(), torch.where(ex(0.25, 0.4), xs(0.25, 0.4), torch.where(opn, u(0.45, 0.6, n), u(0.9 - 0.38 * args.dr, 1.0, n))))))), mk)
    if args.tier_frac > 0:
        put(fric, torch.where(tm, tv(0), fric), mk); put(gain, torch.where(tm, tv(1), gain), mk)
        put(noise, torch.where(tm, tv(3), noise), mk); put(push, torch.where(tm, tv(4), push), mk)
    ms = torch.where(nom, 1.0, torch.where(corner, u(1.05, 1.1, n), torch.where(hard, u(1.1, 1.15, n), torch.where(coh, (1 + 0.08 * sev) * jit(), torch.where(ex(1.15, 1.35), xs(1.15, 1.35), torch.where(opn, u(1.08, 1.15, n), u(1 - 0.1 * args.dr, 1 + 0.13 * args.dr, n)))))))[:, None]
    if args.tier_frac > 0:
        ms = torch.where(tm[:, None], tv(2)[:, None], ms)
    put(mass, mass0 * ms, mk)
    put(inertia, inertia0 * ms[..., None], mk)
    if args.fric_lo > 0:
        put(fric, torch.where((torch.rand(n, device=dev) < args.fric_lo) & ~nom, u(0.17, 0.3, n), fric), mk)
    f = friction.clone()
    f[:, floor_geoms, 0] = fric[:, None]
    put(friction, f, mk)
    if len(patch):  # per-world terrain with the runner's height distribution: U(.12, 1) * roughness
        p = gpos.clone()
        put(rough, torch.where(nom, 0.0, torch.where(corner, u(0.012, 0.018, n), torch.where(hard, u(0.02, 0.034, n), torch.where(coh, 0.016 * sev * jit(), torch.where(ex(0.035, 0.055), xs(0.035, 0.055), torch.where(opn, u(0.02, 0.034, n), u(0.0, ROUGH * args.dr, n))))))).clamp(max=0.056), mk)
        if args.tier_frac > 0:
            put(rough, torch.where(tm, tv(5), rough), mk)
        h = u(0.12, 1.0, (n, len(patch))) * rough[:, None]
        p[:, PATCH_T, 2] = h - GP0_Z  # model centre z = half-height, so box top lands at h
        put(gpos, p, mk)


# ---------------- episode state ----------------
tick = torch.zeros(N, dtype=torch.long, device=dev)
since = torch.zeros(N, dtype=torch.long, device=dev)
prev = torch.zeros(N, 23, device=dev)
prev2 = torch.zeros(N, 23, device=dev)
arate = torch.zeros(N, device=dev)
prev3 = torch.zeros(N, 23, device=dev)
dly3 = torch.zeros(N, dtype=torch.bool, device=dev)
BIAS_S = torch.tensor([0.1] * 3 + [0.05] * 3 + [0.03] * 23, device=dev)
bias = torch.zeros(N, 29, device=dev)  # constant sensor offsets: gyro 3, gravity 3, joint pos 23
SENS = [torch.zeros(N, 3, device=dev), torch.zeros(N, 3, device=dev), torch.zeros(N, 23, device=dev), torch.zeros(N, 23, device=dev)]  # last tick's sensors
dly = torch.zeros(N, dtype=torch.bool, device=dev)
dly2 = torch.zeros(N, dtype=torch.bool, device=dev)
odly = torch.zeros(N, dtype=torch.bool, device=dev)
odly2 = torch.zeros(N, dtype=torch.bool, device=dev)
SENS2 = [x.clone() for x in SENS]  # two ticks old
vsc = torch.ones(N, device=dev)
ep_score = torch.zeros(N, device=dev)

reset_joint = R.read(KIT / "interface.json")["reset"]["joint_rad"]
S_q = t([[0, 0, 0.79, 1, 0, 0, 0] + list(reset_joint)] + [p["qpos"] for p in ref["pose_starts"]])
S_v = t([[0] * 29] + [p["qvel"] for p in ref["pose_starts"]])
S_t = torch.tensor([0] + [p["tick"] for p in ref["pose_starts"]], device=dev)

# visited-state buffer so every part of the clip gets practised
BIN, CAP = 16, 128
NB = TICKS // BIN
B_q, B_v, B_a = (torch.zeros(NB + 1, CAP, k, device=dev) for k in (30, 29, 23))  # row NB is a dummy sink
B_n = torch.zeros(NB + 1, dtype=torch.long, device=dev)
fail = torch.ones(NB, device=dev)


def harvest():
    """Store up to 8 random worlds per bin that sit on a bin boundary; no host sync."""
    c = (tick % BIN == 0) & (since > 40) & (tick < SEG - BIN)
    b = torch.where(c, tick // BIN, NB)
    order = torch.argsort(b.double() + torch.rand(N, device=dev, dtype=torch.float64) * 0.5)
    sb = b[order]
    rank = torch.arange(N, device=dev) - torch.searchsorted(sb, sb)
    ok = (sb < NB) & (rank < 8)
    bb = torch.where(ok, sb, NB)
    slot = (B_n[bb] + rank) % CAP
    src = order
    B_q[bb, slot], B_v[bb, slot], B_a[bb, slot] = qpos[src], qvel[src], prev[src]
    B_n.scatter_add_(0, bb, ok.long())
    B_n[NB] = 0


START_P = None


ENTRY = torch.tensor(ORG.get("entry_delta_rad", [0.0] * 23), device=dev)


def reset(done):
    """Masked reset over all worlds; no host sync."""
    randomize(done)
    reset_mask = wp.from_torch(done.clone())
    mjw.reset_data(m, d, reset=reset_mask)
    # standing start: a quarter of the score and most of the remaining falls, so reset there far more often
    ns = len(S_t) - 1  # dance starts in the reference
    n = N
    global START_P
    if START_P is None:
        START_P = t([1.0] + [0.0] * ns if args.seg else [1 - args.pose_frac] + [args.pose_frac / ns] * ns)
    k = torch.multinomial(START_P, n, replacement=True)
    q, v, a, tk = S_q[k].clone(), S_v[k].clone(), torch.zeros(n, 23, device=dev), S_t[k].clone()
    q[:, 2] += torch.where(k > 0, rough, 0.0)
    filled = B_n[:NB] > 0
    w = torch.where(filled & (torch.arange(NB, device=dev) < SEG // BIN), fail, 0.0)
    if args.push_lift > 0:
        win = (torch.arange(NB, device=dev) * BIN >= 150) & (torch.arange(NB, device=dev) * BIN < 240) & filled
        w = torch.where(win, torch.maximum(w, w.max()), w)
    w = torch.cat([w, (w.sum() <= 0).float()[None]])  # all empty: everything goes to the dummy bin and is not used
    b = torch.multinomial(w / w.sum(), n, replacement=True)
    use = (torch.rand(n, device=dev) < 0.5) & (b < NB)
    s = (torch.rand(n, device=dev) * B_n[b].clamp(max=CAP)).long()
    q = torch.where(use[:, None], B_q[b, s], q)
    v = torch.where(use[:, None], B_v[b, s], v)
    a = torch.where(use[:, None], B_a[b, s], a)
    tk = torch.where(use, b * BIN, tk)
    if args.entry > 0:  # runner.temple_entry
        mag = args.entry * torch.rand(n, device=dev) * torch.where(k == 0, 1.0, 0.18) * (~use)
        q[:, 7:] = torch.clamp(q[:, 7:] + mag[:, None] * ENTRY, LIM[:, 0], LIM[:, 1])
    mk = done[:, None]
    qpos.copy_(torch.where(mk, q, qpos)); qvel.copy_(torch.where(mk, v, qvel)); prev.copy_(torch.where(mk, a, prev))
    tick.copy_(torch.where(done, tk, tick))
    prev2.copy_(torch.where(mk, a, prev2))
    prev3.copy_(torch.where(mk, a, prev3))
    if args.obs_delay > 0:
        for x, y in zip(SENS, (qvel[:, 3:6], gravity(), qpos[:, 7:], qvel[:, 6:])):
            x.copy_(torch.where(mk, y, x))
        for x, y in zip(SENS2, SENS):
            x.copy_(torch.where(mk, y, x))
    since.masked_fill_(done, 0)
    ep_score.masked_fill_(done, 0)


def gravity():
    w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
    return torch.stack([2 * (w * y - x * z), -2 * (w * x + y * z), 2 * (x * x + y * y) - 1], 1)


def observe():
    n = noise[:, None]
    g = lambda s: torch.randn(N, s, device=dev)
    ang = 2 * math.pi * tick.float() / TICKS
    gyro, grav, jq, jv = qvel[:, 3:6], gravity(), qpos[:, 7:], qvel[:, 6:]
    if args.obs_delay > 0:  # sensors one control tick old in the delayed worlds
        o_ = odly[:, None]
        o2_ = odly2[:, None]
        gyro, grav, jq, jv = (torch.where(o2_, c, torch.where(o_, a, b)) for a, b, c in zip(SENS, (gyro, grav, jq, jv), SENS2))
    if args.obs_bias > 0:
        gyro, grav, jq = gyro + bias[:, :3], grav + bias[:, 3:6], jq + bias[:, 6:]
    obs = torch.cat([gyro + 4 * n * g(3), grav + n * g(3), torch.zeros(N, 3, device=dev),
                     torch.sin(ang)[:, None], torch.cos(ang)[:, None],
                     jq - DEF + n * g(23), jv * vsc[:, None] + 4 * n * g(23), prev], 1)
    return obs


feet_force = torch.zeros(N, 2, device=dev)
feet_slip = torch.zeros(N, 2, device=dev)


FEET_T = None


def contacts():
    """Summed foot normal force and mean contact-point horizontal speed, as runner.rollout.
    Works on the whole contact buffer with masks so the CPU never waits for the GPU."""
    global FEET_T
    if FEET_T is None:
        FEET_T = torch.tensor(FEET, device=dev)
    G = T_(d.contact.geom).long()
    M = G.shape[0]
    valid = torch.arange(M, device=dev) < T_(d.nacon)[0]
    G = G.clamp(0, len(geom_body) - 1)
    wid = T_(d.contact.worldid).long().clamp(0, N - 1)
    b1, b2 = geom_body[G[:, 0]], geom_body[G[:, 1]]
    foot = torch.maximum(foot_of_body[b1], foot_of_body[b2])
    keep = valid & ((b1 == 0) | (b2 == 0)) & (foot >= 0)
    adr = T_(d.contact.efc_address)[:, :4].long()
    efc = T_(d.efc.force)
    f4 = torch.where((adr >= 0) & keep[:, None], efc[wid[:, None], adr.clamp(0, efc.shape[1] - 1)], 0.0).sum(1)
    on = keep & (f4 > 0)
    foot = foot.clamp(min=0)
    cv = cvel[wid, FEET_T[foot]]
    vel = cv[:, 3:] + torch.cross(cv[:, :3], T_(d.contact.pos) - subcom[wid, BASE], dim=1)
    key = wid * 2 + foot
    force = torch.zeros(N * 2, device=dev).index_add_(0, key, torch.where(on, f4, 0.0))
    cnt = torch.zeros(N * 2, device=dev).index_add_(0, key, on.float())
    spd = torch.zeros(N * 2, device=dev).index_add_(0, key, torch.where(on, vel[:, :2].norm(dim=1), 0.0))
    feet_force.copy_(force.view(N, 2))
    feet_slip.copy_((spd / cnt.clamp(min=1)).view(N, 2))


def qscore(v, full, zero):
    return ((zero - v) / (zero - full)).clamp(0, 1)


@wp.kernel
def pd_kernel(qp: wp.array2d(dtype=float), qv: wp.array2d(dtype=float), tgt: wp.array2d(dtype=float), gn: wp.array(dtype=float),
              kp: wp.array(dtype=float), kd: wp.array(dtype=float), lo: wp.array(dtype=float), hi: wp.array(dtype=float), out: wp.array2d(dtype=float)):
    w, j = wp.tid()
    out[w, j] = wp.clamp(gn[w] * (kp[j] * (tgt[w, j] - qp[w, 7 + j]) - kd[j] * qv[w, 6 + j]), lo[j], hi[j])


TGT = torch.zeros(N, 23, device=dev)
_graph = []
PHYS = [0.0]
PROF = os.environ.get('PROF') == '1'


def substeps():
    if not _graph:
        wa = [wp.from_torch(x.contiguous()) for x in (KP, KD, FRC[:, 0], FRC[:, 1])]
        _graph.append(wa)  # keep the arrays alive for the graph
        args_ = [d.qpos, d.qvel, wp.from_torch(TGT), wp.from_torch(gain)] + wa + [d.ctrl]

        def run():
            for _ in range(10):
                wp.launch(pd_kernel, dim=(N, 23), inputs=args_)
                mjw.step(m, d)
        run()  # compile kernels before capture
        with wp.ScopedCapture() as cap:
            run()
        _graph.append(cap.graph)
        return
    wp.capture_launch(_graph[1])


def step(action):
    global prev
    applied = torch.where(dly3[:, None], prev3, torch.where(dly2[:, None], prev2, torch.where(dly[:, None], prev, action)))  # command lag of 1 (or 2) ticks in the delayed worlds
    if args.obs_delay > 0:
        for c, a, b in zip(SENS2, SENS, (qvel[:, 3:6], gravity(), qpos[:, 7:], qvel[:, 6:])):
            c.copy_(a)
            a.copy_(b)
    target = torch.clamp(DEF + SCALE * applied, LIM[:, 0], LIM[:, 1])
    k_sub = since  # runner pushes at k % 100 == 10 of the episode
    hit = (k_sub % 100 == 10) & (push > 0)
    ang = u(0, 2 * math.pi, N)
    qvel[:, 0] += torch.where(hit, push * torch.cos(ang), 0.0)
    qvel[:, 1] += torch.where(hit, push * torch.sin(ang), 0.0)
    if args.push_lift > 0:
        hit2 = (tick >= 200) & (tick < 300) & (torch.rand(N, device=dev) < args.push_lift / 100)
        mag, ang2 = u(0.3, 0.5, N), u(0, 2 * math.pi, N)
        qvel[:, 0] += torch.where(hit2, mag * torch.cos(ang2), 0.0)
        qvel[:, 1] += torch.where(hit2, mag * torch.sin(ang2), 0.0)
    if args.support > 0:
        nud = (tick == 12) | (tick == 152)
        qvel[:, 1] += torch.where(nud, u(0, 0.12, N), 0.0)
        xfrc[:, BASE, 2] = sup * mass.sum(1) * 9.81 * (1 - since / 20).clamp(min=0)
    if args.graph:
        # the 10 substeps are ~1000 small kernel launches: replay them as one CUDA graph so the CPU stops being the bottleneck
        TGT.copy_(target)
        if PROF: torch.cuda.synchronize(); _a = time.time()
        substeps()
        if PROF: torch.cuda.synchronize(); PHYS[0] += time.time() - _a
    else:
        g = gain[:, None]
        for _ in range(10):
            ctrl[:] = torch.clamp(g * (KP * (target - qpos[:, 7:]) - KD * qvel[:, 6:]), FRC[:, 0], FRC[:, 1])
            mjw.step(m, d)
    bad = ~torch.isfinite(qpos).all(1)
    qpos.copy_(torch.where(bad[:, None], S_q[0], qpos))  # no host sync
    qvel.copy_(torch.where(bad[:, None], 0.0, qvel))
    contacts()
    arate.copy_(((action - prev) ** 2).mean(1))
    prev3.copy_(prev2)
    prev2.copy_(prev)
    prev.copy_(action)

    up = up_of(TORSO)[:, 2]
    fell = bad | (qpos[:, 2] < 0.42) | (up < 0.45)
    err = (qpos[:, 7:] - Q[tick]).abs().mean(1) * (180 / math.pi)
    tilt = tilt_error()[0]
    on = feet_force > 5.0
    want = STANCE[tick] > 0.5
    contact = (on == want).float().mean(1)
    # organizer (16 Dec): ticks with no expected stance (10.9-12.0 s) are a pivot, not a jump
    contact = torch.where(want.any(1), contact, torch.ones_like(contact))
    slip = (qscore(feet_slip * 100, 3.0, 15.0) * (on & want)).sum(1) / STANCE_PER_FRAME
    score = (45 * qscore(err, 5.0, 25.0) + 20 + 15 * qscore(tilt, 5.0, 25.0) + 10 * contact + 10 * slip) / 100
    # dense shaping: the official terms are flat outside their 5..25 deg window
    # per joint: the score averages over 23 joints, so one leg 15 deg short is otherwise free
    sl = args.slack
    each = torch.exp(-((torch.relu((qpos[:, 7:] - Q[tick]).abs() * (180 / math.pi) - sl) / 10.0) ** 2)).mean(1)
    lift_r = 0.0
    if args.lift > 0:
        fz = xpos[:, ANKLE_IDS, 2]
        hr = REF_DZ[tick].clamp(-args.lift_cap, args.lift_cap)
        single = want[:, 0] != want[:, 1]
        swing_on = torch.where(want[:, 0], on[:, 1], on[:, 0])
        follow = (1 - (fz[:, 1] - fz[:, 0] - hr).abs() / hr.abs().clamp(min=0.04)).clamp(0, 1)
        lift_r = args.lift * torch.where(single, 0.6 * follow + 0.4 * (~swing_on).float(), 1.0)
    if args.lift_term > 0:
        hr = REF_DZ[tick]
        dz = xpos[:, ANKLE_IDS[1], 2] - xpos[:, ANKLE_IDS[0], 2]
        fell = fell | ((want[:, 0] != want[:, 1]) & (hr.abs() > args.lift_term) & (dz * hr.sign() < hr.abs() - args.lift_term) & (since > 60) & (tick == since))
    shaping = lift_r + (0.3 * each + 0.25 * torch.exp(-((torch.relu(err - sl) / 8.0) ** 2)) + 0.25 * torch.exp(-((torch.relu(tilt - sl) / 6.0) ** 2)) + 0.3 * contact  # tilt and contact are where points are lost
               - 0.02 * (qvel[:, 6:] ** 2).mean(1).clamp(max=25) / 25 - args.act_rate * arate)
    if args.tight > 0:
        tw = 1.0 if args.tight_win is None else ((tick >= args.tight_win[0]) & (tick < args.tight_win[1])).float()
        shaping = shaping + args.tight * tw * (0.5 * torch.exp(-(err / args.tight_sc) ** 2) + 0.5 * torch.exp(-(tilt / 2.5) ** 2))
    if args.slip_w > 0:
        st = (on & want).float()
        shaping = shaping + args.slip_w * (torch.exp(-feet_slip * 100 / 3.0) * st).sum(1) / st.sum(1).clamp(min=1)
    if args.swing_w > 0:
        sw = ((tick >= args.swing_win[0]) & (tick < args.swing_win[1])).float()
        e2 = (qpos[:, [7 + 6, 7 + 9]] - Q[tick][:, [6, 9]]).abs() * (180 / math.pi)
        shaping = shaping + args.swing_w * sw * torch.exp(-e2 / args.swing_sc).mean(1)
    reward = torch.where(fell, -args.fall_pen, score + shaping)
    priv_score = torch.where(fell, 0.0, score)
    return reward, fell, priv_score


if args.up_fix:
    import json
    hd = json.load(open(pathlib.Path(__file__).with_name("ref_heading_R2.json")))
    assert hd["reference_sha"] == ref["motion_sha256"], "heading file is for another reference"
    yaw_ = np.radians(hd["heading0_abs_deg"] + np.array(hd["heading_deg_from_tick0"]))
    g_ = []
    for up_, psi in zip(ref["base_up"], yaw_):
        up_ = np.array(up_) / np.linalg.norm(up_)
        ax, ang = np.cross([0, 0, 1], up_), float(np.arccos(np.clip(up_[2], -1, 1)))
        qt, qz, qf, mat = np.array([1.0, 0, 0, 0]), np.zeros(4), np.zeros(4), np.zeros(9)
        if ang > 1e-6:
            mujoco.mju_axisAngle2Quat(qt, ax / np.linalg.norm(ax), ang)
        mujoco.mju_axisAngle2Quat(qz, np.array([0.0, 0, 1]), float(psi))
        mujoco.mju_mulQuat(qf, qt, qz)
        mujoco.mju_quat2Mat(mat, qf)
        g_.append(mat[6:9].copy())  # world z seen in the base frame
    G_REF = t(np.array(g_))


def tilt_error():
    """(deg, vector) between the robot's base tilt and the reference's at each world's tick."""
    if args.up_fix:
        w, x, y, z = xquat[:, BASE].unbind(1)
        g = torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)
        ref_v = G_REF[tick]
    else:
        g, ref_v = up_of(BASE), UP[tick]
    return torch.acos((g * ref_v).sum(1).clamp(-1, 1)) * (180 / math.pi), g - ref_v


def privileged():
    return torch.cat([qpos[:, 2:7], qvel[:, :6], qvel[:, 6:] * 0.1, qpos[:, 7:] - Q[tick], tilt_error()[1],
                      feet_force / 300, feet_slip, gain[:, None], push[:, None], fric[:, None], mass[:, BASE, None] / mass0[BASE],
                      (since % 100).float()[:, None] / 100, tick.float()[:, None] / TICKS], 1)


# ---------------- PPO ----------------
def mlp(i, o, hidden=(512, 256, 128)):
    layers = []
    for h in hidden:
        layers += [torch.nn.Linear(i, h), torch.nn.ELU()]
        i = h
    layers.append(torch.nn.Linear(i, o))
    return torch.nn.Sequential(*layers).to(dev)


class Norm:
    def __init__(self, n):
        self.mean, self.var, self.n = torch.zeros(n, device=dev), torch.ones(n, device=dev), 1e-4

    def update(self, x):
        bm, bv, bn = x.mean(0), x.var(0), len(x)
        tot = self.n + bn
        delta = bm - self.mean
        self.var = (self.var * self.n + bv * bn + delta ** 2 * self.n * bn / tot) / tot
        self.mean = self.mean + delta * bn / tot
        self.n = tot

    def __call__(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + 1e-2)).clamp(-8, 8)


reset(torch.ones(N, dtype=torch.bool, device=dev))
o = observe()
NP = privileged().shape[1]
actor = mlp(80 + NF, 23)
with torch.no_grad():
    actor[-1].weight *= 0.01
    actor[-1].bias.zero_()
critic = mlp(80 + NF + NP, 1)
logstd = torch.nn.Parameter(torch.full((23,), math.log(0.15), device=dev))
on_, pn = Norm(80), Norm(NP)
opt = torch.optim.Adam([*actor.parameters(), *critic.parameters(), logstd], lr=5e-4, fused=True)
lr, start = 5e-4, 0
if args.resume:
    ck = torch.load(args.resume, map_location=dev, weights_only=False)
    actor.load_state_dict(ck["actor"]), critic.load_state_dict(ck["critic"]), opt.load_state_dict(ck["opt"])
    logstd.data.copy_(ck["logstd"])
    if args.std0 > 0:
        logstd.data.fill_(math.log(args.std0))
    on_.mean, on_.var, on_.n = ck["on"]
    pn.mean, pn.var, pn.n = ck["pn"]
    start, lr = ck["iter"], ck["lr"]


def a_in(obs, tk):
    return torch.cat([on_(obs), FEAT[tk]], 1)


def export(path):
    """Self-contained ONNX using only operators the organizer allows."""
    ang = 2 * math.pi * np.arange(TICKS) / TICKS
    table = np.stack([np.sin(ang), np.cos(ang)]).astype(np.float32)
    thr = np.float32(math.cos(0.75 * 2 * math.pi / TICKS))
    sel = np.zeros((80, 2), np.float32)
    sel[9, 0] = sel[10, 1] = 1
    pick = np.zeros((NF, 23), np.float32)
    pick[:23, :23] = np.eye(23)
    inits, nodes = [], []

    def c(name, v):
        inits.append(numpy_helper.from_array(np.ascontiguousarray(v, dtype=np.float32), name))
        return name

    def op(kind, inputs, out, **kw):
        nodes.append(H.make_node(kind, inputs, [out], **kw))
        return out

    ph = op("MatMul", ["obs", c("sel", sel)], "ph")
    dot = op("MatMul", [ph, c("table", table)], "dot")
    w = op("Relu", [op("Sub", [dot, c("thr", np.array([thr]))], "dm")], "w")
    num = op("MatMul", [w, c("feat", FEAT.cpu().numpy())], "num")
    den = op("MatMul", [w, c("ones", np.ones((TICKS, 1)))], "den")
    f = op("Div", [num, den], "f")
    x = op("Mul", [op("Sub", ["obs", c("mean", on_.mean.cpu().numpy())], "xc"),
                   c("istd", (1 / torch.sqrt(on_.var + 1e-2)).cpu().numpy())], "xn")
    x = op("Clip", [x, c("lo", np.float32(-8)), c("hi", np.float32(8))], "xk")
    x = op("Concat", [x, f], "h0", axis=1)
    lin = [l for l in actor if isinstance(l, torch.nn.Linear)]
    for i, l in enumerate(lin):
        x = op("Gemm", [x, c(f"W{i}", l.weight.detach().cpu().numpy()), c(f"b{i}", l.bias.detach().cpu().numpy())],
               f"g{i}", transB=1)
        if i < len(lin) - 1:
            x = op("Elu", [x], f"e{i}")
    x = op("Add", [x, op("MatMul", [f, c("pick", pick)], "base")], "sum")
    op("Clip", [x, c("alo", np.float32(-45)), c("ahi", np.float32(45))], "actions")
    graph = H.make_graph(nodes, "t05", [H.make_tensor_value_info("obs", T.FLOAT, [1, 80])],
                         [H.make_tensor_value_info("actions", T.FLOAT, [1, 23])], inits)
    model = H.make_model(graph, opset_imports=[H.make_opsetid("", 18)], ir_version=10)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


@torch.no_grad()
def evaluate(it):
    """Organizer CPU evaluator in the background; ground truth for picking the candidate."""
    path = OUT / f"it{it:05d}.onnx"
    export(path)
    obs = observe()[:64].clone()
    tk = tick[:64]
    np.savez(OUT / "parity.npz", obs=obs.cpu().numpy(),
             want=(actor(a_in(obs, tk)) + FEAT[tk, :23]).clamp(-45, 45).cpu().numpy())
    code = ("import sys,numpy as np,onnxruntime as o;z=np.load(sys.argv[2]);s=o.InferenceSession(sys.argv[1]);"
            "g=np.concatenate([s.run(None,{'obs':x[None]})[0] for x in z['obs']]);"
            "print('parity_err',float(np.abs(g-z['want']).max()))")
    subprocess.run([str(KIT / ".venv/bin/python"), "-c", code, str(path), str(OUT / "parity.npz")], check=True)
    out = OUT / f"eval{it:05d}"
    subprocess.Popen(f"bash test_submission.sh --onnx {path} --out {out} > {out}.log 2>&1", shell=True, cwd=KIT)
    print(f"exported {path.name}", flush=True)


if args.export:
    export(pathlib.Path(args.export).resolve())
    sys.exit()

H_ = 24
buf_a_in = torch.zeros(H_, N, 80 + NF, device=dev)
buf_c_in = torch.zeros(H_, N, 80 + NF + NP, device=dev)
buf_act = torch.zeros(H_, N, 23, device=dev)
buf_lp, buf_v, buf_r, buf_d, buf_nv = (torch.zeros(H_, N, device=dev) for _ in range(5))
buf_end = torch.zeros(H_, N, device=dev)
PROF = os.environ.get('PROF') == '1'
t0 = time.time()
for it in range(start, args.iters):
    ep_fin, ep_fell, score_sum = 0, 0, 0.0
    if PROF: torch.cuda.synchronize(); _t0 = time.time(); PHYS[0] = 0.0
    with torch.no_grad():
        for h in range(H_):
            ai = a_in(o, tick)
            ci = torch.cat([ai, pn(privileged())], 1)
            mu = actor(ai)
            std = logstd.exp()
            res = mu + std * torch.randn_like(mu)
            buf_a_in[h], buf_c_in[h], buf_act[h] = ai, ci, res
            buf_lp[h] = (-0.5 * ((res - mu) / std) ** 2 - logstd).sum(1)
            buf_v[h] = critic(ci).squeeze(1)
            action = (FEAT[tick, :23] + res).clamp(-45, 45)
            r, fell, s = step(action)
            tick += 1
            since += 1
            score_sum += s.mean()
            end = tick >= SEG
            tick.clamp_(max=TICKS - 1)
            o2 = observe()
            nv = critic(torch.cat([a_in(o2, tick), pn(privileged())], 1)).squeeze(1)
            buf_r[h] = r
            buf_nv[h] = torch.where(fell, 0.0, nv)  # clip end bootstraps, a fall does not
            done = fell | end
            buf_end[h] = done.float()
            fail.scatter_add_(0, (tick // BIN).clamp(max=NB - 1), fell.float() * 0.02)
            ep_fell += fell.sum()
            ep_fin += end.sum()
            harvest()
            reset(done)
            o = torch.where(done[:, None], observe(), o2)
        fail.mul_(0.97).add_(0.03)
        adv = torch.zeros(N, device=dev)
        advs = torch.zeros(H_, N, device=dev)
        for h in reversed(range(H_)):
            delta = buf_r[h] + 0.99 * buf_nv[h] - buf_v[h]
            adv = delta + 0.99 * 0.95 * (1 - buf_end[h]) * adv
            advs[h] = adv
        ret = advs + buf_v
    if PROF: torch.cuda.synchronize(); _t1 = time.time()
    A, C, U, LP, V = buf_a_in.flatten(0, 1), buf_c_in.flatten(0, 1), buf_act.flatten(0, 1), buf_lp.flatten(), ret.flatten()
    AD = advs.flatten()
    AD = (AD - AD.mean()) / (AD.std() + 1e-5)
    with torch.no_grad():
        mu_old, std_old = actor(A), logstd.exp().clone()
    size = len(A)
    for _ in range(4):
        for idx in torch.randperm(size, device=dev).split(size // 8):
            mu = actor(A[idx])
            std = logstd.exp()
            lp = (-0.5 * ((U[idx] - mu) / std) ** 2 - logstd).sum(1)
            ratio = (lp - LP[idx]).exp()
            pg = -torch.min(ratio * AD[idx], ratio.clamp(0.8, 1.2) * AD[idx]).mean()
            vl = ((critic(C[idx]).squeeze(1) - V[idx]) ** 2).mean()
            bound = (mu.abs() - 3).clamp(min=0).pow(2).mean()
            loss = pg + 1.0 * vl - 0.001 * (logstd + 1.4189).sum() + 0.1 * bound
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters(), logstd], 1.0)
            opt.step()
            with torch.no_grad():
                kl = (torch.log(std / std_old)
                      + (std_old ** 2 + (mu_old[idx] - mu) ** 2) / (2 * std ** 2) - 0.5).sum(1).mean()
                lr = max(5e-5, lr / 1.3) if kl > 0.02 else min(2e-3, lr * 1.3) if kl < 0.008 else lr
                for gr in opt.param_groups:
                    gr["lr"] = lr
                logstd.clamp_(math.log(0.04), math.log(0.18))
    with torch.no_grad():
        on_.update(A[:, :80] * torch.sqrt(on_.var + 1e-2) + on_.mean)
        pn.update(C[:, 80 + NF:] * torch.sqrt(pn.var + 1e-2) + pn.mean)
    if PROF:
        torch.cuda.synchronize(); print(f"prof physics {PHYS[0]:.3f}s rollout {_t1 - _t0:.3f}s update {time.time() - _t1:.3f}s", flush=True)
    if it % 10 == 0:
        print(f"it {it} score/frame {100 * float(score_sum) / H_:.1f} falls {int(ep_fell)} finished {int(ep_fin)} std {logstd.exp().mean():.3f} "
              f"lr {lr:.1e} sps {(it - start + 1) * H_ * N / (time.time() - t0):.0f} buf {int((B_n[:NB] > 0).sum())}/{NB}", flush=True)
    if (it + 1) % 50 == 0 or it + 1 == args.iters:
        torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict(), opt=opt.state_dict(), logstd=logstd.data,
                        on=(on_.mean, on_.var, on_.n), pn=(pn.mean, pn.var, pn.n), iter=it + 1, lr=lr), OUT / "last.pt")
    if (it + 1) % args.eval_every == 0 or it + 1 == args.iters or it == start + 4:
        evaluate(it + 1)

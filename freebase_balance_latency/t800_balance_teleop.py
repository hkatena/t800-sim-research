#!/usr/bin/env python3
"""Free-base EngineAI T800 in MuJoCo: SDK walking policy (lower body balance) + Pico arm teleop.

- Walking policy: engineai_robotics_native_sdk rl_walking_example (t800_260618_165257_30000.mnn), 100 Hz,
  obs/action layout copied from policy_eval/scripts/walk_sdk_mnn.py (itself copied from the SDK C++ runner).
- Arm teleop: the repo's own pico_sonic_teleop/pose_retarget_bridge.py::retarget_pico_to_t800 (unchanged) fed with mock Pico frames at 60 Hz (sim time).
- Base is FREE (floating base), robot stands on the ground under gravity.
"""
import os, sys, math, json
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
# repo layout: reuse the repo's own bridge/mock streamer and the policy_eval assets (fetched by policy_eval/setup.sh)
sys.path.insert(0, os.environ.get("T800_TELEOP_DIR", os.path.join(REPO, "pico_sonic_teleop")))
import pose_retarget_bridge as bridge          # exact handed-over retargeting code
import mock_pico_streamer as mock_pico         # exact handed-over mock stream

_PE = os.environ.get("T800_POLICY_EVAL_DIR", os.path.join(REPO, "policy_eval"))
SCENE = os.environ.get("T800_SCENE_XML", os.path.join(_PE, "sim", "t800", "xml", "scene.xml"))
POLICY = os.environ.get("T800_WALK_POLICY", os.path.join(
    _PE, "repos", "engineai_robotics_native_sdk", "assets", "config", "t800", "rl_walking_example", "policy",
    "t800_260618_165257_30000.mnn"))
if not (os.path.exists(SCENE) and os.path.exists(POLICY)):
    raise SystemExit("T800 scene or walk policy not found. Run policy_eval/setup.sh first (it builds policy_eval/sim and clones the SDK).")

JOINTS = ["J00_HIP_PITCH_L","J01_HIP_ROLL_L","J02_HIP_YAW_L","J03_KNEE_PITCH_L","J04_ANKLE_PITCH_L","J05_ANKLE_ROLL_L",
          "J06_HIP_PITCH_R","J07_HIP_ROLL_R","J08_HIP_YAW_R","J09_KNEE_PITCH_R","J10_ANKLE_PITCH_R","J11_ANKLE_ROLL_R",
          "J12_TORSO_YAW","J13_SHOULDER_PITCH_L","J14_SHOULDER_ROLL_L","J15_SHOULDER_YAW_L","J16_ELBOW_PITCH_L","J17_ELBOW_YAW_L",
          "J18_SHOULDER_PITCH_R","J19_SHOULDER_ROLL_R","J20_SHOULDER_YAW_R","J21_ELBOW_PITCH_R","J22_ELBOW_YAW_R","J23_HEAD_PITCH","J24_HEAD_YAW"]
ACTIVE = list(range(12)) + list(range(13, 23))          # policy controls legs + 10 arm joints
DEFAULT_Q = np.array([-0.06,0,0,0.12,-0.06,0, -0.06,0,0,0.12,-0.06,0, 0, 0,0.15,0,-0.25,0, 0,-0.15,0,-0.25,0, 0,0])
KP = np.array([180,100,100,180,40,40, 180,100,100,180,40,40, 100, 60,50,50,60,50, 60,50,50,60,50, 100,100], float)
KD = np.array([5,3,3,5,.3,.3, 5,3,3,5,.3,.3, 5, .3,.3,.3,.3,.3, .3,.3,.3,.3,.3, 1,1], float)
ACT_SCALE = np.array([.5,.2,.2,.5,.5,.2, .5,.2,.2,.5,.5,.2, .2,.2,.05,.2,.05, .2,.2,.05,.2,.05])
NOBS, HIST, CTRL_DT, PICO_HZ = 72, 15, 0.01, 60.0
OBS_SCALE = np.concatenate([np.ones(22), np.ones(22) * 0.05, np.ones(22), np.ones(3), np.ones(3)])

# bridge joint name -> index in JOINTS
BRIDGE_MAP = {"left_shoulder_pitch": 13, "left_shoulder_roll": 14, "left_elbow_pitch": 16,
              "right_shoulder_pitch": 18, "right_shoulder_roll": 19, "right_elbow_pitch": 21, "waist_yaw": 12}
ARM_IDX = [13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
TRACK_IDX = [13, 14, 16, 18, 19, 21]   # arm joints the Pico bridge commands

# ---------------------------------------------------------------- mock Pico motions
def _frame(t, seq, lh, rh, head):
    return {"seq": seq, "timestamp": t, "device": "pico_mock",
            "head": {"pos": list(head), "quat": [0, 0, 0, 1]},
            "left_controller": {"pos": list(lh), "quat": [0, 0, 0, 1], "trigger": 0.0, "grip": 1.0},
            "right_controller": {"pos": list(rh), "quat": [0, 0, 0, 1], "trigger": 0.0, "grip": 1.0}}

L0 = np.array([-0.28, 1.25, -0.35]); R0 = np.array([0.28, 1.25, -0.35])

def pico_motion(name, t, seq=0):
    """Mock Pico frame at time t (s). Motions start at t=0 with a 1 s ramp-in from the neutral pose."""
    ramp = min(1.0, max(0.0, t / 1.0))
    lh, rh, head = L0.copy(), R0.copy(), np.zeros(3); head[1] = 1.65
    if name == "repo_mock":                       # the handed-over mock_pico_streamer trajectory
        f = mock_pico.generate_pico_frame(t, seq); return f
    if name == "neutral":
        pass
    elif name == "gentle":                        # slow symmetric arm swing
        s = ramp
        lh += s * np.array([0.03 * math.sin(2 * math.pi * 0.3 * t), 0.08 * math.sin(2 * math.pi * 0.3 * t), -0.06 * math.sin(2 * math.pi * 0.3 * t)])
        rh += s * np.array([-0.03 * math.sin(2 * math.pi * 0.3 * t), 0.08 * math.sin(2 * math.pi * 0.3 * t), -0.06 * math.sin(2 * math.pi * 0.3 * t)])
    elif name == "moderate_asym":                 # alternating reaching, left/right out of phase
        s = ramp
        lh += s * np.array([0.05 * math.cos(2 * t), 0.15 * math.sin(2 * t), -0.15 * (0.5 + 0.5 * math.sin(2 * t))])
        rh += s * np.array([-0.05 * math.cos(2 * t), 0.15 * math.sin(2 * t + math.pi), -0.15 * (0.5 + 0.5 * math.sin(2 * t + math.pi))])
    elif name == "punch_alt":                     # alternating straight punches ~1.5 Hz, arms forward fast
        s = ramp; f = 1.5
        pl = max(0.0, math.sin(2 * math.pi * f * t)) ** 0.5
        pr = max(0.0, math.sin(2 * math.pi * f * t + math.pi)) ** 0.5
        lh += s * np.array([0.08 * pl, 0.25 * pl, -0.40 * pl])
        rh += s * np.array([-0.08 * pr, 0.25 * pr, -0.40 * pr])
    elif name == "punch_sym":                     # both arms punch forward together (symmetric, forward CoM shift)
        s = ramp; f = 1.2
        p = max(0.0, math.sin(2 * math.pi * f * t)) ** 0.5
        lh += s * np.array([0.08 * p, 0.25 * p, -0.40 * p])
        rh += s * np.array([-0.08 * p, 0.25 * p, -0.40 * p])
    elif name == "turn_punch":                    # punches while the head (waist) turns side to side
        s = ramp; f = 1.5
        pl = max(0.0, math.sin(2 * math.pi * f * t)) ** 0.5
        pr = max(0.0, math.sin(2 * math.pi * f * t + math.pi)) ** 0.5
        lh += s * np.array([0.08 * pl, 0.25 * pl, -0.40 * pl])
        rh += s * np.array([-0.08 * pr, 0.25 * pr, -0.40 * pr])
        head[0] = s * 1.2 * math.sin(2 * math.pi * 0.4 * t)
    elif name.startswith("aggr"):                 # aggressive: fast large swings, scale via suffix e.g. aggr_1.0
        s = ramp; k = float(name.split("_")[1]) if "_" in name else 1.0
        f = 2.5
        lh += s * k * np.array([0.10 * math.sin(2 * math.pi * f * t), 0.30 * math.sin(2 * math.pi * f * t + 1.0), -0.35 * math.sin(2 * math.pi * f * t)])
        rh += s * k * np.array([-0.10 * math.sin(2 * math.pi * f * t + 2.0), 0.30 * math.sin(2 * math.pi * f * t + 2.5), -0.35 * math.sin(2 * math.pi * f * t + 2.0)])
        head[0] = s * k * 1.0 * math.sin(2 * math.pi * 0.8 * t)
    else:
        raise ValueError(name)
    return _frame(t, seq, lh, rh, head)

MOTIONS = ["neutral", "repo_mock", "gentle", "moderate_asym", "punch_alt", "punch_sym", "turn_punch", "aggr_1.0"]

# ---------------------------------------------------------------- helpers
class MnnPolicy:
    def __init__(self, path):
        import MNN.nn as nn, MNN.expr as F
        self.F = F; self.net = nn.load_module_from_file(path, ["input"], ["output"])
    def __call__(self, obs):
        x = self.F.const(obs.astype(np.float32).flatten().tolist(), [1, obs.size], self.F.NCHW)
        return np.array(self.net.forward(x).read(), dtype=np.float64).reshape(-1)

def quat_to_mat(q):
    m = np.zeros(9); mujoco.mju_quat2Mat(m, np.asarray(q, dtype=np.float64)); return m.reshape(3, 3)

def rpy(q):
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1, min(1, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw

# ---------------------------------------------------------------- simulation
class Run:
    def __init__(self, latency_ms=0.0, damping=0.0, frictionloss=0.0, latency_mode="torque"):
        spec_xml = SCENE
        self.m = mujoco.MjModel.from_xml_path(spec_xml)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS]
        self.qadr = np.array([m.jnt_qposadr[j] for j in self.jid])
        self.vadr = np.array([m.jnt_dofadr[j] for j in self.jid])
        self.aid = np.array([int(np.where(m.actuator_trnid[:, 0] == j)[0][0]) for j in self.jid])
        self.lo = m.actuator_ctrlrange[self.aid, 0]; self.hi = m.actuator_ctrlrange[self.aid, 1]
        # sim-to-real: extra joint damping / Coulomb friction on the 25 actuated joints (model default is 0 / 0)
        self.base_damping = m.dof_damping[self.vadr].copy(); self.base_friction = m.dof_frictionloss[self.vadr].copy()
        m.dof_damping[self.vadr] = self.base_damping + damping
        m.dof_frictionloss[self.vadr] = self.base_friction + frictionloss
        self.lat_steps = int(round(latency_ms / 1000.0 / m.opt.timestep))
        self.torque_buf = []
        self.latency_mode = latency_mode      # "torque": motor torque delayed; "target": PD target delayed, PD feedback fresh
        self.target_buf = []
        self.renderer = None

    def q(self): return self.d.qpos[self.qadr].copy()
    def qd(self): return self.d.qvel[self.vadr].copy()
    def sensor(self, name):
        i = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SENSOR, name)
        a = self.m.sensor_adr[i]; return self.d.sensordata[a:a + self.m.sensor_dim[i]].copy()

    def physics_step(self, q_des, kp, kd):
        if self.lat_steps > 0 and self.latency_mode == "target":
            self.target_buf.append(np.array(q_des, float))
            if len(self.target_buf) > self.lat_steps:
                q_des = self.target_buf.pop(0)
        tau = kp * (q_des - self.q()) - kd * self.qd()
        tau = np.clip(tau, self.lo, self.hi)
        if self.lat_steps > 0 and self.latency_mode == "torque":
            # motor/control latency: torque computed now is applied lat_steps physics steps later
            self.torque_buf.append(tau)
            if len(self.torque_buf) > self.lat_steps:
                tau = self.torque_buf.pop(0)
            else:
                tau = np.zeros_like(tau)
        self.d.ctrl[self.aid] = tau
        mujoco.mj_step(self.m, self.d)

    def frame(self, w=640, h=480):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.m, height=h, width=w)
            self.cam = mujoco.MjvCamera(); self.cam.azimuth = 135; self.cam.elevation = -12; self.cam.distance = 3.0
        self.cam.lookat[:] = [self.d.qpos[0], self.d.qpos[1], 0.8]
        self.renderer.update_scene(self.d, camera=self.cam)
        return self.renderer.render()


def support_margin(run):
    """Signed distance (m) from the whole-body CoM ground projection to the edge of the support polygon
    (convex hull of foot contact points). Positive = inside."""
    from scipy.spatial import ConvexHull
    m, d = run.m, run.d
    com = d.subtree_com[1][:2].copy()
    pts = []
    for c in range(d.ncon):
        con = d.contact[c]
        g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, con.geom1) or ""
        g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, con.geom2) or ""
        if "floor" in (g1, g2) or con.geom1 == 0 or con.geom2 == 0:
            pts.append(con.pos[:2].copy())
    if len(pts) < 3:
        return float("nan")
    pts = np.array(pts)
    try:
        hull = ConvexHull(pts)
    except Exception:
        return float("nan")
    # equations: normal . x + offset <= 0 inside
    dist = pts_d = hull.equations[:, :2] @ com + hull.equations[:, 2]
    return float(-np.max(dist))


STRATEGIES = {
    # name: dict(arms=..., obs_arms=..., rate=..., clamp=..., blend=...)
    "policy_only":      dict(arms="policy"),
    "naive_override":   dict(arms="pico"),
    "override_ratelimit": dict(arms="pico", rate=3.0),
    "blend_50":         dict(arms="blend", blend=0.5),
    "override_obs_policy_arms": dict(arms="pico", obs_arms="policy_target"),
    "override_lowgain": dict(arms="pico", arm_gain=0.5),
    "resolved":          dict(arms="pico", engage_ramp=1.0, rate=4.0),   # smooth hand-over + rate limit
    "override_engage":   dict(arms="pico", engage_ramp=1.0),            # smooth hand-over only
    "resolved_obs_policy_arms": dict(arms="pico", engage_ramp=1.0, rate=4.0, obs_arms="policy_target"),
    # recommended: smooth hand-over + 4 rad/s rate limit + policy sees its own arm targets (not the teleop arms)
    # + waist yaw left with the balance policy (Pico head yaw not mapped to waist)
    "recommended":       dict(arms="pico", engage_ramp=1.0, rate=4.0, obs_arms="policy_target", waist=False),
}

def simulate(motion="punch_alt", strategy="naive_override", duration=20.0, latency_ms=0.0, damping=0.0,
             frictionloss=0.0, arm_gain=None, latency_mode="torque", walk_cmd=None, render=False, policy=None, seed=0,
             pico_start=2.0, log_every=1):
    """walk_cmd: optional callable t -> (vx, vy, yaw_rate) gamepad command; default stand (zeros)."""
    st = dict(STRATEGIES[strategy])
    if arm_gain is not None: st["arm_gain"] = arm_gain
    run = Run(latency_ms, damping, frictionloss, latency_mode)
    m, d = run.m, run.d
    pol = policy or MnnPolicy(POLICY)
    d.qpos[run.qadr] = DEFAULT_Q
    mujoco.mj_forward(m, d)
    sub = int(round(CTRL_DT / m.opt.timestep))
    for _ in range(int(0.5 / m.opt.timestep)):       # 0.5 s PD stand, as SDK pd_stand before policy
        run.physics_step(DEFAULT_Q, KP, KD)

    kp_eff = KP.copy()
    if "arm_gain" in st:
        g = st["arm_gain"]; kp_eff[ARM_IDX] *= g; 

    hist = None; action = np.zeros(22); cmd = np.zeros(3)
    fc, fs = 0.1, 40.0; a_lpf = (2 * np.pi * fc / fs) / (1 + 2 * np.pi * fc / fs)
    scale_pos = np.array([1.0, 0.4, 1.0]); scale_neg = np.array([0.6, 0.4, 1.0])
    prev_bridge = {}; pico_target = {}; last_pico_k = -1
    arm_applied = DEFAULT_Q.copy()       # rate-limited teleop arm targets currently applied
    teleop_on = False
    blend_w = 0.0
    nsteps = int(duration / CTRL_DT)
    log = []; frames = []; fell_at = None
    pos0 = None
    for k in range(nsteps):
        t = k * CTRL_DT
        # ---- walking policy (100 Hz), velocity command default 0 = stand in place
        s = np.zeros(3) if walk_cmd is None else np.asarray(walk_cmd(t), float)
        raw = np.where(s >= 0, s * scale_pos, s * scale_neg)
        cmd = a_lpf * raw + (1 - a_lpf) * cmd
        q, qd = run.q(), run.qd()
        quat = run.sensor("imu_quaternion"); w = run.sensor("imu_angular_velocity")
        R = quat_to_mat(quat); g = -R.T @ np.array([0, 0, 1.0])
        q_obs = q.copy()
        if st.get("obs_arms") == "policy_target":
            # ablation: hide the real arm state from the policy (feed what the policy itself commanded)
            pol_arm = DEFAULT_Q.copy(); pol_arm[ACTIVE] += action * ACT_SCALE
            q_obs[ARM_IDX] = pol_arm[ARM_IDX]
        single = np.concatenate([(q_obs - DEFAULT_Q)[ACTIVE], qd[ACTIVE], action, w, g]) * OBS_SCALE
        single = np.clip(single, -100, 100)
        if hist is None:
            hist = np.tile(single, (HIST, 1)); single[44:66] = 0; hist = np.tile(single, (HIST, 1))
        else:
            hist = np.vstack([hist[1:], single])
        obs = np.concatenate([hist.reshape(-1), cmd *  np.array([2.0, 2.0, 1.0])])
        action = np.clip(pol(obs), -100, 100)
        q_pol = DEFAULT_Q.copy(); q_pol[ACTIVE] += action * ACT_SCALE

        # ---- Pico bridge at 60 Hz (sim time), through the exact retarget function
        if t >= pico_start:
            kk = int(math.floor((t - pico_start) * PICO_HZ + 1e-9))
            while last_pico_k < kk:
                last_pico_k += 1
                fr = pico_motion(motion, last_pico_k / PICO_HZ, last_pico_k)
                pico_target = bridge.retarget_pico_to_t800(fr, prev_bridge)
                prev_bridge = pico_target
            if not teleop_on:
                teleop_on = True; arm_applied = q_pol.copy()
        q_des = q_pol.copy()
        if teleop_on and st["arms"] != "policy":
            tgt = q_pol.copy()
            for name, idx in BRIDGE_MAP.items():
                if name == "waist_yaw" and st.get("waist") is False: continue
                if name in pico_target: tgt[idx] = pico_target[name]
            if st["arms"] == "blend":
                blend_w = min(1.0, blend_w + CTRL_DT / 1.0) * st["blend"]
                tgt_b = q_pol.copy()
                for idx in BRIDGE_MAP.values():
                    tgt_b[idx] = (1 - blend_w) * q_pol[idx] + blend_w * tgt[idx]
                tgt = tgt_b
            if "engage_ramp" in st:
                # smooth hand-over: blend from the policy arm target to the Pico target over engage_ramp seconds
                blend_w = min(1.0, (t - pico_start) / st["engage_ramp"])
                for idx in BRIDGE_MAP.values():
                    tgt[idx] = (1 - blend_w) * q_pol[idx] + blend_w * tgt[idx]
            if "rate" in st:
                step = st["rate"] * CTRL_DT
                for idx in BRIDGE_MAP.values():
                    arm_applied[idx] += np.clip(tgt[idx] - arm_applied[idx], -step, step)
                tgt = arm_applied
            for name, idx in BRIDGE_MAP.items():
                if name == "waist_yaw" and st.get("waist") is False: continue
                q_des[idx] = tgt[idx]

        for _ in range(sub):
            run.physics_step(q_des, kp_eff, KD)

        roll, pitch, yaw = rpy(d.qpos[3:7])
        up = d.qpos[2] > 0.55 and (1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2)) > math.cos(math.radians(45))
        if fell_at is None and not up: fell_at = t
        if pos0 is None and t >= pico_start: pos0 = d.qpos[:2].copy()
        q = run.q()
        pico_vec = [pico_target.get(n, np.nan) for n in BRIDGE_MAP if n != "waist_yaw"]
        log.append(dict(t=t, z=float(d.qpos[2]), roll=roll, pitch=pitch, yaw=yaw, x=float(d.qpos[0]), y=float(d.qpos[1]),
                        com=d.subtree_com[1].copy(), margin=support_margin(run) if k % 5 == 0 else np.nan,
                        q_arm=q[TRACK_IDX].copy(), pico=np.array(pico_vec, float),
                        applied=q_des[TRACK_IDX].copy(), pol_arm=q_pol[TRACK_IDX].copy(),
                        waist=float(q[12]), waist_pico=float(pico_target.get("waist_yaw", np.nan)),
                        arm_speed=float(np.max(np.abs(run.qd()[ARM_IDX])))))
        if render and k % 4 == 0: frames.append(run.frame())
        if fell_at is not None and t > fell_at + 1.0 and not render: break

    return summarize(log, fell_at, duration, motion, strategy, dict(latency_ms=latency_ms, damping=damping, frictionloss=frictionloss,
                     arm_gain=st.get("arm_gain", 1.0),
                     latency_mode=(latency_mode if latency_ms else "none")), pos0), log, frames


def summarize(log, fell_at, duration, motion, strategy, phys, pos0):
    L = {k: np.array([r[k] for r in log]) for k in log[0]}
    t = L["t"]; T_end = float(t[-1])
    sel = t >= 2.0   # teleop window
    if not sel.any(): sel = np.ones_like(t, dtype=bool)   # fell before teleop started
    trk = t >= 3.5   # tracking metrics skip the first 1.5 s (hand-over transient)
    if not trk.any(): trk = sel   # fell during hand-over: fall back to the whole teleop window
    err = np.abs(L["q_arm"][trk] - L["pico"][trk])
    err_on = np.abs(L["q_arm"][sel] - L["pico"][sel])
    valid = ~np.isnan(err)
    com = L["com"]; com0 = com[min(np.searchsorted(t, 2.0), len(t) - 1)]
    drift = np.linalg.norm(com[sel][:, :2] - com0[:2], axis=1)
    base_drift = np.linalg.norm(np.c_[L["x"][sel], L["y"][sel]] - (pos0 if pos0 is not None else np.array([L["x"][0], L["y"][0]])), axis=1)
    marg = L["margin"][~np.isnan(L["margin"])]
    res = dict(motion=motion, strategy=strategy, **phys,
               fell_at_s=fell_at, stood_full=fell_at is None, upright_s=(fell_at if fell_at is not None else duration),
               base_z_mean=float(L["z"][sel].mean()), base_z_min=float(L["z"][sel].min()),
               pitch_abs_max_deg=float(np.degrees(np.abs(L["pitch"][sel]).max())),
               roll_abs_max_deg=float(np.degrees(np.abs(L["roll"][sel]).max())),
               pitch_rms_deg=float(np.degrees(np.sqrt(np.mean(L["pitch"][sel] ** 2)))),
               roll_rms_deg=float(np.degrees(np.sqrt(np.mean(L["roll"][sel] ** 2)))),
               com_drift_max_m=float(drift.max()), com_drift_final_m=float(drift[-1]),
               base_xy_drift_max_m=float(base_drift.max()),
               support_margin_min_m=float(marg.min()) if len(marg) else None,
               arm_track_mae_rad=float(err[valid].mean()) if valid.any() else None,
               arm_track_max_rad=float(err[valid].max()) if valid.any() else None,
               arm_track_max_incl_handover_rad=float(np.nanmax(err_on)) if np.isfinite(err_on).any() else None,
               handover_arm_speed_max_rad_s=(float(L["arm_speed"][(t >= 2.0) & (t < 3.0)].max()) if ((t >= 2.0) & (t < 3.0)).any() else None),
               arm_speed_max_rad_s=float(L["arm_speed"][trk].max()),
               yaw_change_max_deg=float(np.degrees(np.abs(np.unwrap(L["yaw"])[sel] - L["yaw"][sel][0]).max())),
               stance_kept=(fell_at is None) and float(base_drift.max()) < 0.30,
               sim_end_s=T_end)
    return res

#!/usr/bin/env python3
"""Punch v2 harness: raised-elbow straight punch for the free-base T800 teleop sim.
Wraps t800_balance_teleop (left unchanged) by patching module-level functions at import time:
  - boxing mock-Pico motion ("box_punch", "box_punch_turn")
  - punch-tuned retarget mapping (original bridge file untouched)
  - knobs: retarget EMA alpha, arm-only Kp/Kd scale
  - extra per-step logging of elbow/wrist positions and optional camera choice for rendering
"""
import os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, mujoco
import t800_balance_teleop as T

_orig_motion = T.pico_motion
_orig_retarget = T.bridge.retarget_pico_to_t800
_orig_step = T.Run.physics_step
_orig_frame = T.Run.frame

CFG = dict(mapping="orig", alpha=None, arm_kp=1.0, arm_kd=1.0, cam=None, log=None, frames=None,
           render=False, w=640, h=480, follow=True)

# ---------------------------------------------------------------- boxing mock motion
# Pico coords as used by the bridge: x lateral (+ = robot left), y up, forward = -z.
def boxing_motion(name, t, seq=0):
    ramp = min(1.0, max(0.0, t / 1.0))
    lh, rh, head = T.L0.copy(), T.R0.copy(), np.zeros(3); head[1] = 1.65
    guard_l = np.array([0.06, 0.35, -0.10]); guard_r = np.array([-0.06, 0.35, -0.10])
    lh += ramp * guard_l; rh += ramp * guard_r
    if t > 1.0:
        f = 1.2; tt = t - 1.0
        def prof(u):
            u = u % 1.0
            if u < 0.22: return 0.5 - 0.5 * math.cos(math.pi * u / 0.22)
            if u < 0.32: return 1.0
            if u < 0.62: return 0.5 + 0.5 * math.cos(math.pi * (u - 0.32) / 0.30)
            return 0.0
        pl = prof(f * tt); pr = prof(f * tt + 0.5)
        lh += np.array([0.05 * pl, 0.05 * pl, -0.38 * pl])
        rh += np.array([-0.05 * pr, 0.05 * pr, -0.38 * pr])
        if name == "box_punch_turn":
            head[0] = 1.2 * math.sin(2 * math.pi * 0.4 * t)
    return T._frame(t, seq, lh, rh, head)

# ---------------------------------------------------------------- punch-tuned retarget
TUNE = dict(
    guard_sp=-0.80, guard_ep=-1.65,      # guard: upper arm forward, elbow bent
    punch_sp=-1.30, punch_ep=-0.08,      # apex: upper arm near horizontal, elbow near straight
    fwd_full=0.36,                       # forward hand travel (m) from guard to full extension
    guard_up=0.30,                       # hand rise (m) at which guard is fully engaged
    guard_fwd=0.10,                      # forward offset of the guard hands
    guard_sr=0.22, punch_sr=0.12,
)

DEFAULT_TUNE = dict(TUNE)

def _clamp(v, lo, hi): return max(lo, min(hi, v))

def tuned_retarget(frame, prev, alpha=0.35):
    out = {}
    for side, key, sgn in (("left", "left_controller", 1.0), ("right", "right_controller", -1.0)):
        h = frame[key]["pos"]; h0 = T.L0 if side == "left" else T.R0
        fwd = -(h[2] - h0[2]); up = h[1] - h0[1]
        g = _clamp(up / TUNE["guard_up"], 0.0, 1.0)
        p = _clamp((fwd - TUNE["guard_fwd"] * g) / TUNE["fwd_full"], 0.0, 1.0)
        p = p * p * (3 - 2 * p)
        sp = TUNE["guard_sp"] * g + p * (TUNE["punch_sp"] - TUNE["guard_sp"]) * g
        ep = -0.25 + g * (TUNE["guard_ep"] + 0.25) + p * (TUNE["punch_ep"] - TUNE["guard_ep"]) * g
        sr = sgn * (0.15 + g * (TUNE["guard_sr"] - 0.15) + p * (TUNE["punch_sr"] - TUNE["guard_sr"]) * g)
        lim = T.bridge.JOINT_LIMITS
        out[side + "_shoulder_pitch"] = _clamp(sp, *lim[side + "_shoulder_pitch"])
        out[side + "_shoulder_roll"] = _clamp(sr, *lim[side + "_shoulder_roll"])
        out[side + "_elbow_pitch"] = _clamp(ep, *lim[side + "_elbow_pitch"])
    out["waist_yaw"] = _clamp(frame["head"]["pos"][0] * 0.5, *T.bridge.JOINT_LIMITS["waist_yaw"])
    a = CFG["alpha"] if CFG["alpha"] is not None else alpha
    return {k: round(a * v + (1 - a) * prev.get(k, v), 4) for k, v in out.items()}

def _motion(name, t, seq=0):
    if name.startswith("box_"): return boxing_motion(name, t, seq)
    return _orig_motion(name, t, seq)

def _retarget(frame, prev, alpha=0.35):
    if CFG["mapping"] == "tuned": return tuned_retarget(frame, prev, alpha)
    if CFG["alpha"] is not None: return _orig_retarget(frame, prev, CFG["alpha"])
    return _orig_retarget(frame, prev, alpha)

def _step(self, q_des, kp, kd):
    if CFG["arm_kp"] != 1.0 or CFG["arm_kd"] != 1.0:
        kp = kp.copy(); kd = kd.copy()
        for i in T.ARM_IDX:
            kp[i] *= CFG["arm_kp"]; kd[i] *= CFG["arm_kd"]
    r = _orig_step(self, q_des, kp, kd)
    return r

def body_pts(run):
    """Elbow/wrist positions relative to the shoulder, expressed in the base frame (x fwd, z up)."""
    m, d = run.m, run.d
    jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    R = d.xmat[bid("LINK_BASE")].reshape(3, 3)
    out = []
    for sh, el, wr in (("J13_SHOULDER_PITCH_L", "J16_ELBOW_PITCH_L", "LINK_WRIST_END_L"),
                       ("J18_SHOULDER_PITCH_R", "J21_ELBOW_PITCH_R", "LINK_WRIST_END_R")):
        S = d.xanchor[jid(sh)]; E = d.xanchor[jid(el)]; W = d.xpos[bid(wr)]
        e = R.T @ (E - S); w = R.T @ (W - S)
        out += [float(e[2]), float(w[0]), float(w[2]), float(W[0]), float(W[1]), float(W[2])]
    return out   # per side: elbow_dz, wrist_fwd, wrist_dz, wrist world xyz

_cur = {}
_orig_init = T.Run.__init__
def _init(self, *a, **k):
    _orig_init(self, *a, **k)
    _cur["run"] = self; _cur["pts"] = []; _cur["n"] = 0; _cur["frames"] = []
T.Run.__init__ = _init

def _step_logged(self, q_des, kp, kd):
    _step(self, q_des, kp, kd)
    _cur["n"] += 1
    if _cur["n"] % 5 == 0:            # once per 10 ms control step
        _cur["pts"].append(body_pts(self))
        if CFG["render"] and (_cur["n"] // 5) % 4 == 0:
            _cur["frames"].append(render_frame(self))

def render_frame(self, w=None, h=None):
    w = w or CFG["w"]; h = h or CFG["h"]
    if self.renderer is None or getattr(self, "_rw", None) != (w, h):
        if self.renderer is not None: self.renderer.close()
        self.renderer = mujoco.Renderer(self.m, height=h, width=w); self._rw = (w, h)
        self.cam = mujoco.MjvCamera()
    cam = CFG["cam"] or dict(azimuth=135, elevation=-12, distance=3.0)
    self.cam.azimuth = cam["azimuth"]; self.cam.elevation = cam["elevation"]; self.cam.distance = cam["distance"]
    self.cam.lookat[:] = [self.d.qpos[0], self.d.qpos[1], cam.get("lookz", 0.9)]
    self.renderer.update_scene(self.d, camera=self.cam)
    return self.renderer.render()

T.pico_motion = _motion
T.bridge.retarget_pico_to_t800 = _retarget
T.Run.physics_step = _step_logged

def set_strategy(name, base="recommended", **kw):
    T.STRATEGIES[name] = dict(T.STRATEGIES[base], **kw)
    return name

def run(motion, strategy, mapping="orig", alpha=None, arm_kp=1.0, arm_kd=1.0, render=False, cam=None,
        duration=20.0, **kw):
    CFG.update(mapping=mapping, alpha=alpha, arm_kp=arm_kp, arm_kd=arm_kd, render=render, cam=cam)
    res, log, _ = T.simulate(motion, strategy, duration=duration, render=False, **kw)
    pts = np.array(_cur["pts"])
    pts = pts[len(pts) - len(log):]   # drop the 0.5 s PD-stand steps logged before the control loop
    return res, log, pts, list(_cur["frames"])

def punch_metrics(res, log, pts, t_from=3.5):
    t = np.array([r["t"] for r in log])
    n = min(len(t), len(pts)); t = t[:n]; pts = pts[:n]
    sel = t >= t_from
    if sel.sum() < 2: sel = t >= min(2.0, t[-1] * 0.5)
    q = np.array([r["q_arm"] for r in log])[:n]     # TRACK_IDX = [13,14,16,18,19,21]
    el_dz = np.maximum(pts[:, 0], pts[:, 6])
    wr_fwd = np.maximum(pts[:, 1], pts[:, 7])
    # wrist speed (world) max over both hands
    sp = []
    for off in (3, 9):
        w = pts[:, off:off + 3]
        v = np.linalg.norm(np.diff(w, axis=0), axis=1) / 0.01
        sp.append(v)
    sp = np.maximum(*sp)
    sps = sp[t[1:] >= t_from]
    if len(sps) == 0: sps = sp if len(sp) else np.array([0.0])
    # per-punch peak: 95th percentile is robust; also max
    out = dict(
        fell_at_s=res["fell_at_s"], stance_kept=bool(res["stance_kept"]),
        base_z_min=round(res["base_z_min"], 3),
        pitch_max_deg=round(res["pitch_abs_max_deg"], 2), roll_max_deg=round(res["roll_abs_max_deg"], 2),
        drift_max_m=round(res["base_xy_drift_max_m"], 3), yaw_max_deg=round(res["yaw_change_max_deg"], 1),
        shoulder_pitch_min=round(float(min(q[sel, 0].min(), q[sel, 3].min())), 3),
        elbow_pitch_max=round(float(max(q[sel, 2].max(), q[sel, 5].max())), 3),
        elbow_pitch_min=round(float(min(q[sel, 2].min(), q[sel, 5].min())), 3),
        elbow_dz_max_m=round(float(el_dz[sel].max()), 3),
        elbow_dz_p95_m=round(float(np.percentile(el_dz[sel], 95)), 3),
        wrist_fwd_max_m=round(float(wr_fwd[sel].max()), 3),
        wrist_fwd_p95_m=round(float(np.percentile(wr_fwd[sel], 95)), 3),
        wrist_speed_max_m_s=round(float(sps.max()), 2),
        wrist_speed_p99_m_s=round(float(np.percentile(sps, 99)), 2),
        track_mae=None if res["arm_track_mae_rad"] is None else round(res["arm_track_mae_rad"], 3),
    )
    return out

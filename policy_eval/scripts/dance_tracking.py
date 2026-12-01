"""Python re-implementation of engineai_robotics_native_sdk rl_dance_example (whole-body motion tracking, BeyondMimic-style) for T800 in MuJoCo.
Obs: command(ref joint pos+vel, 50) | motion_anchor_ori_b(6) | base_ang_vel(3) | joint_pos rel(25) | joint_vel(25) | last actions(25) = 134. 50 Hz."""
import os, sys, time, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
R = f"{ROOT}/repos"
ap = argparse.ArgumentParser()
ap.add_argument("--variant", choices=["sdk_mnn", "rllab_onnx"], default="sdk_mnn")
ap.add_argument("--init", choices=["ref", "stand"], default="ref")
ap.add_argument("--render", type=int, default=1)
ap.add_argument("--npz", default=None)
ap.add_argument("--mode", choices=["policy","pd_replay"], default="policy")
ap.add_argument("--tag", default=None)
args = ap.parse_args()
if args.variant == "sdk_mnn":
    pol = MnnPolicy(f"{R}/engineai_robotics_native_sdk/assets/config/t800/rl_dance_example/policies/dance.mnn", "obs", "actions")
    npz = np.load(f"{R}/engineai_robotics_native_sdk/assets/config/t800/rl_dance_example/trajectories/dance.npz")
else:
    pol = OnnxPolicy(f"{R}/engineai_rl_lab/logs/rsl_rl/tracking_t800/2026-06-28_20-47-15/exported/policy.onnx")
    npz = np.load(f"{R}/engineai_rl_lab/datasets/tracking/t800/dance_t800.npz")
if args.npz: npz = np.load(args.npz)
tag = args.tag or f"dance_{args.variant}_init{args.init}"
PJ = [str(n) for n in npz["joint_names"]]  # policy joint order (Isaac order)
p2d = np.array([JOINTS.index(n) for n in PJ])
default_pos = np.array([-0.06,-0.06,0,0,0,0,0,0,0,0,0.15,-0.15,0,0.12,0.12,0,0,-0.06,-0.06,-0.25,-0.25,0,0,0,0])
kp_p = np.array([180,180,100,100,100,50,50,50,100,100,50,50,50,180,180,50,50,40,40,50,50,40,40,50,50], float)
kd_p = np.array([5,5,3,3,3,.3,.3,.3,3,3,.3,.3,.3,5,5,.3,.3,2,2,.3,.3,2,2,.3,.3])
ascale = np.array([.5,.5,.2,.2,.2,.2,.2,.2,.2,.2,.2,.2,.2,.5,.5,.05,.05,.5,.5,.2,.2,.2,.2,0.0,0.0])
if args.variant == "rllab_onnx":  # ONNX metadata action_scale (elbow yaw 0.05 instead of SDK yaml 0.0)
    ascale = np.array([.5,.5,.2,.2,.2,.2,.2,.2,.2,.2,.2,.2,.2,.5,.5,.05,.05,.5,.5,.2,.2,.2,.2,.05,.05])
dq0 = np.zeros(25); kp = np.zeros(25); kd = np.zeros(25)
dq0[p2d] = default_pos; kp[p2d] = kp_p; kd[p2d] = kd_p
ref_q, ref_qd = npz["joint_pos"], npz["joint_vel"]; ref_pos, ref_quat = npz["body_pos_w"][:, 0], npz["body_quat_w"][:, 0]
N = len(ref_q); DT = 0.02
sim = Sim(); m, d = sim.m, sim.d
lo = m.jnt_range[sim.jid, 0]; hi = m.jnt_range[sim.jid, 1]
if args.init == "ref":
    d.qpos[:3] = ref_pos[0]; d.qpos[3:7] = ref_quat[0]; qi = np.zeros(25); qi[p2d] = ref_q[0]; d.qpos[sim.qadr] = qi
    d.qpos[2] += 0.0
else:
    d.qpos[sim.qadr] = dq0
mujoco.mj_forward(m, d)
if args.init == "stand": sim.pd_step(dq0, kp, kd, 250)
def yawrot(Rm): y = np.arctan2(Rm[1, 0], Rm[0, 0]); c, s = np.cos(y), np.sin(y); return np.array([[c,-s,0],[s,c,0],[0,0,1]])
Rb0 = quat_to_mat(sim.sensor("imu_quaternion")); Rr0 = quat_to_mat(ref_quat[0])
Yb, Yr = yawrot(Rb0), yawrot(Rr0)
action = np.zeros(25); frames = []; err_q, err_ori, err_z, err_xy = [], [], [], []; inf_ms = []; loop_ms = []; fell = None
p_body0 = d.qpos[:3].copy()
for k in range(N):
    t0 = time.perf_counter()
    q = np.clip(sim.q(), lo, hi); qd = sim.qd()
    Rl = quat_to_mat(sim.sensor("imu_quaternion")); w = sim.sensor("imu_angular_velocity")
    Rr = quat_to_mat(ref_quat[k])
    ori_b = (Yb.T @ Rl).T @ (Yr.T @ Rr)
    obs = np.concatenate([ref_q[k], ref_qd[k], ori_b[:, :2].reshape(-1), w, (q - dq0)[p2d], qd[p2d], action])
    ti = time.perf_counter(); action = pol(obs); inf_ms.append((time.perf_counter() - ti) * 1e3)
    q_des = dq0.copy(); q_des[p2d] += action * ascale
    if args.mode == "pd_replay": q_des = dq0.copy(); q_des[p2d] = ref_q[min(k + 1, N - 1)]
    sim.pd_step(q_des, kp, kd, int(round(DT / m.opt.timestep)))
    loop_ms.append((time.perf_counter() - t0) * 1e3)
    # tracking error vs reference frame k+1 (state after stepping)
    j = min(k + 1, N - 1)
    err_q.append(np.sqrt(np.mean((sim.q()[p2d] - ref_q[j]) ** 2)))
    Ra = Yb.T @ quat_to_mat(d.qpos[3:7]); Rra = Yr.T @ quat_to_mat(ref_quat[j])
    err_ori.append(np.rad2deg(np.arccos(np.clip((np.trace(Ra.T @ Rra) - 1) / 2, -1, 1))))
    err_z.append(abs(d.qpos[2] - ref_pos[j, 2]))
    pb = Yb.T @ (d.qpos[:3] - p_body0); pr = Yr.T @ (ref_pos[j] - ref_pos[0]); err_xy.append(np.linalg.norm(pb[:2] - pr[:2]))
    if fell is None and not sim.upright(): fell = k * DT
    if args.render and k % 2 == 0: frames.append(sim.frame())
res = dict(variant=args.variant, mode=args.mode, ref=args.npz or "builtin", init=args.init, ref_frames=N, ref_seconds=N * DT, control_hz=1 / DT,
           fell_at_s=fell, time_upright_s=fell if fell is not None else N * DT,
           joint_rmse_rad_mean=float(np.mean(err_q)), joint_rmse_rad_p95=float(np.percentile(err_q, 95)),
           anchor_ori_err_deg_mean=float(np.mean(err_ori)), anchor_ori_err_deg_max=float(np.max(err_ori)),
           base_height_err_m_mean=float(np.mean(err_z)), base_xy_drift_m_final=float(err_xy[-1]), base_xy_drift_m_max=float(np.max(err_xy)),
           inference_ms_mean=float(np.mean(inf_ms)), inference_ms_p99=float(np.percentile(inf_ms, 99)),
           loop_ms_mean_excl_render=float(np.mean(loop_ms)), realtime_factor_excl_render=float(DT * 1e3 / np.mean(loop_ms)))
out = f"{ROOT}/results/{tag}"
json.dump(res, open(out + "_metrics.json", "w"), indent=1)
np.savez(out + "_errors.npz", err_q=err_q, err_ori=err_ori, err_z=err_z, err_xy=err_xy)
print(json.dumps(res, indent=1))
if frames: save_video(frames, out + ".mp4", 25); save_sheet(frames, out + "_frames.png", 6, tag)

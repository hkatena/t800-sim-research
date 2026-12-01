"""Python re-implementation of engineai_robotics_native_sdk rl_walking_example runner (T800) in MuJoCo.
Obs/action layout copied from src/runner/rl_walking_example/src/rl_walking_example_runner.cc + assets/config/t800/rl_walking_example/default.yaml"""
import os, sys, time, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--policy", default=f"{ROOT}/repos/engineai_robotics_native_sdk/assets/config/t800/rl_walking_example/policy/t800_260618_165257_30000.mnn")
ap.add_argument("--tag", default="walk_sdk_t800")
ap.add_argument("--render", type=int, default=1)
ap.add_argument("--push", type=float, default=0.0, help="lateral push impulse velocity m/s at t=17s")
args = ap.parse_args()

ACTIVE = list(range(12)) + list(range(13, 23))  # 22 joints, legs + arms
default_q = np.array([-0.06,0,0,0.12,-0.06,0, -0.06,0,0,0.12,-0.06,0, 0, 0,0.15,0,-0.25,0, 0,-0.15,0,-0.25,0, 0,0])
kp = np.array([180,100,100,180,40,40, 180,100,100,180,40,40, 100, 60,50,50,60,50, 60,50,50,60,50, 100,100], float)
kd = np.array([5,3,3,5,.3,.3, 5,3,3,5,.3,.3, 5, .3,.3,.3,.3,.3, .3,.3,.3,.3,.3, 1,1], float)
act_scale = np.array([.5,.2,.2,.5,.5,.2, .5,.2,.2,.5,.5,.2, .2,.2,.05,.2,.05, .2,.2,.05,.2,.05])
NOBS, HIST, CTRL_DT = 72, 15, 0.01
obs_scale = np.concatenate([np.ones(22) * 1.0, np.ones(22) * 0.05, np.ones(22), np.ones(3) * 1.0, np.ones(3) * 1.0])
cmd_scale = np.array([2.0, 2.0, 1.0])
# gamepad -> command scales
scale_pos = np.array([1.0, 0.4, 1.0]); scale_neg = np.array([0.6, 0.4, 1.0])
fc, fs = 0.1, 40.0; a_lpf = (2 * np.pi * fc / fs) / (1 + 2 * np.pi * fc / fs)

def stick(t):  # (LeftStick_X -> vx, LeftStick_Y -> vy, RightStick_Y -> yaw)
    if t < 3: return np.zeros(3)
    if t < 11: return np.array([0.5, 0, 0])
    if t < 15: return np.array([0.5, 0, 0.5])
    return np.zeros(3)

pol = MnnPolicy(args.policy, "input", "output")
sim = Sim(); m, d = sim.m, sim.d
d.qpos[sim.qadr] = default_q
mujoco.mj_forward(m, d)
sim.pd_step(default_q, kp, kd, 250)  # 0.5 s PD stand (SDK pd_stand before policy)

hist = None; action = np.zeros(22); cmd = np.zeros(3)
T = 20.0; nsteps = int(T / CTRL_DT); sub = int(round(CTRL_DT / m.opt.timestep))
frames, log = [], []
inf_ms, loop_ms = [], []
fell_at = None; pos0 = d.qpos[:2].copy()
for k in range(nsteps):
    t = k * CTRL_DT
    t0 = time.perf_counter()
    s = stick(t); raw = np.where(s >= 0, s * scale_pos, s * scale_neg)
    cmd = a_lpf * raw + (1 - a_lpf) * cmd
    q, qd = sim.q(), sim.qd()
    quat = sim.sensor("imu_quaternion"); w = sim.sensor("imu_angular_velocity")
    R = quat_to_mat(quat); g = -R.T @ np.array([0, 0, 1.0])
    single = np.concatenate([(q - default_q)[ACTIVE], qd[ACTIVE], action, w, g]) * obs_scale
    single = np.clip(single, -100, 100)
    if hist is None: hist = np.tile(single, (HIST, 1)); action = np.zeros(22); single[44:66] = 0; hist = np.tile(single, (HIST, 1))
    else: hist = np.vstack([hist[1:], single])
    obs = np.concatenate([hist.reshape(-1), cmd * cmd_scale])
    ti = time.perf_counter(); action = np.clip(pol(obs), -100, 100); inf_ms.append((time.perf_counter() - ti) * 1e3)
    q_des = default_q.copy(); q_des[ACTIVE] += action * act_scale
    if args.push and abs(t - 17.0) < 1e-6: d.qvel[1] += args.push
    sim.pd_step(q_des, kp, kd, sub)
    loop_ms.append((time.perf_counter() - t0) * 1e3)
    if fell_at is None and not sim.upright(): fell_at = t
    # body-frame velocity
    Rb = quat_to_mat(d.qpos[3:7]); vb = Rb.T @ d.qvel[:3]
    log.append(dict(t=round(t, 3), cmd=cmd.round(3).tolist(), vx_b=float(vb[0]), vy_b=float(vb[1]), wz=float(d.qvel[5]), z=float(d.qpos[2]), x=float(d.qpos[0]), y=float(d.qpos[1])))
    if args.render and k % 4 == 0: frames.append(sim.frame())

L = log
def mean_v(a, b, key): xs = [r[key] for r in L if a <= r["t"] < b]; return float(np.mean(xs)) if xs else None
res = dict(policy=args.policy.split("/repos/")[-1], sim_seconds=T, control_hz=1 / CTRL_DT, fell_at_s=fell_at,
           time_upright_s=(fell_at if fell_at is not None else T),
           mean_vx_stand_0_3s=mean_v(1, 3, "vx_b"), mean_vx_cmd_window_7_11s=mean_v(7, 11, "vx_b"), cmd_vx_at_11s=[r for r in L if r["t"] >= 10.99][0]["cmd"][0],
           mean_wz_turn_12_15s=mean_v(12, 15, "wz"), mean_vx_turn_12_15s=mean_v(12, 15, "vx_b"),
           mean_vx_stop_18_20s=mean_v(18, 20, "vx_b"), base_z_mean=float(np.mean([r["z"] for r in L])), base_z_min=float(np.min([r["z"] for r in L])),
           distance_xy_m=float(np.linalg.norm(d.qpos[:2] - pos0)),
           inference_ms_mean=float(np.mean(inf_ms)), inference_ms_p99=float(np.percentile(inf_ms, 99)),
           loop_ms_mean_excl_render=float(np.mean(loop_ms)), realtime_factor_excl_render=float(CTRL_DT * 1e3 / np.mean(loop_ms)), push=args.push)
out = f"{ROOT}/results/{args.tag}"
json.dump(res, open(out + "_metrics.json", "w"), indent=1); json.dump(L, open(out + "_log.json", "w"))
print(json.dumps(res, indent=1))
if frames: save_video(frames, out + ".mp4", 25); save_sheet(frames, out + "_frames.png", 6, args.tag)

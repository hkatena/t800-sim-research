"""AMP velocity-tracking T800 policy (engineai_rl_lab logs/rsl_rl/amp_velocity_flat_t800, ONNX) in MuJoCo.
Obs layout = SDK src/runner/rl_lab (term-major, 15-step history oldest->newest, RowMajor): jpos(23)x15, jvel(23)x15, act(23)x15, angvel(3)x15, grav(3)x15, cmd(3). 100 Hz."""
import os, sys, time, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
ap = argparse.ArgumentParser()
ap.add_argument("--run", default="2026-09-18_12-15-11")
ap.add_argument("--render", type=int, default=1)
ap.add_argument("--push", type=float, default=0.0)
args = ap.parse_args()
pol = OnnxPolicy(f"{ROOT}/repos/engineai_rl_lab/logs/rsl_rl/amp_velocity_flat_t800/{args.run}/export/model_19999.onnx")
tag = f"amp_t800_{args.run}" + (f"_push{args.push}" if args.push else "")
A = list(range(23)); H = 15; DT = 0.01
default_q = np.array([-0.06,0,0,0.12,-0.06,0, -0.06,0,0,0.12,-0.06,0, 0, 0,0.15,0,-0.25,0, 0,-0.15,0,-0.25,0, 0,0])
kp = np.array([180,100,100,180,40,40, 180,100,100,180,40,40, 100, 60,50,50,60,50, 60,50,50,60,50, 100,100], float)
kd = np.array([5,3,3,5,.3,.3, 5,3,3,5,.3,.3, 5, .3,.3,.3,.3,.3, .3,.3,.3,.3,.3, 1,1], float)
asc = np.array([.5,.2,.2,.5,.5,.2, .5,.2,.2,.5,.5,.2, .2, .2,.2,.05,.2,.05, .2,.2,.05,.2,.05])
def command(t):
    if t < 2: return np.zeros(3)
    if t < 10: return np.array([0.6, 0, 0])
    if t < 14: return np.array([0.6, 0, 0.4])
    if t < 18: return np.array([0.8, 0, 0])
    return np.zeros(3)
sim = Sim(); m, d = sim.m, sim.d
d.qpos[sim.qadr] = default_q; mujoco.mj_forward(m, d); sim.pd_step(default_q, kp, kd, 250)
hist = None; action = np.zeros(23); T = 20.0; frames = []; L = []; inf_ms = []; loop_ms = []; fell = None; p0 = d.qpos[:2].copy()
for k in range(int(T / DT)):
    t = k * DT; t0 = time.perf_counter(); cmd = command(t)
    q, qd = sim.q(), sim.qd(); Rm = quat_to_mat(sim.sensor("imu_quaternion")); w = sim.sensor("imu_angular_velocity"); g = -Rm.T @ np.array([0, 0, 1.0])
    terms = [(q - default_q)[A], qd[A], action, w, g]
    if hist is None: hist = [np.tile(x, (H, 1)) for x in terms]
    else: hist = [np.vstack([h[1:], x]) for h, x in zip(hist, terms)]
    obs = np.concatenate([h.reshape(-1) for h in hist] + [cmd])
    ti = time.perf_counter(); action = np.clip(pol(obs), -100, 100); inf_ms.append((time.perf_counter() - ti) * 1e3)
    q_des = default_q.copy(); q_des[A] += action * asc
    if args.push and abs(t - 16.0) < 1e-6: d.qvel[1] += args.push
    sim.pd_step(q_des, kp, kd, 5); loop_ms.append((time.perf_counter() - t0) * 1e3)
    if fell is None and not sim.upright(): fell = t
    Rb = quat_to_mat(d.qpos[3:7]); vb = Rb.T @ d.qvel[:3]
    L.append(dict(t=t, cmd=cmd.tolist(), vx=float(vb[0]), vy=float(vb[1]), wz=float(d.qvel[5]), z=float(d.qpos[2])))
    if args.render and k % 4 == 0: frames.append(sim.frame())
mv = lambda a, b, key: float(np.mean([r[key] for r in L if a <= r["t"] < b]))
res = dict(run=args.run, sim_seconds=T, control_hz=100, fell_at_s=fell, time_upright_s=fell if fell is not None else T,
           vx_stand_0_2=mv(0.5, 2, "vx"), vx_cmd0p6_6_10=mv(6, 10, "vx"), wz_cmd0p4_11_14=mv(11, 14, "wz"), vx_turn_11_14=mv(11, 14, "vx"),
           vx_cmd0p8_16_18=mv(16, 18, "vx") if not args.push else None, vx_stop_19_20=mv(19, 20, "vx"),
           base_z_min=float(min(r["z"] for r in L)), distance_m=float(np.linalg.norm(d.qpos[:2] - p0)),
           inference_ms_mean=float(np.mean(inf_ms)), inference_ms_p99=float(np.percentile(inf_ms, 99)),
           realtime_factor_excl_render=float(DT * 1e3 / np.mean(loop_ms)), push=args.push)
out = f"{ROOT}/results/{tag}"; json.dump(res, open(out + "_metrics.json", "w"), indent=1); json.dump(L, open(out + "_log.json", "w"))
print(json.dumps(res, indent=1))
if frames: save_video(frames, out + ".mp4", 25); save_sheet(frames, out + "_frames.png", 6, tag)

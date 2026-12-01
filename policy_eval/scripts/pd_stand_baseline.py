"""No-policy baseline: hold the default standing pose with joint PD only (same gains as the walk policy). Optional --push (m/s, base y) at t=5 s."""
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
ap = argparse.ArgumentParser(); ap.add_argument("--push", type=float, default=0.0); args = ap.parse_args()
dq = np.array([-0.06,0,0,0.12,-0.06,0, -0.06,0,0,0.12,-0.06,0, 0, 0,0.15,0,-0.25,0, 0,-0.15,0,-0.25,0, 0,0])
kp = np.array([180,100,100,180,40,40,180,100,100,180,40,40,100,60,50,50,60,50,60,50,50,60,50,100,100], float)
kd = np.array([5,3,3,5,.3,.3,5,3,3,5,.3,.3,5,.3,.3,.3,.3,.3,.3,.3,.3,.3,.3,1,1])
s = Sim(); s.d.qpos[s.qadr] = dq; mujoco.mj_forward(s.m, s.d); fell = None
for k in range(2000):
    if args.push and k == 500: s.d.qvel[1] += args.push
    s.pd_step(dq, kp, kd, 5)
    if fell is None and not s.upright(): fell = k * 0.01
res = dict(baseline="pd_stand_no_policy", push=args.push, fell_at_s=fell, final_base_z=float(s.d.qpos[2]))
os.makedirs(f"{ROOT}/results", exist_ok=True); json.dump(res, open(f"{ROOT}/results/pd_stand_baseline_metrics.json", "w"), indent=1); print(res)

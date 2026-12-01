import os, sys, pickle, numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT
src, dst = sys.argv[1], sys.argv[2]
P = pickle.load(open(src, "rb")); q = P["qpos"]; fps = P["fps"]; jn = P["joint_names"]
PJ = [str(n) for n in np.load(f"{ROOT}/repos/engineai_robotics_native_sdk/assets/config/t800/rl_dance_example/trajectories/dance.npz")["joint_names"]]
idx = [jn.index(n) for n in PJ]
t_src = np.arange(len(q)) / fps; t = np.arange(0, t_src[-1], 1 / 50.0)
J = np.stack([np.interp(t, t_src, q[:, 7 + i]) for i in idx], 1)
pos = np.stack([np.interp(t, t_src, q[:, k]) for k in range(3)], 1)
rots = Rot.from_quat(q[:, [4, 5, 6, 3]]); quat = Slerp(t_src, rots)(t).as_quat()[:, [3, 0, 1, 2]]
Jv = np.gradient(J, 1 / 50.0, axis=0)
bp = np.zeros((len(t), 30, 3)); bq = np.zeros((len(t), 30, 4)); bp[:, 0] = pos; bq[:, 0] = quat
np.savez(dst, fps=np.array([50]), joint_pos=J.astype(np.float32), joint_vel=Jv.astype(np.float32), body_pos_w=bp.astype(np.float32), body_quat_w=bq.astype(np.float32), joint_names=np.array(PJ))
print(dst, J.shape)

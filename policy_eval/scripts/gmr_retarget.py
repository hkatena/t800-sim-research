"""Headless GMR (engineai fork) LAFAN1 BVH -> T800 retargeting + kinematic playback render + quality metrics."""
import os, sys, time, json, argparse, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from general_motion_retargeting import GeneralMotionRetargeting as GMR, ROBOT_XML_DICT
from general_motion_retargeting.utils.lafan1 import load_bvh_file
ap = argparse.ArgumentParser(); ap.add_argument("--bvh", required=True); ap.add_argument("--start", type=int, default=0); ap.add_argument("--frames", type=int, default=600)
args = ap.parse_args()
name = args.bvh.split("/")[-1].replace(".bvh", "")
tag = f"gmr_t800_{name}_{args.start}_{args.frames}"
t0 = time.perf_counter(); data, h = load_bvh_file(args.bvh, format="lafan1"); tload = time.perf_counter() - t0
data = data[args.start:args.start + args.frames]
rt = GMR(src_human="bvh_lafan1", tgt_robot="engineai_t800", actual_human_height=h)
xml = str(ROBOT_XML_DICT["engineai_t800"]); m = mujoco.MjModel.from_xml_path(xml); d = mujoco.MjData(m)
jn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, m.njnt)]
qs, ik_ms, errs = [], [], []
for fr in data:
    ti = time.perf_counter(); q = rt.retarget(fr); ik_ms.append((time.perf_counter() - ti) * 1e3); qs.append(q.copy())
    try: errs.append(float(rt.error2()) if hasattr(rt, "error2") else float(rt.error1()))
    except Exception: pass
qs = np.array(qs)
# quality metrics
lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
viol = np.mean((qs[:, 7:] < lo - 1e-3) | (qs[:, 7:] > hi + 1e-3))
fps = 30.0; frames = []; foot_z = []; skate = []
r = mujoco.Renderer(m, 480, 640); cam = mujoco.MjvCamera(); cam.azimuth = 135; cam.elevation = -15; cam.distance = 3.2
fl = [i for i in range(m.nbody) if "ANKLE_ROLL" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or "")]
prev = None
for k, q in enumerate(qs):
    d.qpos[:] = q; mujoco.mj_forward(m, d)
    fz = [d.xpos[b][2] for b in fl]; foot_z.append(min(fz))
    if prev is not None:
        for b, pz in zip(fl, prev):
            if d.xpos[b][2] < 0.12: skate.append(np.linalg.norm(d.xpos[b][:2] - pz[:2]) * fps)
    prev = [d.xpos[b].copy() for b in fl]
    if k % 2 == 0:
        cam.lookat[:] = [q[0], q[1], 0.8]; r.update_scene(d, cam); frames.append(r.render())
res = dict(clip=name, start=args.start, frames=len(qs), seconds=len(qs) / fps, human_height_m=float(h), bvh_load_s=tload,
           ik_ms_mean=float(np.mean(ik_ms)), ik_ms_p99=float(np.percentile(ik_ms, 99)), retarget_fps=float(1e3 / np.mean(ik_ms)),
           joint_limit_violation_frac=float(viol), root_z_min=float(qs[:, 2].min()), root_z_mean=float(qs[:, 2].mean()),
           foot_z_min=float(np.min(foot_z)), foot_skate_speed_m_s_median=float(np.median(skate)) if skate else None,
           ik_error_mean=float(np.mean(errs)) if errs else None, robot_xml=xml.split("GMR/")[-1], n_dof=int(qs.shape[1] - 7), joint_names=jn)
out = f"{ROOT}/results/{tag}"; json.dump(res, open(out + "_metrics.json", "w"), indent=1)
pickle.dump(dict(fps=fps, qpos=qs, joint_names=jn), open(out + ".pkl", "wb"))
save_video(frames, out + ".mp4", 15); save_sheet(frames, out + "_frames.png", 6, tag)
print(json.dumps({k: v for k, v in res.items() if k != "joint_names"}, indent=1))

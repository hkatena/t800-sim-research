import os, time, json
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco

ROOT = os.environ.get("T800_EVAL_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCENE = f"{ROOT}/sim/t800/xml/scene.xml"
JOINTS = ["J00_HIP_PITCH_L","J01_HIP_ROLL_L","J02_HIP_YAW_L","J03_KNEE_PITCH_L","J04_ANKLE_PITCH_L","J05_ANKLE_ROLL_L",
          "J06_HIP_PITCH_R","J07_HIP_ROLL_R","J08_HIP_YAW_R","J09_KNEE_PITCH_R","J10_ANKLE_PITCH_R","J11_ANKLE_ROLL_R",
          "J12_TORSO_YAW","J13_SHOULDER_PITCH_L","J14_SHOULDER_ROLL_L","J15_SHOULDER_YAW_L","J16_ELBOW_PITCH_L","J17_ELBOW_YAW_L",
          "J18_SHOULDER_PITCH_R","J19_SHOULDER_ROLL_R","J20_SHOULDER_YAW_R","J21_ELBOW_PITCH_R","J22_ELBOW_YAW_R","J23_HEAD_PITCH","J24_HEAD_YAW"]

class MnnPolicy:
    def __init__(self, path, inp, out):
        import MNN.nn as nn, MNN.expr as F
        self.F = F
        self.net = nn.load_module_from_file(path, [inp], [out])
    def __call__(self, obs):
        x = self.F.const(obs.astype(np.float32).reshape(1, -1).flatten().tolist(), [1, obs.size], self.F.NCHW)
        return np.array(self.net.forward(x).read(), dtype=np.float64).reshape(-1)

class OnnxPolicy:
    def __init__(self, path):
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = 1
        self.s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0].name
    def __call__(self, obs):
        return self.s.run(None, {self.inp: obs.astype(np.float32).reshape(1, -1)})[0].reshape(-1).astype(np.float64)

class Sim:
    def __init__(self, xml=SCENE):
        self.m = mujoco.MjModel.from_xml_path(xml)
        self.d = mujoco.MjData(self.m)
        self.jid = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS]
        self.qadr = np.array([self.m.jnt_qposadr[j] for j in self.jid])
        self.vadr = np.array([self.m.jnt_dofadr[j] for j in self.jid])
        # actuator index per joint
        self.aid = np.array([int(np.where(self.m.actuator_trnid[:, 0] == j)[0][0]) for j in self.jid])
        self.lo = self.m.actuator_ctrlrange[self.aid, 0]; self.hi = self.m.actuator_ctrlrange[self.aid, 1]
        self.renderer = None
    def q(self): return self.d.qpos[self.qadr].copy()
    def qd(self): return self.d.qvel[self.vadr].copy()
    def sensor(self, name):
        i = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SENSOR, name)
        a = self.m.sensor_adr[i]; return self.d.sensordata[a:a + self.m.sensor_dim[i]].copy()
    def pd_step(self, q_des, kp, kd, n):
        for _ in range(n):
            tau = kp * (q_des - self.q()) - kd * self.qd()
            self.d.ctrl[self.aid] = np.clip(tau, self.lo, self.hi)
            mujoco.mj_step(self.m, self.d)
    def upright(self):
        # tilt from base quaternion
        w, x, y, z = self.d.qpos[3:7]
        zz = 1 - 2 * (x * x + y * y)  # cos(tilt)
        return self.d.qpos[2] > 0.55 and zz > np.cos(np.deg2rad(45))
    def frame(self, w=640, h=480, track=True):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.m, height=h, width=w)
            self.cam = mujoco.MjvCamera(); self.cam.azimuth = 135; self.cam.elevation = -15; self.cam.distance = 3.2
        self.cam.lookat[:] = [self.d.qpos[0], self.d.qpos[1], 0.8] if track else [0, 0, 0.8]
        self.renderer.update_scene(self.d, camera=self.cam)
        return self.renderer.render()

def quat_to_mat(q):
    m = np.zeros(9); mujoco.mju_quat2Mat(m, np.asarray(q, dtype=np.float64)); return m.reshape(3, 3)

def save_video(frames, path, fps):
    import imageio
    imageio.mimsave(path, frames, fps=fps, macro_block_size=1)

def save_sheet(frames, path, n=6, label=""):
    from PIL import Image, ImageDraw
    idx = np.linspace(0, len(frames) - 1, n).astype(int)
    S = Image.new("RGB", (320 * n, 260), "white"); dr = ImageDraw.Draw(S)
    for k, i in enumerate(idx):
        S.paste(Image.fromarray(frames[i]).resize((320, 240)), (320 * k, 20)); dr.text((320 * k + 5, 3), f"{label} frame {i}", fill="black")
    S.save(path)

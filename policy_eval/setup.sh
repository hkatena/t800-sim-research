#!/usr/bin/env bash
# Fetches third-party repos/assets (NOT vendored here), builds the MuJoCo scene, creates a venv.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p repos data results sim
clone() { [ -d "repos/$1" ] || git clone --depth 1 "https://github.com/engineai-robotics/$1.git" "repos/$1"; }
clone engineai_robotics_native_sdk   # BSD-3: T800 MJCF + walk/dance MNN policies + controller source
clone engineai_rl_lab                # BSD-3: AMP + tracking ONNX policies, dance_t800.npz
[ -d repos/GMR ] || { git clone https://github.com/engineai-robotics/GMR.git repos/GMR && git -C repos/GMR checkout 71e02c0; }  # MIT
# MuJoCo scene = SDK serial_t800.xml + SDK ground.xml (paths in the SDK XML are relative to robot/t800/xml)
rm -rf sim/t800 && cp -r repos/engineai_robotics_native_sdk/assets/resource/robot/t800 sim/t800
cp repos/engineai_robotics_native_sdk/assets/resource/environment/ground.xml sim/t800/xml/ground.xml
printf '<mujoco model="t800_scene">\n  <include file="serial_t800.xml"/>\n  <include file="ground.xml"/>\n</mujoco>\n' > sim/t800/xml/scene.xml
# venv
python3 -m venv venv && . venv/bin/activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install --no-deps -e repos/GMR
# MNN wheel ships with an executable-stack flag that newer glibc refuses to load
patchelf --clear-execstack venv/lib/python3*/site-packages/_mnncengine*.so
# LAFAN1 mocap (Ubisoft; check its license before redistributing)
[ -f data/lafan1.zip ] || curl -L -o data/lafan1.zip https://media.githubusercontent.com/media/ubisoft/ubisoft-laforge-animation-dataset/master/lafan1/lafan1.zip
[ -d data/lafan1 ] || unzip -q data/lafan1.zip -d data/lafan1
echo "Setup done. Run: . venv/bin/activate && export MUJOCO_GL=egl"

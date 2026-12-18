# Free-base standing balance + Pico arm teleop, motor latency + joint friction (Dec 18, 2026)

Follow-up to Sam Huang's Dec 17 feedback on the Notion ticket "Research EngineAI T800 simulation frameworks".

Sam asked:
1. Drop the fixed base and test standing balance + teleoperated arms: connect the walking policy (lower body balance)
   with `pose_retarget_bridge.py` (upper body takes Pico arm commands), check whether punching and turning make it fall,
   and settle the arm-command conflict, since the walking policy also drives the arms.
2. Add motor latency and joint friction/damping in MuJoCo and retest, to narrow the sim-to-real gap.

## Setup
- Model: SDK `serial_t800.xml` + ground, the same scene `policy_eval/setup.sh` builds (`policy_eval/sim/t800/xml/scene.xml`).
  Floating base, free under gravity. 25 joints, 84.9 kg.
- Balance: SDK `rl_walking_example` policy `t800_260618_165257_30000.mnn`, 100 Hz, velocity command 0 (stand in place).
  Observation/action layout as in `policy_eval/scripts/walk_sdk_mnn.py`.
- Arm teleop: `pico_sonic_teleop/pose_retarget_bridge.py` `retarget_pico_to_t800()` imported unchanged, called at 60 Hz in sim time.
  The UDP hop is skipped so runs are deterministic.
- Mock Pico motions: `repo_mock` (the repo's `mock_pico_streamer.py` trajectory), `gentle`, `moderate_asym`,
  `punch_alt` (alternating punches ~1.5 Hz), `punch_sym` (both arms together), `turn_punch` (punches + head/waist turn),
  `aggr_<k>` (2.5 Hz large asymmetric swings + waist turn, amplitude scale k).
- Timeline: 0.5 s PD stand, policy from 0 s, Pico teleop enabled at 2 s, 20 s total.
- Arm conflict: the walk policy outputs targets for all 10 arm joints; the bridge commands 6 arm joints
  (shoulder pitch/roll + elbow pitch, both sides) and waist yaw. Strategies:
  - `policy_only`: arms stay with the policy (reference)
  - `naive_override`: Pico targets replace the policy arm targets as soon as teleop starts
  - `override_engage`: 1 s blend from the policy arm target to the Pico target at teleop start
  - `override_ratelimit`: Pico targets slew-limited to 3 rad/s
  - `blend_50`: 50/50 average of policy and Pico arm targets
  - `override_lowgain`: Pico targets, arm kp halved
  - `resolved`: 1 s hand-over blend + 4 rad/s rate limit
  - `resolved_obs_policy_arms`: `resolved`, and the policy observation gets the policy's own arm targets instead of the measured arm joints
  - `recommended`: `resolved_obs_policy_arms`, and waist yaw stays with the balance policy (Pico head yaw not mapped to the waist)
- Metrics: fall = base z < 0.55 m or tilt > 45 deg; `stance_kept` = no fall and base drift < 0.30 m;
  arm tracking error = |measured - Pico target| over the 6 teleop arm joints from 3.5 s (after hand-over), MAE and max;
  plus base height, max |pitch|/|roll|, CoM drift, support margin, max yaw change, arm speed at hand-over.

## Latency / friction model
- `torque` latency (default): the PD torque computed at each 2 ms physics step is applied N steps later.
- `target` latency: the position target is delayed, PD feedback (q, qd) stays fresh. Models command delay when the
  motor driver closes the PD loop locally.
- Joint friction/damping added on all 25 joints. The SDK model has damping = frictionloss = 0 on every joint
  (the `damping="0.6" frictionloss="0.8"` default class in `serial_t800.xml` is never applied); armature is set per joint.
  low = +0.3 Nms/rad damping, +0.4 Nm frictionloss; mid = +0.6 / +0.8 (the unused SDK default values); high = +1.2 / +1.6.

## Results summary
**Experiment 1 (free base, standing + Pico arms)**
- Normal-speed motions (repo mock, gentle, moderate, alternating punches, both-arms punches, punches + turn): no falls with any
  strategy. Base z ~1.01 m, pitch/roll < 0.8 deg, base drift <= 0.09 m. Arm tracking MAE 0.04-0.08 rad with Pico arms
  (0.26-0.36 rad if the arms stay with the policy).
- Switch-on jolt: naive override jerks the arms at 18-23 rad/s when teleop starts; a 1 s hand-over blend cuts it to 1-6 rad/s.
- 50/50 blending keeps balance but barely follows Pico (MAE ~0.35 rad).
- Aggressive swings: from amplitude 0.5 the robot stays up but walks/turns away (0.9-5 m). Naive override falls from
  amplitude 1.125; `resolved` falls from 1.625 but still walks away from 0.5.
- Cause: the walking policy observes the measured arm joints and reacts to large arm swings by stepping, even with a zero
  velocity command. Feeding it its own arm targets mostly stops this; mapping Pico head yaw to the waist adds stepping.
- `recommended` stood in place at every aggressive amplitude tested up to 3.0 (drift <= 0.08 m). Trade-offs: arm tracking on
  fast swings (MAE 0.31 rad at amplitude 1.0, 0.60 at 2.0) and no Pico waist turning.

**Experiment 2 (motor latency + joint friction)**
- Torque-delay latency, no added friction: stable up to 5 ms; falls at 6 ms (~4 s), 10 ms (~1.4 s), 20 ms (~1.1 s), 30 ms (~0.4 s).
- Torque-delay, mid friction: policy alone stands through 30 ms; with Pico teleop, naive override falls from 20 ms on punches;
  `recommended` holds at 10 ms, falls on punches at 20 ms (6.5 s).
- Torque-delay, high friction: `recommended` holds punches at 20 ms, falls at 30 ms; naive override holds up to 24 ms.
- Torque-delay, low friction: falls from 14 ms with teleop.
- Target-delay latency: stable up to 40 ms (50 ms with high friction); falls at 50-60 ms.
- Friction alone did not hurt and slightly reduced tilt.

Caveats: mock Pico data; the bridge is upper-body kinematic retargeting, not SONIC; friction/latency values are assumed,
not measured on hardware; no parallel-ankle model; one deterministic run per case; `recommended` stops the policy reacting
to the actual arm pose and gives up waist teleop, so it needs checking on hardware.

Full tables: `results/final_tables.txt` and `results/*.csv`. Plots: `results/plots/`. Filmstrips: `figures/`.

## Run
```bash
cd t800-sim-research
policy_eval/setup.sh                      # builds policy_eval/sim and fetches the SDK (model + walk policy)
. policy_eval/venv/bin/activate
pip install matplotlib                    # only needed for make_visuals.py
cd freebase_balance_latency
python run_final_grids.py                 # exp1 grid, aggressive boundary, exp2 sweep -> results/final_*.csv
python run_exp1b_stepping_cause.py        # why aggressive arms make the robot walk away
python run_exp2b_latency_thresholds.py    # torque-delay and target-delay thresholds
python run_exp2c_torque_latency_limits.py # torque-delay limits with friction
MUJOCO_GL=egl python make_visuals.py      # videos/ (not committed) and results/plots/
python -c "from t800_balance_teleop import *; r,_,_=simulate('turn_punch','recommended',latency_ms=20,damping=1.2,frictionloss=1.6); print(r)"
```
Optional overrides: `T800_POLICY_EVAL_DIR`, `T800_SCENE_XML`, `T800_WALK_POLICY`, `T800_TELEOP_DIR`.
`run_exp1_conflict.py` and `run_exp2_latency_friction.py` are the earlier exploratory sweeps (superseded by `run_final_grids.py`).

#!/usr/bin/env python3
"""Experiment 1 (Sam item 1): free-base standing balance + Pico arm teleop, arm-command conflict strategies.
Writes results/exp1_conflict_grid.csv/.json and results/exp1_aggressive_boundary.csv."""
import os, json, csv, itertools
from multiprocessing import Pool
import numpy as np
from t800_balance_teleop import simulate, MnnPolicy, POLICY, MOTIONS, STRATEGIES, HERE

OUT = os.path.join(HERE, "results"); os.makedirs(OUT, exist_ok=True)
_pol = None
def pol():
    global _pol
    if _pol is None: _pol = MnnPolicy(POLICY)
    return _pol

def job(a):
    motion, strat, extra = a
    res, log, _ = simulate(motion, strat, duration=20.0, policy=pol(), **extra)
    return res

def save(rows, name):
    json.dump(rows, open(os.path.join(OUT, name + ".json"), "w"), indent=1)
    keys = list(rows[0].keys())
    with open(os.path.join(OUT, name + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    strats = ["policy_only", "naive_override", "override_engage", "override_ratelimit", "blend_50",
              "override_lowgain", "override_obs_policy_arms", "resolved", "resolved_obs_policy_arms"]
    motions = MOTIONS + ["aggr_1.5", "aggr_2.0"]
    jobs = [(m, s, {}) for m in motions for s in strats]
    with Pool(8) as p: rows = p.map(job, jobs)
    save(rows, "exp1_conflict_grid")
    for r in rows:
        print(f"{r['motion']:14s} {r['strategy']:26s} fell={r['fell_at_s']} stance_kept={r['stance_kept']} "
              f"drift={r['base_xy_drift_max_m']:.3f} yaw={r['yaw_change_max_deg']:.0f} pitch={r['pitch_abs_max_deg']:.2f} "
              f"roll={r['roll_abs_max_deg']:.2f} mae={r['arm_track_mae_rad']:.3f} max={r['arm_track_max_rad']:.3f} "
              f"hospd={r['handover_arm_speed_max_rad_s']:.1f}")

    # failure boundary vs aggressive amplitude
    amps = [round(0.5 + 0.125 * i, 3) for i in range(17)]   # 0.5 .. 2.5
    jobs = [(f"aggr_{a}", s, {}) for a in amps for s in ["naive_override", "override_engage", "override_ratelimit", "resolved"]]
    with Pool(8) as p: rows = p.map(job, jobs)
    save(rows, "exp1_aggressive_boundary")
    print("\nAggressive amplitude boundary")
    for r in rows:
        print(f"{r['motion']:10s} {r['strategy']:20s} fell={r['fell_at_s']} stance_kept={r['stance_kept']} drift={r['base_xy_drift_max_m']:.2f} mae={r['arm_track_mae_rad']:.3f}")

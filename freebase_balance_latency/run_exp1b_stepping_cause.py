#!/usr/bin/env python3
"""Experiment 1b: why does the standing robot start walking/turning when the Pico arms move aggressively?
Ablations on the aggressive motion: waist teleop on/off, and whether the policy observation sees the real arm joints.
Writes results/exp1b_stepping_cause.csv/.json"""
import os, json, csv
from multiprocessing import Pool
import copy
import t800_balance_teleop as T
BASE_STRATS = copy.deepcopy(T.STRATEGIES)
OUT = os.path.join(T.HERE, "results")
_pol = None
def pol():
    global _pol
    if _pol is None: _pol = T.MnnPolicy(T.POLICY)
    return _pol
FULL = dict(T.BRIDGE_MAP)
def job(a):
    amp, strat, waist, obs_arms = a
    T.BRIDGE_MAP.clear(); T.BRIDGE_MAP.update(FULL)
    if not waist: T.BRIDGE_MAP.pop("waist_yaw")
    T.STRATEGIES.clear(); T.STRATEGIES.update(copy.deepcopy(BASE_STRATS))
    if obs_arms: T.STRATEGIES[strat]["obs_arms"] = obs_arms
    r = T.simulate(f"aggr_{amp}", strat, duration=20.0, policy=pol())[0]
    r.update(waist_teleop=waist, obs_arms=obs_arms or "measured")
    return r
if __name__ == "__main__":
    amps = [0.375, 0.5, 0.625, 0.75, 0.875, 1.0, 1.125, 1.25, 1.5]
    jobs = [(a, s, w, o) for a in amps for s in ["naive_override", "resolved"] for w in [True, False]
            for o in [None, "policy_target"]]
    with Pool(8) as p: rows = p.map(job, jobs)
    json.dump(rows, open(os.path.join(OUT, "exp1b_stepping_cause.json"), "w"), indent=1)
    with open(os.path.join(OUT, "exp1b_stepping_cause.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['motion']:10s} {r['strategy']:15s} waist={str(r['waist_teleop']):5s} obs={r['obs_arms']:13s} fell={str(r['fell_at_s'])[:5] if r['fell_at_s'] else '-':5s} "
              f"kept={r['stance_kept']} drift={r['base_xy_drift_max_m']:.2f} yaw={r['yaw_change_max_deg']:.0f} mae={r['arm_track_mae_rad']:.3f}")

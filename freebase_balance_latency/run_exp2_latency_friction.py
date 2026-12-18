#!/usr/bin/env python3
"""Experiment 2 (Sam item 2): motor/control latency + joint friction/damping sweep on the free-base
standing + Pico arm teleop setup. Writes results/exp2_latency_friction*.csv/.json."""
import os, json, csv
from multiprocessing import Pool
from t800_balance_teleop import simulate, MnnPolicy, POLICY, HERE

OUT = os.path.join(HERE, "results"); os.makedirs(OUT, exist_ok=True)
_pol = None
def pol():
    global _pol
    if _pol is None: _pol = MnnPolicy(POLICY)
    return _pol

def job(a):
    motion, strat, lat, damp, fric = a
    res, _, _ = simulate(motion, strat, duration=20.0, policy=pol(), latency_ms=lat, damping=damp, frictionloss=fric)
    res["condition"] = COND[(lat, damp, fric)]
    return res

# condition -> (latency ms, added joint damping Nms/rad, added joint frictionloss Nm)
CONDS = [
    ("baseline",             0,  0.0, 0.0),
    ("latency_4ms",          4,  0.0, 0.0),
    ("latency_10ms",         10, 0.0, 0.0),
    ("latency_20ms",         20, 0.0, 0.0),
    ("latency_30ms",         30, 0.0, 0.0),
    ("friction_low",         0,  0.3, 0.4),
    ("friction_mid",         0,  0.6, 0.8),   # = the SDK model's own unused <default class="joint"> values
    ("friction_high",        0,  1.2, 1.6),
    ("combined_mid_10ms",    10, 0.6, 0.8),
    ("combined_mid_20ms",    20, 0.6, 0.8),
    ("combined_mid_30ms",    30, 0.6, 0.8),
    ("combined_high_20ms",   20, 1.2, 1.6),
]
COND = {(l, d, f): n for n, l, d, f in CONDS}

def save(rows, name):
    json.dump(rows, open(os.path.join(OUT, name + ".json"), "w"), indent=1)
    keys = ["condition"] + [k for k in rows[0].keys() if k != "condition"]
    with open(os.path.join(OUT, name + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    motions = ["neutral", "repo_mock", "punch_alt", "punch_sym", "turn_punch", "aggr_0.5", "aggr_1.0"]
    strats = ["policy_only", "naive_override", "resolved"]
    jobs = [(m, s, l, d, f) for (_, l, d, f) in CONDS for m in motions for s in strats]
    with Pool(8) as p: rows = p.map(job, jobs)
    save(rows, "exp2_latency_friction")
    for r in rows:
        print(f"{r['condition']:20s} {r['motion']:10s} {r['strategy']:15s} fell={r['fell_at_s']} kept={r['stance_kept']} "
              f"drift={r['base_xy_drift_max_m']:.2f} pit={r['pitch_abs_max_deg']:.2f} rol={r['roll_abs_max_deg']:.2f} mae={r['arm_track_mae_rad']:.3f}")

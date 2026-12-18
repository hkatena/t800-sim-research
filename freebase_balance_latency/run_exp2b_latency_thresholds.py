#!/usr/bin/env python3
"""Experiment 2b: latency thresholds.
(a) torque-delay threshold (0..10 ms) with and without joint friction/damping, policy standing and teleop.
(b) target-delay mode (policy/command delay, PD feedback fresh) 10..60 ms, incl. combined with friction.
Writes results/exp2b_latency_thresholds.csv/.json"""
import os, json, csv
from multiprocessing import Pool
from t800_balance_teleop import simulate, MnnPolicy, POLICY, HERE

OUT = os.path.join(HERE, "results")
_pol = None
def pol():
    global _pol
    if _pol is None: _pol = MnnPolicy(POLICY)
    return _pol

def job(a):
    mode, lat, damp, fric, motion, strat = a
    res, _, _ = simulate(motion, strat, duration=20.0, policy=pol(), latency_ms=lat, damping=damp,
                         frictionloss=fric, latency_mode=mode)
    return res

if __name__ == "__main__":
    jobs = []
    fr = [("no_friction", 0.0, 0.0), ("friction_mid", 0.6, 0.8), ("friction_high", 1.2, 1.6)]
    motions = ["neutral", "punch_alt", "turn_punch", "aggr_0.5"]
    strats = ["policy_only", "naive_override", "resolved"]
    for _, d, f in fr:
        for lat in [0, 2, 4, 5, 6, 8, 10]:
            for m in motions:
                for s in strats:
                    jobs.append(("torque", lat, d, f, m, s))
        for lat in [10, 20, 30, 40, 50, 60]:
            for m in motions:
                for s in strats:
                    jobs.append(("target", lat, d, f, m, s))
    with Pool(8) as p: rows = p.map(job, jobs)
    json.dump(rows, open(os.path.join(OUT, "exp2b_latency_thresholds.json"), "w"), indent=1)
    with open(os.path.join(OUT, "exp2b_latency_thresholds.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(len(rows), "runs")

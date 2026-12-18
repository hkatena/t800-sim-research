#!/usr/bin/env python3
"""Experiment 2c: torque-delay limits (10..40 ms) with joint friction/damping low/mid/high.
Writes results/exp2c_torque_latency_limits.csv/.json"""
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
    lat, damp, fric, motion, strat = a
    return simulate(motion, strat, duration=20.0, policy=pol(), latency_ms=lat, damping=damp, frictionloss=fric)[0]
if __name__ == "__main__":
    jobs = [(l, d, f, m, s) for (d, f) in [(0.3, 0.4), (0.6, 0.8), (1.2, 1.6)] for l in [10, 12, 14, 16, 20, 24, 30, 40]
            for m in ["neutral", "repo_mock", "punch_alt", "punch_sym", "turn_punch", "aggr_0.5"]
            for s in ["policy_only", "naive_override", "resolved"]]
    with Pool(8) as p: rows = p.map(job, jobs)
    json.dump(rows, open(os.path.join(OUT, "exp2c_torque_latency_limits.json"), "w"), indent=1)
    with open(os.path.join(OUT, "exp2c_torque_latency_limits.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(len(rows), "runs")

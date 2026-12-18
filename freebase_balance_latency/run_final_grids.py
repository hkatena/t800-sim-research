#!/usr/bin/env python3
"""Final grids including the 'recommended' strategy (smooth hand-over + 4 rad/s rate limit +
policy observation uses its own arm targets + waist yaw kept by the balance policy).
Writes results/final_exp1_grid.csv, results/final_exp1_boundary.csv, results/final_exp2_sweep.csv"""
import os, json, csv
from multiprocessing import Pool
from t800_balance_teleop import simulate, MnnPolicy, POLICY, MOTIONS, HERE
from run_exp2_latency_friction import CONDS
OUT = os.path.join(HERE, "results")
_pol = None
def pol():
    global _pol
    if _pol is None: _pol = MnnPolicy(POLICY)
    return _pol
def job(a):
    motion, strat, kw, cond = a
    r = simulate(motion, strat, duration=20.0, policy=pol(), **kw)[0]
    if cond: r["condition"] = cond
    return r
def save(rows, name):
    json.dump(rows, open(os.path.join(OUT, name + ".json"), "w"), indent=1)
    keys = (["condition"] if "condition" in rows[0] else []) + [k for k in rows[0] if k != "condition"]
    with open(os.path.join(OUT, name + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
if __name__ == "__main__":
    strats = ["policy_only", "naive_override", "override_engage", "override_ratelimit", "blend_50", "override_lowgain",
              "resolved", "resolved_obs_policy_arms", "recommended"]
    motions = MOTIONS + ["aggr_1.5", "aggr_2.0"]
    with Pool(8) as p:
        save(p.map(job, [(m, s, {}, None) for m in motions for s in strats]), "final_exp1_grid")
        amps = [round(0.25 + 0.125 * i, 3) for i in range(23)]   # 0.25 .. 3.0
        save(p.map(job, [(f"aggr_{a}", s, {}, None) for a in amps for s in ["naive_override", "resolved", "recommended"]]), "final_exp1_boundary")
        jobs = [(m, s, dict(latency_ms=l, damping=d, frictionloss=f), n) for (n, l, d, f) in CONDS
                for m in ["neutral", "repo_mock", "punch_alt", "punch_sym", "turn_punch", "aggr_0.5", "aggr_1.0"]
                for s in ["policy_only", "naive_override", "resolved", "recommended"]]
        save(p.map(job, jobs), "final_exp2_sweep")
    print("done")

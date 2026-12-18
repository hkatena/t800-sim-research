#!/usr/bin/env python3
"""Render videos + plots for the T800 free-base standing + Pico arm teleop tests.
Outputs in videos/ and results/plots/."""
import os, csv, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio
from PIL import Image, ImageDraw
from t800_balance_teleop import simulate, MnnPolicy, POLICY, HERE

VID = os.path.join(HERE, "videos"); PL = os.path.join(HERE, "results", "plots")
os.makedirs(VID, exist_ok=True); os.makedirs(PL, exist_ok=True)
pol = MnnPolicy(POLICY)

def label(frame, text):
    im = Image.fromarray(frame); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 22], fill=(0, 0, 0)); d.text((6, 5), text, fill=(255, 255, 255))
    return np.asarray(im)

def run(motion, strat, **kw):
    r, log, frames = simulate(motion, strat, duration=20.0, policy=pol, render=True, **kw)
    return r, log, frames

def status(r):
    if r["fell_at_s"] is not None: return f"FELL at {r['fell_at_s']:.1f}s"
    return "stood, stayed in place" if r["stance_kept"] else f"stood but walked/turned away ({r['base_xy_drift_max_m']:.1f} m)"

clips = {}
specs = [
    ("punch_turn_naive", "turn_punch", "naive_override", {}, "Pico punches + turn, naive arm override"),
    ("punch_turn_recommended", "turn_punch", "recommended", {}, "Pico punches + turn, recommended arbitration"),
    ("aggr1.5_naive", "aggr_1.5", "naive_override", {}, "Aggressive arms x1.5, naive override"),
    ("aggr1.5_resolved", "aggr_1.5", "resolved", {}, "Aggressive arms x1.5, smooth hand-over + rate limit"),
    ("aggr1.5_recommended", "aggr_1.5", "recommended", {}, "Aggressive arms x1.5, recommended arbitration"),
    ("punch_recommended_combined_high_20ms", "turn_punch", "recommended", dict(latency_ms=20, damping=1.2, frictionloss=1.6),
     "Punches + turn, recommended, 20 ms motor latency + high joint friction"),
    ("punch_recommended_latency10ms", "turn_punch", "recommended", dict(latency_ms=10), "Punches + turn, recommended, 10 ms motor latency, no friction"),
]
summary = {}
for name, mo, st, kw, title in specs:
    r, log, frames = run(mo, st, **kw)
    clips[name] = (frames, log, title, r)
    imageio.mimsave(os.path.join(VID, f"{name}.mp4"), [label(f, f"{title} | t={i/25:.1f}s") for i, f in enumerate(frames)], fps=25, macro_block_size=1)
    summary[name] = dict(title=title, result=status(r), **{k: r[k] for k in ["fell_at_s", "stance_kept", "base_xy_drift_max_m", "arm_track_mae_rad"]})
    print(name, status(r))

# side-by-side comparison videos
def side_by_side(names, out):
    n = min(len(clips[k][0]) for k in names)
    frames = []
    for i in range(n):
        tiles = []
        for k in names:
            fr, log, title, r = clips[k]
            t = i / 25.0
            s = status(r) if (r["fell_at_s"] is None or t >= r["fell_at_s"]) else "running"
            tiles.append(label(fr[i], f"{title}"))
        row = np.concatenate(tiles, axis=1)
        frames.append(label(row, f"t = {i/25:.1f} s   (free base, SDK walk policy cmd=0, Pico teleop starts at 2 s)"))
    imageio.mimsave(os.path.join(VID, out), frames, fps=25, macro_block_size=1)
side_by_side(["aggr1.5_naive", "aggr1.5_resolved", "aggr1.5_recommended"], "compare_aggressive_x1.5.mp4")
side_by_side(["punch_turn_naive", "punch_turn_recommended"], "compare_punch_turn.mp4")

# filmstrips
for name in ["compare_aggressive_x1.5", "punch_turn_recommended"]:
    src = os.path.join(VID, name + ".mp4")
    rd = imageio.get_reader(src); fr = [f for f in rd]
    idx = np.linspace(0, len(fr) - 1, 6).astype(int)
    W = 480; H = int(fr[0].shape[0] * W / fr[0].shape[1])
    S = Image.new("RGB", (W * 6, H + 18))
    dd = ImageDraw.Draw(S)
    for k, i in enumerate(idx):
        S.paste(Image.fromarray(fr[i]).resize((W, H)), (W * k, 18)); dd.text((W * k + 5, 3), "t = %.1f s" % (i / 25.0), fill=(255, 255, 255))
    S.save(os.path.join(VID, name + "_filmstrip.png"))

# ---------- time-series plot: aggressive x1.5, three strategies
fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
for k, c in zip(["aggr1.5_naive", "aggr1.5_resolved", "aggr1.5_recommended"], ["tab:red", "tab:orange", "tab:green"]):
    _, log, title, r = clips[k]
    t = np.array([x["t"] for x in log])
    x0 = np.array([x["x"] for x in log]); y0 = np.array([x["y"] for x in log])
    drift = np.hypot(x0 - x0[0], y0 - y0[0])
    axes[0].plot(t, drift, c, label=title)
    axes[1].plot(t, np.degrees([x["pitch"] for x in log]), c, label=title + " pitch")
    axes[1].plot(t, np.degrees([x["roll"] for x in log]), c, ls="--", alpha=0.6)
    pico = np.array([x["pico"] for x in log]); q = np.array([x["q_arm"] for x in log])
    axes[2].plot(t, pico[:, 0], "k", lw=1, label="Pico target L shoulder pitch" if k == "aggr1.5_naive" else None)
    axes[2].plot(t, q[:, 0], c, label=title)
axes[0].set_ylabel("base drift from start (m)"); axes[0].legend(fontsize=8)
axes[1].set_ylabel("pitch (solid) / roll (dashed) [deg]")
axes[2].set_ylabel("L shoulder pitch (rad)"); axes[2].set_xlabel("time (s)"); axes[2].legend(fontsize=8)
fig.suptitle("Free-base T800, aggressive Pico arm motion x1.5: naive vs smooth hand-over vs recommended")
fig.tight_layout(); fig.savefig(os.path.join(PL, "exp1_aggressive_timeseries.png"), dpi=110)

# ---------- boundary plot
rows = list(csv.DictReader(open(os.path.join(HERE, "results", "final_exp1_boundary.csv"))))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for s, c in zip(["naive_override", "resolved", "recommended"], ["tab:red", "tab:orange", "tab:green"]):
    rr = [r for r in rows if r["strategy"] == s]
    a = [float(r["motion"].split("_")[1]) for r in rr]
    axes[0].plot(a, [float(r["fell_at_s"]) if r["fell_at_s"] else 20.0 for r in rr], "o-", color=c, label=s)
    axes[1].plot(a, [float(r["base_xy_drift_max_m"]) for r in rr], "o-", color=c, label=s)
axes[0].set_xlabel("aggressive motion amplitude scale"); axes[0].set_ylabel("time upright (s), 20 = stayed up")
axes[1].set_xlabel("aggressive motion amplitude scale"); axes[1].set_ylabel("max base drift (m)"); axes[1].axhline(0.3, color="gray", ls=":")
for ax in axes: ax.legend(); ax.grid(alpha=0.3)
fig.suptitle("Failure boundary vs aggressive Pico arm amplitude (free base, standing)")
fig.tight_layout(); fig.savefig(os.path.join(PL, "exp1_aggressive_boundary.png"), dpi=110)

# ---------- exp2 heatmap-ish table plot
rows = list(csv.DictReader(open(os.path.join(HERE, "results", "final_exp2_sweep.csv"))))
conds = []
for r in rows:
    if r["condition"] not in conds: conds.append(r["condition"])
strats = ["policy_only", "naive_override", "resolved", "recommended"]
motions = ["neutral", "repo_mock", "punch_alt", "punch_sym", "turn_punch", "aggr_0.5", "aggr_1.0"]
fig, axes = plt.subplots(1, len(strats), figsize=(20, 6), sharey=True)
for ax, s in zip(axes, strats):
    M = np.zeros((len(conds), len(motions))); txt = {}
    for i, c in enumerate(conds):
        for j, m in enumerate(motions):
            r = [r for r in rows if r["condition"] == c and r["strategy"] == s and r["motion"] == m][0]
            if r["fell_at_s"]: M[i, j] = 0; txt[(i, j)] = f"fell\n{float(r['fell_at_s']):.1f}s"
            elif r["stance_kept"] == "False": M[i, j] = 0.5; txt[(i, j)] = f"steps\n{float(r['base_xy_drift_max_m']):.1f}m"
            else: M[i, j] = 1; txt[(i, j)] = "ok"
    ax.imshow(M, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    for (i, j), t in txt.items(): ax.text(j, i, t, ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(motions))); ax.set_xticklabels(motions, rotation=45, ha="right")
    ax.set_yticks(range(len(conds))); ax.set_yticklabels(conds); ax.set_title(s)
fig.suptitle("Latency (motor torque delay) + joint friction/damping sweep, free-base standing + Pico arm teleop")
fig.tight_layout(); fig.savefig(os.path.join(PL, "exp2_latency_friction_sweep.png"), dpi=110)

# ---------- latency threshold plot (torque delay) from exp2b + exp2c
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
def load(fn): return list(csv.DictReader(open(os.path.join(HERE, "results", fn))))
b = load("exp2b_latency_thresholds.csv"); c = load("exp2c_torque_latency_limits.csv")
for ax, (d, name) in zip(axes, [("0.0", "no added friction"), ("0.6", "friction mid (damping 0.6, frictionloss 0.8)"), ("1.2", "friction high (1.2 / 1.6)")]):
    for s, col in zip(["policy_only", "naive_override", "resolved"], ["tab:blue", "tab:red", "tab:orange"]):
        pts = {}
        for r in b + c:
            if r["latency_mode"] != "torque" or r["damping"] != d or r["strategy"] != s or r["motion"] != "punch_alt": continue
            pts[float(r["latency_ms"])] = 0 if r["fell_at_s"] else (0.5 if r["stance_kept"] == "False" else 1)
        xs = sorted(pts); ax.plot(xs, [pts[x] for x in xs], "o-", color=col, label=s)
    ax.set_title(name); ax.set_xlabel("motor torque latency (ms)"); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["fell", "stepped away", "stood in place"]); ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.suptitle("Motor latency tolerance, alternating punches (punch_alt)")
fig.tight_layout(); fig.savefig(os.path.join(PL, "exp2_torque_latency_threshold.png"), dpi=110)
json.dump(summary, open(os.path.join(VID, "video_summary.json"), "w"), indent=1)
print("plots done")

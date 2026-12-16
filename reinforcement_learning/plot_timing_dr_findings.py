"""Figure: does timing randomisation or the inference platform matter at 100 Hz?

Fixed-policy rig runs (no learning, 10 deterministic episodes each) of three
model families on all three platforms:
    platform DR  B100_<platform>_s<seed>   (own platform's timing DR; run in both
                 the B100_nodr and B100_naive sessions, averaged per seed)
    no-DR        B100_nodr_s<seed>         (no platform timing DR; obs staleness
                 still randomised 2-10 ms)
    naive        B100_naive_s<seed>        (no timing variation at all)

a: time upright on the rig. b: rig minus the same model in sim under that
platform's timing DR (selection.csv "cross" rows) - the sim-to-real gap, which
removes how good each seed is in the first place. c: pendulum angle error (RMS)
while balancing; for no-DR and naive the same model runs on every platform, so
grey lines join one seed across the platforms (a paired comparison).
d: mean |action| (normalised accel command) over the upright samples - the
control effort spent holding the pendulum; paired like c.

    python plot_timing_dr_findings.py [--out SIM_REAL/plots/B100/timing_dr_findings.png]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
PLATFORMS = [("pl", "PL"), ("baremetal", "Bare metal"), ("cpu", "CPU (Linux)")]
COLORS = {"pl": "#257de0", "baremetal": "#f47230", "cpu": "#00b894"}   # validated slots 1-3
FAMILIES = [  # (label, [(session folder, run kind)], sim study, sim model name)
    ("Platform timing DR", [("B100_nodr", "matched"), ("B100_naive", "matched")],
     "B100_nodr_study", "matched"),
    ("No platform DR\n(obs. delay randomised)", [("B100_nodr", "nodr")], "B100_nodr_study", "nodr"),
    ("Fully timing-naive", [("B100_naive", "naive")], "B100_naive_study", "naive"),
]
SEEDS = (0, 1, 2)
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def rig_mean(folder: Path, col: str = "frac_upright") -> float:
    with open(folder / "metrics.csv", newline="") as f:
        ev = [float(r[col]) for r in csv.DictReader(f)
              if r["mode"] == "eval" and r[col] not in ("", "-", "nan")]
    return sum(ev) / len(ev)


def sim_upright(study: str) -> dict:
    with open(HERE / study / "selection.csv", newline="") as f:
        return {(r["model"], r["env"], int(r["seed"])): float(r["upright"])
                for r in csv.DictReader(f) if r["selected"] == "cross"}


def collect() -> dict:
    data = {}   # (family index, platform) -> (rig per seed, gap per seed)
    for i, (_, sessions, study, simname) in enumerate(FAMILIES):
        sim = sim_upright(study)
        for plat, _ in PLATFORMS:
            rig = [np.mean([rig_mean(HERE / s / f"{k}_on_{plat}_s{sd}") for s, k in sessions])
                   for sd in SEEDS]
            gap = [r - sim[(simname, plat, sd)] for r, sd in zip(rig, SEEDS)]
            th = [np.mean([rig_mean(HERE / s / f"{k}_on_{plat}_s{sd}", "theta_rms_deg")
                           for s, k in sessions]) for sd in SEEDS]
            act = [np.mean([rig_mean(HERE / s / f"{k}_on_{plat}_s{sd}", "mean_abs_action_balanced")
                            for s, k in sessions]) for sd in SEEDS]
            data[(i, plat)] = (np.array(rig), np.array(gap), np.array(th), np.array(act))
    return data


def panel(ax, data, which: int, ylabel: str, title: str, zero: bool,
          paired: bool = False) -> None:
    width = 0.24
    for i in range(len(FAMILIES)):
        if paired and i > 0:          # same model on every platform: join each seed
            xs = [i + (j - 1) * width for j in range(len(PLATFORMS))]
            for k in range(len(SEEDS)):
                ax.plot(xs, [data[(i, p)][which][k] for p, _ in PLATFORMS],
                        color="#c4c4c4", linewidth=1, zorder=2)
        for j, (plat, _) in enumerate(PLATFORMS):
            x = i + (j - 1) * width
            v = data[(i, plat)][which]
            ax.scatter(np.full(len(v), x), v, s=34, facecolor="white",
                       edgecolor=COLORS[plat], linewidth=1.5, zorder=3)
            ax.hlines(v.mean(), x - 0.09, x + 0.09, color=COLORS[plat], linewidth=3,
                      zorder=4, capstyle="round")
    if zero:
        ax.axhline(0, color=TEXT2, linewidth=1, zorder=1)
    ax.set_xticks(range(len(FAMILIES)), [f[0] for f in FAMILIES], color=TEXT, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT, fontsize=10)
    ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT, labelsize=9)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="SIM_REAL/plots/B100/timing_dr_findings.png")
    a = p.parse_args()
    data = collect()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2))
    axes = axes.ravel()
    panel(axes[0], data, 0, "Time upright on the rig", "a  Balance on the rig", False)
    panel(axes[1], data, 1, "Rig minus same model in sim",
          "b  Sim-to-real gap (higher = transfers better)", True)
    panel(axes[2], data, 2, "Pendulum angle error while upright (RMS, deg)",
          "c  Balance precision (lower = tighter)", False, paired=True)
    top = 2.4                         # pl_s1 (3.5 deg) would squash the rest: clip it
    axes[2].set_ylim(0.85, top)
    for j, (plat, _) in enumerate(PLATFORMS):
        x = (j - 1) * 0.24
        for v in data[(0, plat)][2]:
            if v > top:
                axes[2].scatter([x], [top - 0.03], marker="^", s=40, color=COLORS[plat],
                                zorder=5, clip_on=False)
                axes[2].text(x + 0.05, top - 0.03, f"{v:.2f} (off scale)", va="center",
                             fontsize=8, color=TEXT2)
    panel(axes[3], data, 3, "Mean |action| while upright",
          "d  Control effort (lower = calmer)", False, paired=True)
    axes[3].set_ylim(0, None)
    for ax in axes[2:]:               # the DR group runs a different model per platform
        ax.set_xticks(range(len(FAMILIES)),
                      ["Platform timing DR\n(own model per platform,\nnot paired)"]
                      + [f[0] for f in FAMILIES[1:]], color=TEXT, fontsize=9)
    axes[0].set_ylim(0.65, 0.92)
    handles = [plt.Line2D([], [], color=COLORS[p], linewidth=3, label=n) for p, n in PLATFORMS]
    handles += [plt.Line2D([], [], marker="o", linestyle="", markerfacecolor="white",
                           markeredgecolor=TEXT2, markersize=6, label="one seed"),
                plt.Line2D([], [], color=TEXT2, linewidth=3, label="mean of 3 seeds"),
                plt.Line2D([], [], color="#c4c4c4", linewidth=1, label="same seed (panels c, d)")]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0), labelcolor=TEXT)
    fig.text(0.01, 0.01, "100 Hz, fixed policy (no learning), 10 episodes per run, seeds 0-2. "
             "Platform-DR runs averaged over two sessions. Sim = same model under that "
             "platform's timing DR.\nAngle error (c) and |action| (d) are over the upright samples of each "
             "episode; |action| is the normalised accel command (1 = full scale).", fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    out = HERE / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"wrote {out} (+ .pdf)")
    for i, f in enumerate(FAMILIES):
        print(f[0].replace("\n", " "), {p: (round(data[(i, p)][0].mean(), 3),
                                            round(data[(i, p)][1].mean(), 3),
                                            round(data[(i, p)][2].mean(), 2),
                                            round(data[(i, p)][3].mean(), 3)) for p, _ in PLATFORMS})


if __name__ == "__main__":
    main()

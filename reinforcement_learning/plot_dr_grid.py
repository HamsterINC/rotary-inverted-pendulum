"""2x2 learning-curve figure: timing DR in sim (columns) x disturbance on the rig (rows).

    python plot_dr_grid.py --out SIM_REAL/plots/B100/dr_grid.png

Default panels (100 Hz, override any of them with --tl/--tr/--bl/--br):

                      no timing DR in sim      timing DR in sim
    without pivot     runs/B100_clean_no_dr    B100_rig
                      (else B100_nodr/nodr_on_*,
                       the 10-episode fixed-policy runs)
    with pivot        runs/B100_pivot_no_dr    B100_pivot

Each panel: one curve per platform (from source.json "inference"), time upright
per episode (train + eval episodes in order), rolling mean over --smooth
episodes, line = mean over seeds, band = min to max. A folder that is missing or
holds no finished runs gives an empty panel that says so. Folders are looked up
as given, then under this folder, runs/ and SIM_REAL/. Runs named *_incomplete_*
are skipped. Writes PDF or PNG by --out's suffix.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PLATFORMS = (("pl", "PL", "#1b9e77"),
             ("baremetal", "CPU (bare metal)", "#d95f02"),
             ("cpu", "CPU (Linux)", "#7570b3"))


def find(name: str) -> Path | None:
    for p in (Path(name), HERE / name, HERE / "runs" / name, HERE / "SIM_REAL" / name):
        if p.is_dir():
            return p.resolve()
    return None


def platform_of(run: Path) -> str:
    try:
        inf = json.loads((run / "source.json").read_text()).get("inference", "")
    except (OSError, ValueError):
        inf = run.name.split("_")[0]
    return inf.removesuffix("_q")


def upright(run: Path) -> np.ndarray:
    vals = []
    for r in csv.DictReader(open(run / "metrics.csv")):
        try:
            vals.append(float(r["frac_upright"]))
        except (TypeError, ValueError):
            vals.append(np.nan)
    return np.array(vals)


def draw(ax, folder_name: str, title: str, n_eps: int, smooth: int) -> None:
    ax.set_title(title, fontsize=10)
    ax.set_xlim(1, n_eps)
    ax.set_ylim(0, 1)
    ax.grid(alpha=.3)
    # "folder" or "folder/pattern*" (e.g. B100_nodr/nodr_on_*)
    base, _, pattern = folder_name.rpartition("/") if "*" in folder_name else (folder_name, "", "*")
    folder = find(base)
    runs = [] if folder is None else [
        r for r in sorted(folder.glob(pattern))
        if r.is_dir() and "_incomplete_" not in r.name and (r / "metrics.csv").exists()]
    lengths = [len(upright(r)) for r in runs]
    if runs and min(lengths) < n_eps:        # e.g. the 10-episode fixed-policy runs
        n_eps = min(lengths)
        ax.set_xlim(1, n_eps)
    fixed = runs and all(json.loads((r / "source.json").read_text()).get("no_learn")
                         for r in runs if (r / "source.json").exists())
    if fixed:
        ax.set_title(f"{title}\n(fixed policy, no learning, {n_eps} episodes)", fontsize=10)
        smooth = 1
    curves: dict[str, list[np.ndarray]] = {}
    for r in runs:
        u = upright(r)
        if len(u) >= n_eps:
            curves.setdefault(platform_of(r), []).append(u[:n_eps])
    if not curves:
        ax.text(.5, .5, f"no runs yet\n({folder_name})", ha="center", va="center",
                transform=ax.transAxes, color="0.5")
        return
    k = max(1, smooth)
    x = np.arange(k, n_eps + 1)
    for key, label, col in PLATFORMS:
        if key not in curves:
            continue
        A = np.vstack(curves[key])
        S = np.array([np.convolve(np.nan_to_num(a), np.ones(k) / k, mode="valid") for a in A])
        ax.plot(x, S.mean(0), color=col, lw=1.8, label=f"{label} (n={len(A)})")
        if len(A) > 1:
            ax.fill_between(x, S.min(0), S.max(0), color=col, alpha=.15, lw=0)
    ax.legend(fontsize=7, loc="lower right")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rate", type=int, default=100)
    p.add_argument("--tl", help="top left: no timing DR, without pivot")
    p.add_argument("--tr", help="top right: timing DR, without pivot")
    p.add_argument("--bl", help="bottom left: no timing DR, with pivot")
    p.add_argument("--br", help="bottom right: timing DR, with pivot")
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--smooth", type=int, default=3)
    p.add_argument("--out", type=Path, default=Path("dr_grid.png"))
    a = p.parse_args(argv)
    hz = a.rate
    tl = a.tl or (f"B{hz}_clean_no_dr" if find(f"B{hz}_clean_no_dr")
                  else f"B{hz}_nodr/nodr_on_*")        # fall back to the zero-shot runs
    panels = [tl, a.tr or f"B{hz}_rig",
              a.bl or f"B{hz}_pivot_no_dr", a.br or f"B{hz}_pivot"]
    titles = ["No timing DR in sim, without pivot weight",
              "Timing DR in sim, without pivot weight",
              "No timing DR in sim, with pivot weight",
              "Timing DR in sim, with pivot weight"]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.4), sharey=True)
    for ax, folder, title in zip(axs.flat, panels, titles):
        draw(ax, folder, title, a.episodes, a.smooth)
    for ax in axs.flat:
        ax.tick_params(labelbottom=True)
    for ax in axs[1]:
        ax.set_xlabel("Episode on the rig")
    for ax in axs[:, 0]:
        ax.set_ylabel(f"Time upright ({a.smooth}-episode rolling mean)")
    fig.suptitle(f"{hz} Hz fine-tuning on the rig (mean over seeds, band = min-max)")
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print("wrote", a.out)
    for folder in panels:
        f = find(folder.rpartition("/")[0] if "*" in folder else folder)
        print(f"  {folder:22s} {f if f else 'not found'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

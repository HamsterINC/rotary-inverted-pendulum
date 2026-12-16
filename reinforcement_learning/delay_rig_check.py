"""delay_rig_check.py - check the sim's delay tolerance on the rig.

Runs the Linux (cpu) inference path with an artificial extra transport delay
(finetune_async --extra-delay-ms) and a FIXED policy (--no-learn), for the
no-timing-DR model and the Linux timing-DR model of each seed, at a few delays.
Compare with the sim curve of delay_sweep.py: if the rig fails where the sim
says it should, the sim's delay model (and so the timing-DR question) holds.

    python delay_rig_check.py show                       # print the runs, start nothing
    sudo -E python delay_rig_check.py rig                # board: all runs, asks before each
    python delay_rig_check.py summary                    # table (+ sim curve if present)

Defaults: 100 Hz, seeds 0,1,2, delays 0,20,30,40 ms, 5 episodes per run
(24 runs, about an hour). In the sim (delay_sweep.py) every model holds up to
about 20 ms and fails between 25 and 40 ms; 30 ms separates the models most.
Runs go to runs/B<rate>_delay/<model>_s<seed>_d<ms>/. Finished runs are
skipped, so after Ctrl-C the same command continues. Model order alternates
per seed and delay. Use multiples of the control period (10 ms at 100 Hz): the
whole periods go through a queue, a remainder would be a sleep inside the loop.

The extra delay comes on top of Linux's own ~3 ms. Both models are run on the
same platform, so the difference between them is the timing DR only.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from disturbance_study import finished, run_child  # noqa: E402  (Ctrl-C safe child runner)

MODELS = ("nodr", "dr_cpu")


def source(model: str, seed: int, hz: int) -> str:
    return f"Training/runs/B{hz}_nodr_s{seed}" if model == "nodr" else f"Training/runs/B{hz}_cpu_s{seed}"


def label(d: float) -> str:
    return f"{d:g}".replace(".", "p")


def plan(a) -> list[dict]:
    out = []
    for i, d in enumerate(a.delays):
        for seed in a.seeds:
            order = MODELS if (i + seed) % 2 == 0 else MODELS[::-1]
            for m in order:
                out.append({"model": m, "seed": seed, "delay_ms": d,
                            "source": source(m, seed, a.rate),
                            "name": f"B{a.rate}_delay/{m}_s{seed}_d{label(d)}"})
    return out


def cmd(r: dict, a, extra: list[str]) -> list[str]:
    return [sys.executable, "finetune_async.py", r["source"], "--inference", "cpu",
            "--checkpoint", "selected.zip", "--control-freq", str(a.rate), "--no-learn",
            "--episodes", str(a.episodes), "--dt-jitter-frac", "0.0", "--reset-settle-s", "5",
            "--extra-delay-ms", f"{r['delay_ms']:g}", *extra, "--run-name", r["name"]]


def stage_rig(a, extra: list[str]) -> int:
    runs = plan(a)
    missing = sorted({r["source"] for r in runs if not (HERE / r["source"] / "selected.zip").exists()})
    if missing:
        raise SystemExit("cannot start, no selected.zip in:\n  " + "\n  ".join(missing))
    for i, r in enumerate(runs):
        out = HERE / "runs" / r["name"]
        tag = f"[{i + 1}/{len(runs)}] {r['name']}"
        if finished(out, a.episodes):
            print(f"{tag}: done, skipping")
            continue
        if out.exists():
            n = 1
            while out.with_name(f"{out.name}_incomplete_{n}").exists():
                n += 1
            out.rename(out.with_name(f"{out.name}_incomplete_{n}"))
        print(f"\n{tag}: model {r['source'].split('/')[-1]}, Linux inference, "
              f"extra delay {r['delay_ms']:g} ms, fixed policy, {a.episodes} episodes")
        try:
            input("    Clean rig (no weight, no magnet)? Enter = start, Ctrl-C = stop here ")
        except (KeyboardInterrupt, EOFError):
            print("\nStopped. Run the same command again to continue.")
            return 1
        c = cmd(r, a, extra)
        print("    " + " ".join(c[1:]), flush=True)
        code, interrupted = run_child(c)
        if interrupted:
            print("\nStopped. Run the same command again to continue.")
            return 1
        if code != 0 or not finished(out, a.episodes):
            print(f"{tag}: FAILED or too few episodes (run the same command to retry)")
    print("\nDone. Next: python delay_rig_check.py summary")
    return 0


def read_up(run: Path) -> list[float]:
    vals = []
    for row in csv.DictReader(open(run / "metrics.csv")):
        try:
            vals.append(float(row["frac_upright"]))
        except (TypeError, ValueError):
            pass
    return vals


def stage_summary(a) -> int:
    import numpy as np
    base = next((r / f"B{a.rate}_delay" for r in (HERE / "runs", HERE / "SIM_REAL", HERE)
                 if (r / f"B{a.rate}_delay").is_dir()), None)
    if base is None:
        raise SystemExit(f"no runs/B{a.rate}_delay folder")
    res: dict[tuple[str, float], list[float]] = {}
    for r in plan(a):
        run = base / Path(r["name"]).name
        if (run / "metrics.csv").exists() and finished(run, a.episodes):
            res.setdefault((r["model"], r["delay_ms"]), []).append(float(np.mean(read_up(run))))
    sim = {}
    sf = HERE / f"B{a.rate}_delay_sweep" / "sweep.csv"
    if sf.exists():
        for row in csv.DictReader(open(sf)):
            if row["model"] in MODELS:
                sim.setdefault((row["model"], float(row["delay_ms"])), []).append(float(row["upright"]))
    print(f"Rig: {base}  (time upright, mean over seeds; sim = delay_sweep.py, nominal physics)\n")
    print(f"{'extra delay':>11s}  " + "  ".join(f"{m + ' rig':>14s} {m + ' sim':>12s}" for m in MODELS))
    for d in a.delays:
        cells = []
        for m in MODELS:
            v = res.get((m, d), [])
            rig = f"{np.mean(v):.3f} (n={len(v)})" if v else "-"
            # the rig's extra delay comes on top of Linux's own ~3 ms
            s = sim.get((m, d), [])
            cells.append(f"{rig:>14s} {(f'{np.mean(s):.3f}' if s else '-'):>12s}")
        print(f"{d:>9g} ms  " + "  ".join(cells))
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for m, col, lab in (("nodr", "#c0392b", "No timing DR"), ("dr_cpu", "#7570b3", "Timing DR (Linux)")):
            ds = sorted(d for (mm, d) in sim if mm == m)
            if ds:
                ax.plot(ds, [np.mean(sim[(m, d)]) for d in ds], "--", color=col, lw=1.2,
                        label=f"{lab}, sim")
            pts = [(d, v) for (mm, d), vs in res.items() if mm == m for v in vs]
            if pts:
                ax.scatter(*zip(*pts), color=col, s=25, zorder=3, label=f"{lab}, rig (per seed)")
        ax.set_xlabel("Extra transport delay (ms)")
        ax.set_ylabel("Time upright")
        ax.set_ylim(0, 1)
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
        ax.set_title(f"{a.rate} Hz, Linux inference: extra delay, rig vs sim")
        fig.tight_layout()
        fig.savefig(a.plot, dpi=150)
        print("\nwrote", a.plot)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("stage", choices=("show", "rig", "summary"))
    p.add_argument("--rate", type=int, default=100)
    p.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=[0, 1, 2])
    p.add_argument("--delays", type=lambda s: [float(x) for x in s.split(",")],
                   default=[0.0, 20.0, 30.0, 40.0], help="extra delays in ms (default 0,20,30,40)")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--plot", type=Path, default=None, help="[summary] also write a figure")
    a, extra = p.parse_known_args(argv)
    if extra and a.stage == "summary":
        p.error(f"unrecognised arguments {extra}")
    if a.stage == "show":
        for r in plan(a):
            print("python " + " ".join(cmd(r, a, extra)[1:]))
        return 0
    return stage_rig(a, extra) if a.stage == "rig" else stage_summary(a)


if __name__ == "__main__":
    raise SystemExit(main())

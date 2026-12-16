"""delay_sweep.py - how much extra action delay the selected models tolerate, in sim.

Runs every selected model of a rate (each platform's timing-DR model and the
no-timing-DR model, all seeds) in the simulator with NOMINAL physics (no
physics DR) and one fixed transport delay per run, deterministic policy, PL
fixed-point numerics, the same episode seeds for every run. That isolates
the delay: where does each model start to fail, and does timing DR buy margin?

    python delay_sweep.py run  --rate 100 --workers 2       # -> B100_delay_sweep/sweep.csv
    python delay_sweep.py plot --rate 100                   # -> B100_delay_sweep/delay_sweep.png

Resumable: rows already in sweep.csv are skipped. Keep --workers low next to
training: every worker loads SB3 + MuJoCo (about 1 GB each).

The delay is the sim's transport delay (pendulum_env FractionalDelay, at most
8 control ticks = 80 ms at 100 Hz). The marks on the plot are the measured mean
delays of the three platforms (platform_dr_study.timing_dr).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

DELAYS_MS = [0, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80]
PLATFORMS = ("pl", "baremetal", "cpu")
FIELDS = ["model", "seed", "delay_ms", "upright", "return", "caught", "ups"]


def checkpoint(run: Path) -> Path:
    """selected.zip (study selection), else the training's best_model.zip."""
    return run / "selected.zip" if (run / "selected.zip").exists() else run / "best_model.zip"


def models(hz: int, seeds) -> list[tuple[str, int, Path]]:
    """Single-frame study models, plus stacked ones (B<hz>_<x>_h<N>_s<seed>,
    named <model>_h<N>) when they have been trained."""
    out = []
    for s in seeds:
        out.append(("nodr", s, checkpoint(HERE / f"Training/runs/B{hz}_nodr_s{s}")))
        for p in PLATFORMS:
            out.append((f"dr_{p}", s, checkpoint(HERE / f"Training/runs/B{hz}_{p}_s{s}")))
        for run in sorted((HERE / "Training/runs").glob(f"B{hz}_*_h*_s{s}")):
            if "_incomplete_" in run.name or not (run / "last.zip").exists():
                continue                                    # still training
            x, h = run.name.split("_")[1], run.name.split("_")[2]
            out.append((("nodr" if x == "nodr" else f"dr_{x}") + f"_{h}", s, checkpoint(run)))
    return [m for m in out if m[2].exists()]


def job(j) -> dict:
    name, seed, ckpt, delay_ms, hz, episodes = j
    import numpy as np
    import platform_dr_study as st
    from stable_baselines3 import SAC
    from Training.qat import QATSACPolicy
    from Deploy.FPGA.pl_emulator import PLEmulatedPolicy, quantize_obs
    model = SAC.load(ckpt, device="cpu",
                     custom_objects={"policy_class": QATSACPolicy, "buffer_size": 1})
    pol = PLEmulatedPolicy(model.actor)
    a = types.SimpleNamespace(total_steps=100_000, checkpoint_freq=5000, select_episodes=episodes)
    base, _, h = name.partition("_h") if "_h" in name else (name, "", "1")
    platform = "nodr" if base == "nodr" else base[3:]
    from Training import train_sac, train_sac_qat
    argv = st.train_argv(platform, seed, a, hz)
    argv[argv.index("--obs-history-len") + 1] = h           # the model's own stacking
    args, _ = train_sac_qat.parse_all(argv)
    env = train_sac.make_env(**train_sac_qat._train_env_kwargs(args))()
    u = env.unwrapped
    u.domain_randomization = False              # nominal physics, no timing jitter
    u._fixed_transport_delay_s = delay_ms / 1000.0
    cos_up = math.cos(math.radians(20.0))
    ups, rets, caught = [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=10_000 + ep)
        done, up, n, ret = False, 0, 0, 0.0
        while not done:
            obs, r, term, trunc, _ = env.step(pol.predict(quantize_obs(obs), deterministic=True))
            up += int(obs[-4] > cos_up)         # cos(theta) of the newest frame
            n += 1
            ret += float(r)
            done = term or trunc
        ups.append(up / max(n, 1))
        rets.append(ret / max(n, 1))
        caught.append(up > 0)
    env.close()
    return dict(model=name, seed=seed, delay_ms=delay_ms, upright=float(np.mean(ups)),
                **{"return": float(np.mean(rets))}, caught=float(np.mean(caught)),
                ups=" ".join(f"{x:.3f}" for x in ups))


def run(a) -> None:
    from concurrent.futures import ProcessPoolExecutor
    out = HERE / f"B{a.rate}_delay_sweep"
    out.mkdir(exist_ok=True)
    f = out / "sweep.csv"
    done = set()
    if f.exists():
        done = {(r["model"], int(r["seed"]), float(r["delay_ms"])) for r in csv.DictReader(open(f))}
    jobs = [(n, s, str(c), d, a.rate, a.episodes) for d in a.delays
            for n, s, c in models(a.rate, a.seeds) if (n, s, float(d)) not in done]
    print(f"{len(jobs)} runs to do ({len(done)} already in {f.name}), {a.workers} workers", flush=True)
    new = not f.exists()
    with ProcessPoolExecutor(max_workers=a.workers) as ex, open(f, "a", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        if new:
            w.writeheader()
        for r in ex.map(job, jobs):
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
            fh.flush()
            print(f"{r['model']:13s} s{r['seed']} {r['delay_ms']:5.1f} ms  upright "
                  f"{r['upright']:.3f}", flush=True)


def plot(a) -> None:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import platform_dr_study as st
    out = HERE / f"B{a.rate}_delay_sweep"
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    style = {"nodr": ("No timing DR", "#c0392b"), "dr_pl": ("Timing DR: PL", "#1b9e77"),
             "dr_baremetal": ("Timing DR: bare metal", "#d95f02"),
             "dr_cpu": ("Timing DR: Linux", "#7570b3"),
             "nodr_h4": ("No timing DR, 4 frames", "#e67e73"),
             "dr_cpu_h4": ("Timing DR: Linux, 4 frames", "#b3aee0")}
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for m, (label, col) in style.items():
        sel = [r for r in rows if r["model"] == m]
        if not sel:
            continue
        ds = sorted({float(r["delay_ms"]) for r in sel})
        V = [[float(r["upright"]) for r in sel if float(r["delay_ms"]) == d] for d in ds]
        mean = [np.mean(v) for v in V]
        ax.plot(ds, mean, "--o" if "_h" in m else "-o", ms=3, color=col, lw=2.2 if m.startswith("nodr") else 1.4,
                label=f"{label} (n={max(len(v) for v in V)})")
        ax.fill_between(ds, [min(v) for v in V], [max(v) for v in V], color=col, alpha=.12, lw=0)
    for p, (lab, ls, y) in {"pl": ("PL", ":", .50), "baremetal": ("bare metal", "--", .43),
                            "cpu": ("Linux", "-.", .36)}.items():
        mean_ms = st.THESIS_TIMING[p]["eval"]["delay_ms"]       # measured mean
        ax.axvline(mean_ms, color="0.4", ls=ls, lw=1)
        ax.text(mean_ms + 0.4, y, f"{lab} {mean_ms:.1f} ms", fontsize=7, color="0.3")
    ax.axvline(1000 / a.rate, color="0.75", lw=6, alpha=.4)
    ax.text(1000 / a.rate, .97, " 1 control period", fontsize=7, color="0.4", va="top")
    ax.set_xlabel("Transport delay in sim (ms)")
    ax.set_ylabel("Time upright (deterministic, nominal physics)")
    ax.set_ylim(0, 1)
    ax.grid(alpha=.3)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title(f"{a.rate} Hz: delay tolerance of the selected models (mean over seeds, band = min-max)")
    fig.tight_layout()
    fig.savefig(out / "delay_sweep.png", dpi=150)
    print("wrote", out / "delay_sweep.png")
    print(f"\n{'model':13s} " + " ".join(f"{d:>5g}" for d in sorted({float(r['delay_ms']) for r in rows})))
    for m in style:
        sel = [r for r in rows if r["model"] == m]
        if sel:
            ds = sorted({float(r["delay_ms"]) for r in sel})
            print(f"{m:13s} " + " ".join(
                f"{np.mean([float(r['upright']) for r in sel if float(r['delay_ms']) == d]):5.2f}"
                for d in ds))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("run", "plot"))
    p.add_argument("--rate", type=int, default=100)
    p.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=[0, 1, 2])
    p.add_argument("--delays", type=lambda s: [float(x) for x in s.split(",")], default=DELAYS_MS,
                   help="delays in ms (default: %(default)s)")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args(argv)
    run(a) if a.stage == "run" else plot(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

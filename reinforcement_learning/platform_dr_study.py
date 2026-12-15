"""platform_dr_study.py - option B: one QAT policy per platform, its domain
randomisation set from that platform's MEASURED loop timing, several seeds,
the same checkpoint selection for all, then fine-tuning on the rig in a
balanced order. 50 Hz throughout (the B100_* runs and B100_study are the older
100 Hz version).

Run from reinforcement_learning/. One command per machine:

    python platform_dr_study.py all        # PC: train every model, then select checkpoints
    python platform_dr_study.py rig        # board: fine-tune every selected model
    python platform_dr_study.py summary    # either: per-platform results (mean ± std over seeds)

Stages (each skips work that is already done, so re-running continues
where it stopped):

    train    Training.train_sac_qat --pl-numerics, 50 Hz, for every
             platform x seed -> Training/runs/B50_<platform>_s<seed>/
    select   every saved checkpoint of a run (checkpoints/, best_model,
             last) is scored on --select-episodes sim episodes under ITS
             platform's DR with the PL's fixed-point numerics (deterministic,
             the same episode seeds for every candidate); the winner is
             copied to <run>/selected.zip. Also scores each selected model
             under every platform's DR (the specialisation table). Writes
             B50_study/manifest.json and B50_study/selection.csv.
    rig      finetune_async.py on each B50_*/selected.zip on its own platform,
             -> runs/B50_rig/<platform>_s<seed>/. The order is a Latin
             square over seeds (pl/baremetal/cpu, then baremetal/cpu/pl, ...)
             so slow rig drift does not favour one platform. The 100 Hz models
             (B100_*) run with --rates 100, or after the 50 Hz ones with
             --rates 50,100 -> runs/B100_rig/.
    summary  summarize_runs.py + summarize_timings.py on runs/B<rate>_rig (or
             SIM_REAL/B<rate>_rig) for every --rates, then one line per rate
             and platform: mean ± std over seeds.

The training/finetune runs need the trained run folders on the board (commit
and pull them, as for any other run).

Timing DR (THESIS_TIMING below, from timings.csv / summarize_timings.py,
measured at 50 Hz with the float policy):
    delay range     [eval-idle mean - 2 std, max(train p99, eval p99)]   per episode
    delay jitter    +- sqrt(3) x train-busy delay std                    per tick
    period jitter   +- sqrt(3) x train-busy period std / 20 ms           per tick
(a uniform +-sqrt(3)·sigma has std sigma). Everything else in the sim and
its DR (plant, friction, accel, obs noise, staleness, theta bias) is the same
for all platforms: the platforms share the rig and the low-level bitstream,
only the policy's compute path differs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN_RUNS = HERE / "Training" / "runs"
STUDY = HERE / "B50_study"
MANIFEST = STUDY / "manifest.json"
RIG_GROUP = "B50_rig"                      # finetune_async: runs/B50_rig/<name>

CONTROL_FREQ = 50.0
PLATFORMS = ("pl", "baremetal", "cpu")      # finetune_async --inference

# Measured loop timing (timings.csv): delays in ms, stds in us.
#   pl         async_pl_FPGA_v2Trail_2026-11-18_1322 (constant: the PL timing latch)
#   baremetal  async_baremetal_FPGA_v2Trail_2026-11-20_1155 (train busy / eval idle)
#   cpu        async_cpu_FPGA_v2Trail_2026-11-20_1131       (train busy / eval idle)
THESIS_TIMING = {
    "pl": {
        "train": dict(delay_ms=0.1873, delay_std_us=0.0, delay_p99_ms=0.1873, period_std_us=0.0),
        "eval": dict(delay_ms=0.1873, delay_std_us=0.0, delay_p99_ms=0.1873, period_std_us=0.0),
    },
    "baremetal": {
        "train": dict(delay_ms=1.6693, delay_std_us=130.35, delay_p99_ms=2.0897, period_std_us=165.63),
        "eval": dict(delay_ms=1.5395, delay_std_us=19.64, delay_p99_ms=1.6389, period_std_us=17.89),
    },
    "cpu": {
        "train": dict(delay_ms=4.4713, delay_std_us=1046.27, delay_p99_ms=8.4300, period_std_us=1358.11),
        "eval": dict(delay_ms=3.1459, delay_std_us=290.40, delay_p99_ms=4.3776, period_std_us=259.15),
    },
}

# Same task and control rate as Model_*_qat.
TRAIN_ARGS = [
    "--pl-numerics", "--domain-randomization", "--net-arch", "256,256",
    "--obs-history-len", "1", "--action-smooth-window", "1",
    "--control-freq", f"{CONTROL_FREQ:g}",
]
FINETUNE_ARGS = ["--episodes", "30", "--dt-jitter-frac", "0.0", "--reset-settle-s", "5",
                 "--eval-learner", "idle"]
# The PL's control rate is fixed in its bitstream. 50 Hz = FpgaDeployClient's default.
PL_BITSTREAM = {100: "Deploy/FPGA/FPGA_DEPLOYMENT_100HERTZ.xsa"}


def timing_dr(platform: str) -> dict:
    """Sim DR settings (seconds / fraction) from the measured timing."""
    t, e = THESIS_TIMING[platform]["train"], THESIS_TIMING[platform]["eval"]
    s3 = math.sqrt(3.0)
    lo = max(0.0, e["delay_ms"] - 2.0 * e["delay_std_us"] / 1000.0)
    hi = max(t["delay_p99_ms"], e["delay_p99_ms"])
    return {
        "delay_min_s": round(lo / 1000.0, 7),
        "delay_max_s": round(hi / 1000.0, 7),
        "delay_jitter_s": round(s3 * t["delay_std_us"] * 1e-6, 7),
        "dt_jitter_frac": round(s3 * t["period_std_us"] * 1e-6 * CONTROL_FREQ, 5),
    }


def dr_args(platform: str) -> list[str]:
    d = timing_dr(platform)
    return ["--dr-transport-delay-min", repr(d["delay_min_s"]),
            "--dr-transport-delay-max", repr(d["delay_max_s"]),
            "--dr-delay-jitter-s", repr(d["delay_jitter_s"]),
            "--dr-dt-jitter-frac", repr(d["dt_jitter_frac"])]


def run_name(platform: str, seed: int) -> str:
    return f"B50_{platform}_s{seed}"


def train_argv(platform: str, seed: int, a) -> list[str]:
    return [*TRAIN_ARGS, *dr_args(platform),
            "--total-steps", str(a.total_steps), "--seed", str(seed),
            "--eval-freq", str(a.checkpoint_freq), "--eval-episodes", "20",
            "--checkpoint-freq", str(a.checkpoint_freq),
            "--run-name", run_name(platform, seed)]


# --------------------------------------------------------------------------- train
def stage_train(a) -> None:
    for seed in a.seeds:
        for plat in a.platforms:
            run = TRAIN_RUNS / run_name(plat, seed)
            if (run / "last.zip").exists():
                print(f"[train] {run.name}: done, skipping")
                continue
            if run.exists():
                stale = run.with_name(f"{run.name}_incomplete_{time.strftime('%Y%m%d_%H%M%S')}")
                print(f"[train] {run.name}: unfinished folder moved to {stale.name}")
                run.rename(stale)
            cmd = [sys.executable, "-m", "Training.train_sac_qat", *train_argv(plat, seed, a)]
            print(f"\n[train] {run.name}: {' '.join(cmd[1:])}", flush=True)
            subprocess.run(cmd, cwd=HERE, check=True)


# --------------------------------------------------------------------------- select
def _candidates(run: Path) -> list[Path]:
    ck = sorted((run / "checkpoints").glob("sac_*_steps.zip"),
                key=lambda p: int(p.stem.split("_")[1]))
    return ck + [p for p in (run / "best_model.zip", run / "last.zip") if p.exists()]


def _make_env(platform: str, seed: int, a):
    """The training env of that platform (same DR, rewards, obs model)."""
    from Training import train_sac, train_sac_qat
    args, _ = train_sac_qat.parse_all(train_argv(platform, seed, a))
    return train_sac.make_env(**train_sac_qat._train_env_kwargs(args))()


def _score(job) -> dict:
    """Mean return / upright fraction of one checkpoint in one platform's DR env,
    PL fixed-point numerics, deterministic, episode seeds 10000.. (common to all)."""
    ckpt, env_platform, seed, a = job
    import numpy as np
    from stable_baselines3 import SAC
    from Training.qat import QATSACPolicy
    from Deploy.FPGA.pl_emulator import PLEmulatedPolicy, quantize_obs
    model = SAC.load(ckpt, device="cpu", custom_objects={"policy_class": QATSACPolicy})
    pol = PLEmulatedPolicy(model.actor)
    env = _make_env(env_platform, seed, a)
    cos_up = math.cos(math.radians(20.0))
    rets, ups = [], []
    for ep in range(a.select_episodes):
        obs, _ = env.reset(seed=10_000 + ep)
        done, ret, up, n = False, 0.0, 0, 0
        while not done:
            obs, r, term, trunc, _ = env.step(pol.predict(quantize_obs(obs), deterministic=True))
            ret += float(r)
            up += int(obs[2] > cos_up)               # obs frame: [.., sin, cos, ..], cos = 1 upright
            n += 1
            done = term or trunc
        rets.append(ret)
        ups.append(up / max(n, 1))
    env.close()
    return {"ckpt": str(ckpt), "env": env_platform, "return": float(np.mean(rets)),
            "return_std": float(np.std(rets)), "upright": float(np.mean(ups))}


def _pool_map(jobs, workers: int):
    from concurrent.futures import ProcessPoolExecutor
    if workers <= 1:
        return [_score(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_score, jobs))


def stage_select(a) -> None:
    STUDY.mkdir(exist_ok=True)
    runs = []
    for seed in a.seeds:
        for plat in a.platforms:
            run = TRAIN_RUNS / run_name(plat, seed)
            if not (run / "last.zip").exists():
                raise SystemExit(f"[select] {run.name} is not trained yet (run the train stage)")
            runs.append((plat, seed, run))

    jobs = [(c, plat, seed, a) for plat, seed, run in runs for c in _candidates(run)]
    print(f"[select] scoring {len(jobs)} checkpoints x {a.select_episodes} episodes "
          f"on {a.workers} workers", flush=True)
    scores = _pool_map(jobs, a.workers)

    rows, selected = [], {}
    for plat, seed, run in runs:
        mine = [s for s in scores if Path(s["ckpt"]).parent in (run, run / "checkpoints")]
        best = max(mine, key=lambda s: s["return"])
        shutil.copyfile(best["ckpt"], run / "selected.zip")
        selected[(plat, seed)] = run / "selected.zip"
        print(f"[select] {run.name}: {Path(best['ckpt']).name} "
              f"(return {best['return']:.0f} +- {best['return_std']:.0f}, "
              f"upright {best['upright']:.3f}) -> selected.zip")
        for s in mine:
            rows.append(dict(run=run.name, platform=plat, seed=seed, env=plat,
                             checkpoint=Path(s["ckpt"]).name, selected=s is best,
                             **{k: s[k] for k in ("return", "return_std", "upright")}))

    # specialisation table: every selected model under every platform's DR
    cross_jobs = [(selected[(p, s)], env_p, s, a) for p, s, _ in runs for env_p in a.platforms]
    print(f"[select] cross table: {len(cross_jobs)} model x platform evaluations", flush=True)
    cross = _pool_map(cross_jobs, a.workers)
    for (p, s, _), c in zip([(p, s, r) for p, s, r in runs for _ in a.platforms], cross):
        rows.append(dict(run=run_name(p, s), platform=p, seed=s, env=c["env"],
                         checkpoint="selected.zip", selected="cross",
                         **{k: c[k] for k in ("return", "return_std", "upright")}))

    with open(STUDY / "selection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\nSim, selected models (rows: trained for, columns: evaluated under), "
          "mean return over seeds:")
    print("              " + "".join(f"{e:>12s}" for e in a.platforms))
    for p in a.platforms:
        vals = []
        for e in a.platforms:
            r = [c["return"] for (pp, s, _), c in
                 zip([(pp, s, r) for pp, s, r in runs for _ in a.platforms], cross)
                 if pp == p and c["env"] == e]
            vals.append(sum(r) / len(r))
        print(f"  {p:>10s}  " + "".join(f"{v:12.0f}" for v in vals))

    manifest = {
        "control_freq_hz": CONTROL_FREQ,
        "timing_source": "timings.csv (thesis, 50 Hz, float policy)",
        "timing": THESIS_TIMING,
        "dr": {p: timing_dr(p) for p in a.platforms},
        "train_args": TRAIN_ARGS, "total_steps": a.total_steps,
        "select_episodes": a.select_episodes, "seeds": a.seeds,
        "models": [{"platform": p, "seed": s,
                    "run": f"Training/runs/{run_name(p, s)}",   # posix: read on the board
                    "checkpoint": "selected.zip"} for p, s, _ in runs],
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2))
    print(f"\n[select] wrote {MANIFEST.relative_to(HERE)} and selection.csv")


# --------------------------------------------------------------------------- rig
def rig_order(models: list[dict], seeds: list[int], platforms: list[str]) -> list[dict]:
    """Latin square: seed k starts at platform k (mod n), so every platform runs
    first, middle and last equally often."""
    by = {(m["platform"], m["seed"]): m for m in models}
    out = []
    for k, seed in enumerate(seeds):
        rot = platforms[k % len(platforms):] + platforms[:k % len(platforms)]
        out += [by[(p, seed)] for p in rot if (p, seed) in by]
    return out


def stage_rig(a, extra: list[str]) -> int:
    """Fine-tune Training/runs/B<rate>_<platform>_s<seed>/selected.zip, all 50 Hz
    models first, then (only if --rates asks for it) the 100 Hz ones."""
    platforms = [p for p in PLATFORMS if p in a.platforms]
    jobs = []
    for hz in sorted(a.rates):
        models = [{"platform": p, "seed": s, "hz": hz,
                   "run": f"Training/runs/B{hz}_{p}_s{s}"} for s in a.seeds for p in platforms]
        jobs += rig_order(models, a.seeds, platforms)
    problems = []
    for m in jobs:                              # check everything before the motor moves
        run = HERE / m["run"]
        if not (run / "selected.zip").exists():
            problems.append(f"{m['run']}: no selected.zip")
            continue
        trained = json.loads((run / "config.json").read_text()).get("control_freq_hz")
        if trained != m["hz"]:
            problems.append(f"{m['run']}: trained at {trained} Hz, not {m['hz']} Hz")
    if problems:
        raise SystemExit("[rig] cannot start:\n  " + "\n  ".join(problems)
                         + "\nRun the select stage on the PC and pull the run folders here")

    failed = []
    for m in jobs:
        group = f"B{m['hz']}_rig"
        name = f"{m['platform']}_s{m['seed']}"
        label = f"{group}/{name}"
        out = HERE / "runs" / group / name
        if (out / "run_summary.json").exists():
            print(f"[rig] {label}: done, skipping")
            continue
        if out.exists():
            stale = out.with_name(f"{name}_incomplete_{time.strftime('%Y%m%d_%H%M%S')}")
            print(f"[rig] {label}: unfinished folder moved to {stale.name}")
            out.rename(stale)
        bitstream = PL_BITSTREAM.get(m["hz"]) if m["platform"] == "pl" else None
        cmd = [sys.executable, "finetune_async.py", m["run"], "--inference", m["platform"],
               "--checkpoint", "selected.zip", "--control-freq", str(m["hz"]),
               *FINETUNE_ARGS, *(["--bitstream", bitstream] if bitstream else []),
               "--run-name", label, *extra]
        print(f"\n[rig] {label}: {' '.join(cmd[1:])}", flush=True)
        if subprocess.run(cmd, cwd=HERE).returncode != 0:
            print(f"[rig] {label}: FAILED (re-run the rig stage to retry it)")
            failed.append(label)
    if failed:
        print(f"\n[rig] failed: {', '.join(failed)}")
    return 1 if failed else 0


# --------------------------------------------------------------------------- summary
def rig_dir(hz: int) -> Path | None:
    """runs/B<hz>_rig on the board; SIM_REAL/B<hz>_rig where results are kept after."""
    for root in (HERE / "runs", HERE / "SIM_REAL"):
        if (root / f"B{hz}_rig").is_dir():
            return root / f"B{hz}_rig"
    return None


def _ms(v: list[float]) -> tuple[float, float]:
    m = sum(v) / len(v)
    return m, (math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0)


def stage_summary(a) -> None:
    found = {hz: rig_dir(hz) for hz in sorted(a.rates)}
    for hz, d in found.items():
        if d is None:
            print(f"[summary] {hz} Hz: no runs (looked for runs/B{hz}_rig and SIM_REAL/B{hz}_rig)")
    found = {hz: d for hz, d in found.items() if d is not None}
    if not found:
        raise SystemExit("no rig runs to summarise")
    summarize_folders(found)


def summarize_folders(found: dict) -> None:
    """The summary tables for {rate: folder of fine-tune runs}: summarize_runs.py
    and summarize_timings.py per folder, then one line per rate and platform.
    disturbance_study.py prints its disturbed runs with this too."""
    table = []
    for hz, rig in found.items():
        print(f"\n========== {hz} Hz: {rig.relative_to(HERE)} ==========", flush=True)
        for script in ("summarize_runs.py", "summarize_timings.py"):
            subprocess.run([sys.executable, script, str(rig)], cwd=HERE)
        for plat in PLATFORMS:
            per_run = []
            for d in sorted(rig.glob(f"{plat}_s*")):
                f = d / "metrics.csv"
                if not f.exists() or "_incomplete_" in d.name:
                    continue
                with open(f, newline="") as fh:
                    ev = [r for r in csv.DictReader(fh) if r.get("mode") == "eval"]
                if ev:
                    n = sum(float(r["n_steps"]) for r in ev)   # 100 Hz: twice the steps
                    per_run.append((sum(float(r["return"]) for r in ev) / n,
                                    100 * sum(float(r["frac_upright"]) for r in ev) / len(ev)))
            if per_run:
                table.append((hz, plat, len(per_run), _ms([r for r, _ in per_run]),
                              _ms([u for _, u in per_run])))

    print("\nPer rate and platform, eval episodes, mean +- std over seeds "
          "(each seed = one fine-tune run).\nReturn per control step, so 50 and 100 Hz "
          "compare (an 8 s episode has 400 or 800 steps).")
    print(f"  {'rate':>6s} {'platform':10s} {'runs':>4s} {'return/step':>16s} {'upright %':>14s}")
    for hz, plat, n, (rm, rs), (um, us) in table:
        print(f"  {hz:4d}Hz {plat:10s} {n:4d} {rm:8.2f} +- {rs:5.2f} {um:8.1f} +- {us:4.1f}")


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("all", "train", "select", "rig", "summary", "show"),
                   help="show = print the per-platform DR and commands, run nothing")
    p.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=[0, 1, 2])
    p.add_argument("--platforms", type=lambda s: s.split(","), default=list(PLATFORMS))
    p.add_argument("--total-steps", type=int, default=360_000)
    p.add_argument("--checkpoint-freq", type=int, default=20_000,
                   help="checkpoint (= selection candidate) and periodic eval interval")
    p.add_argument("--rates", type=lambda s: [int(x) for x in s.split(",")], default=[50],
                   help="[rig, summary] which models: 50 (default), 100, or 50,100 (50 Hz first)")
    p.add_argument("--select-episodes", type=int, default=50)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                   help="processes for the select stage")
    a, extra = p.parse_known_args(argv)
    bad = [x for x in a.platforms if x not in PLATFORMS]
    if bad:
        p.error(f"unknown platform(s) {bad}; choose from {PLATFORMS}")
    if not a.rates or set(a.rates) - {50, 100}:
        p.error("--rates takes 50, 100 or 50,100")
    if extra and a.stage != "rig":
        p.error(f"unrecognised arguments {extra} (extra arguments are passed to "
                "finetune_async.py in the rig stage only)")

    if a.stage == "show":
        for plat in a.platforms:
            d = timing_dr(plat)
            print(f"{plat:10s} delay {d['delay_min_s']*1e3:.3f}-{d['delay_max_s']*1e3:.3f} ms, "
                  f"delay jitter +-{d['delay_jitter_s']*1e3:.3f} ms, "
                  f"period jitter +-{100*d['dt_jitter_frac']:.2f} %")
            print(f"           python -m Training.train_sac_qat "
                  f"{' '.join(train_argv(plat, a.seeds[0], a))}")
        return 0
    if a.stage in ("all", "train"):
        stage_train(a)
    if a.stage in ("all", "select"):
        stage_select(a)
    if a.stage == "rig":
        return stage_rig(a, extra)
    if a.stage == "summary":
        stage_summary(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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

Fully timing-naive variant (--naive, implies --nodr): the same, but the
observation staleness is fixed at 4 ms as well. Without it every model,
no-DR included, trains with 2-10 ms of randomised staleness, which acts on
the loop like a transport delay. Models B<rate>_naive_s<seed>, study
B<rate>_naive_study, rig runs runs/B<rate>_naive/.

No-timing-DR comparison (--nodr, any stage; --rates picks 50 and/or 100 Hz):
how much worse is a policy trained WITHOUT timing randomisation on each
platform? One no-DR model per seed runs on all three platforms, so the
platform's timing is the only thing that differs; it is compared with the
platform-matched B<rate>_<platform> model on the same platform and seed.

    python platform_dr_study.py all --nodr --rates 100     # PC: train + select
    python platform_dr_study.py rig --nodr --rates 100     # board
    python platform_dr_study.py summary --nodr --rates 100

    train    Training/runs/B<rate>_nodr_s<seed>/: same task, QAT, seed, step
             count and checkpoint interval as the B<rate>_pl_s<seed> model,
             but delay 0, no delay jitter, no period jitter.
    select   its checkpoints are scored in that no-timing-DR sim (choosing
             under a platform's timing would leak timing knowledge into the
             model); then the selected no-DR and matched models are scored
             under every platform's timing DR in sim (the sim's prediction).
             -> B<rate>_nodr_study/selection.csv
    rig      fixed policies (--no-learn: fine-tuning would repair the drop),
             --nodr-episodes deterministic episodes per run: the no-DR and the
             matched model on each platform, -> runs/B<rate>_nodr/
             <nodr|matched>_on_<platform>_s<seed>/. Platform order rotates
             per seed, model order alternates.
    summary  per rate and platform: matched vs no-DR, and the change per seed
             (same platform, same seed), mean ± std over seeds.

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

Corrected simulator (--tag v3). On 2026-12-25 Simulation/pendulum_env.py changed:
no sensor age on top of the measured delay (was 4 ms / DR 2-10 ms), an arm
velocity that ramps within a control step, a joint limit in radians, a 4000-count
motor encoder, actions that take effect at their exact time, and the motor response
(MOTOR_RESPONSE_HZ), as a soft position actuator. (The short-lived tag v2 had the
same response in front of a stiff actuator.) Models trained before that are the
untagged B50_* / B100_* runs. New ones need a tag, which goes into every name
(Training/runs/B100v3_naive_s0, B100v3_study, runs/B100v3_naive/...), so old
and new are never overwritten or mixed. Tagged models are 100 Hz only and use the
timing measured at 100 Hz (TIMING_100HZ):
    delay         d_min + Exp(m), m uniform in the measured range, drawn per episode
    sample period 10 ms + whole 2 ms samples, geometric, scale drawn per episode
The section "Timing DR" above describes the untagged models. Those counted the
delay jitter twice: their period jitter is the std of the action -> action
period, which already contains the change in delay.

    python platform_dr_study.py all --tag v3 --rates 100 --platforms baremetal,cpu
    python platform_dr_study.py all --tag v3 --rates 100 --naive
    python platform_dr_study.py rig --tag v3 --rates 100 --naive      # board

The PL needs no timing-DR model: its delay is a constant 0.17 ms without jitter,
so there is nothing to randomise and it runs the naive model.

Timing-DR policies with and without training running (--load, v3 only): each policy
on its own platform with frozen weights, the same test, checks and run folder as
platform_naive_study.py -> runs/B100v3_load/matched_on_<platform>_s<seed>/.

    python platform_dr_study.py rig --load        # board: 6 runs, ~25 min
    python platform_dr_study.py summary --load    # check and summarise
    python platform_dr_study.py show --load       # only print the commands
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


def rel(p: Path) -> str:
    """Path for printing: relative to this folder when it is inside it."""
    p = Path(p).resolve()
    try:
        return str(p.relative_to(HERE))
    except ValueError:
        return str(p)
TRAIN_RUNS = HERE / "Training" / "runs"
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

# Measured at 100 Hz with the Q6.9 policies, all 9 runs per platform of B100_naive
# (naive models) and B100_pivot_naive (eval and train episodes), step_timing.csv.
#   delay_min_s   1st percentile of the delay without training
#   delay_exp_s   lowest and highest episode mean of the delay, minus delay_min_s
#   period_exp_s  the same for the extra sample period (sample -> sample =
#                 action period - change in delay). Bare metal and the PL never
#                 miss a sample.
TIMING_100HZ = {
    "pl": {"delay_min_s": 0.0001719, "delay_exp_s": (0.0, 0.0), "period_exp_s": (0.0, 0.0)},
    "baremetal": {"delay_min_s": 0.001796, "delay_exp_s": (0.0, 0.00016),
                  "period_exp_s": (0.0, 0.0)},
    "cpu": {"delay_min_s": 0.001972, "delay_exp_s": (0.0001, 0.00426),
            "period_exp_s": (0.0, 0.00274)},
}
TAG = ""                     # --tag: "" = models from before the simulator correction


def prefix(hz: float) -> str:
    """Start of every model, study and rig folder name of one rate."""
    return f"B{hz:g}{TAG}"


# Same task and control rate as Model_*_qat.
TASK_ARGS = [
    "--pl-numerics", "--domain-randomization", "--net-arch", "256,256",
    "--obs-history-len", "1", "--action-smooth-window", "1",
]
# The no-timing-DR model: everything else (plant, friction, noise, ...) is randomised
# as for the platform models. Explicit zeros: unset flags mean the env's defaults
# (0-20 ms delay, +-5 % period jitter, +-0.1 tick delay jitter).
NODR = "nodr"          # switched to NAIVE by --naive (main)
NAIVE = "naive"
# --naive: like no-DR, but the observation staleness is fixed too (the env
# randomises it 2-10 ms per episode for every model otherwise), so the model
# sees no timing variation at all. Fixed at the env nominal.
NAIVE_STALENESS_S = 0.004     # untagged models only; tagged: 0 for every model
NODR_DR = {"delay_min_s": 0.0, "delay_max_s": 0.0, "delay_jitter_s": 0.0, "dt_jitter_frac": 0.0}
NODR_EPISODES = 10
RECIPE = {50: (360_000, 20_000), 100: (100_000, 5_000)}   # total steps, checkpoint interval
FINETUNE_ARGS = ["--episodes", "30", "--dt-jitter-frac", "0.0", "--reset-settle-s", "5",
                 "--eval-learner", "idle"]
# The PL's control rate is fixed in its bitstream. 50 Hz = FpgaDeployClient's default.
PL_BITSTREAM = {100: "Deploy/FPGA/FPGA_DEPLOYMENT_100HERTZ.xsa"}


def timing_dr(platform: str, hz: float = CONTROL_FREQ) -> dict:
    """Sim DR settings from the measured timing. Tagged models: TIMING_100HZ.
    Untagged (before 2026-12-25): uniform ranges in seconds, period jitter as a
    fraction of the control period; kept to document those models."""
    if platform in ("nodr", NAIVE):
        return dict(NODR_DR)
    if TAG:
        t = TIMING_100HZ[platform]
        return {**NODR_DR, "delay_min_s": t["delay_min_s"], "delay_max_s": t["delay_min_s"],
                "delay_exp_s": t["delay_exp_s"], "period_exp_s": t["period_exp_s"]}
    t, e = THESIS_TIMING[platform]["train"], THESIS_TIMING[platform]["eval"]
    s3 = math.sqrt(3.0)
    lo = max(0.0, e["delay_ms"] - 2.0 * e["delay_std_us"] / 1000.0)
    hi = max(t["delay_p99_ms"], e["delay_p99_ms"])
    return {
        "delay_min_s": round(lo / 1000.0, 7),
        "delay_max_s": round(hi / 1000.0, 7),
        "delay_jitter_s": round(s3 * t["delay_std_us"] * 1e-6, 7),
        "dt_jitter_frac": round(s3 * t["period_std_us"] * 1e-6 * hz, 5),
    }


def dr_args(platform: str, hz: float = CONTROL_FREQ) -> list[str]:
    d = timing_dr(platform, hz)
    # Always explicit, so the env default cannot change a model silently.
    if TAG:
        age = (0.0, 0.0)
    else:
        age = (NAIVE_STALENESS_S,) * 2 if platform == NAIVE else (0.002, 0.010)
    return ["--dr-transport-delay-min", repr(d["delay_min_s"]),
            "--dr-transport-delay-max", repr(d["delay_max_s"]),
            "--dr-delay-jitter-s", repr(d["delay_jitter_s"]),
            "--dr-dt-jitter-frac", repr(d["dt_jitter_frac"]),
            *(x for key, flag in (("delay_exp_s", "--dr-delay-exp-s"),
                                  ("period_exp_s", "--dr-period-exp-s"))
              if key in d for x in (flag, *map(repr, d[key]))),
            "--dr-obs-staleness-min", repr(age[0]), "--dr-obs-staleness-max", repr(age[1])]


def run_name(platform: str, seed: int, hz: float = CONTROL_FREQ) -> str:
    return f"{prefix(hz)}_{platform}_s{seed}"


def train_argv(platform: str, seed: int, a, hz: float = CONTROL_FREQ,
               total_steps: int | None = None, checkpoint_freq: int | None = None) -> list[str]:
    steps = total_steps or a.total_steps or RECIPE[int(hz)][0]
    freq = checkpoint_freq or a.checkpoint_freq or RECIPE[int(hz)][1]
    return [*TASK_ARGS, "--control-freq", f"{hz:g}", *dr_args(platform, hz),
            "--total-steps", str(steps), "--seed", str(seed),
            "--eval-freq", str(freq), "--eval-episodes", "20",
            "--checkpoint-freq", str(freq),
            "--run-name", run_name(platform, seed, hz)]


# --------------------------------------------------------------------------- train
def write_sim_settings(run: Path, platform: str, hz: float) -> None:
    """What config.json does not record: the simulator the model was trained in."""
    from Simulation import pendulum_env as env
    (run / "sim_settings.json").write_text(json.dumps({
        "tag": TAG, "trained_for": platform, "dr": timing_dr(platform, hz),
        "obs_staleness_s": 0.0, "encoder_cpr": env.ENCODER_CPR, "simulator": "2026-12-25",
        "motor_response_hz": env.MOTOR_RESPONSE_HZ, "motor_response_zeta": env.MOTOR_RESPONSE_ZETA,
        "dr_motor_response_hz": env.DR_MOTOR_RESPONSE_HZ_RANGE,
        "dr_motor_response_zeta": env.DR_MOTOR_RESPONSE_ZETA_RANGE,
        "written": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))


def train_one(platform: str, seed: int, a, hz: float) -> None:
    run = TRAIN_RUNS / run_name(platform, seed, hz)
    if (run / "last.zip").exists():
        print(f"[train] {run.name}: done, skipping")
        return
    if run.exists():
        stale = run.with_name(f"{run.name}_incomplete_{time.strftime('%Y%m%d_%H%M%S')}")
        print(f"[train] {run.name}: unfinished folder moved to {stale.name}")
        run.rename(stale)
    cmd = [sys.executable, "-m", "Training.train_sac_qat", *train_argv(platform, seed, a, hz)]
    print(f"\n[train] {run.name}: {' '.join(cmd[1:])}", flush=True)
    subprocess.run(cmd, cwd=HERE, check=True)
    write_sim_settings(run, platform, hz)


def stage_train(a) -> None:
    for hz in sorted(a.rates):
        for seed in a.seeds:
            for plat in a.platforms:
                train_one(plat, seed, a, hz)


# --------------------------------------------------------------------------- select
def _candidates(run: Path) -> list[Path]:
    ck = sorted((run / "checkpoints").glob("sac_*_steps.zip"),
                key=lambda p: int(p.stem.split("_")[1]))
    return ck + [p for p in (run / "best_model.zip", run / "last.zip") if p.exists()]


def _make_env(platform: str, seed: int, a, hz: float = CONTROL_FREQ):
    """The training env of that platform (same DR, rewards, obs model)."""
    from Training import train_sac, train_sac_qat
    args, _ = train_sac_qat.parse_all(train_argv(platform, seed, a, hz))
    return train_sac.make_env(**train_sac_qat._train_env_kwargs(args))()


def _score(job) -> dict:
    """Mean return / upright fraction of one checkpoint in one platform's DR env,
    PL fixed-point numerics, deterministic, episode seeds 10000.. (common to all).
    job = (checkpoint, env platform, seed, args[, rate])."""
    ckpt, env_platform, seed, a = job[:4]
    hz = job[4] if len(job) > 4 else CONTROL_FREQ
    import numpy as np
    from stable_baselines3 import SAC
    from Training.qat import QATSACPolicy
    from Deploy.FPGA.pl_emulator import PLEmulatedPolicy, quantize_obs
    model = SAC.load(ckpt, device="cpu", custom_objects={"policy_class": QATSACPolicy})
    pol = PLEmulatedPolicy(model.actor)
    env = _make_env(env_platform, seed, a, hz)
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


def _set_tag(tag: str) -> None:
    global TAG
    TAG = tag


def _pool_map(jobs, workers: int):
    from concurrent.futures import ProcessPoolExecutor
    if workers <= 1:
        return [_score(j) for j in jobs]
    # Windows starts workers with a fresh import, so TAG would be "" there and the
    # policies would be scored under the old, untagged timing. Hand it over.
    with ProcessPoolExecutor(max_workers=workers, initializer=_set_tag, initargs=(TAG,)) as ex:
        return list(ex.map(_score, jobs))


def stage_select(a) -> None:
    for hz in sorted(a.rates):
        select_rate(a, hz)


def select_rate(a, hz: int) -> None:
    study = HERE / f"{prefix(hz)}_study"
    study.mkdir(exist_ok=True)
    runs = []
    for seed in a.seeds:
        for plat in a.platforms:
            run = TRAIN_RUNS / run_name(plat, seed, hz)
            if not (run / "last.zip").exists():
                raise SystemExit(f"[select] {run.name} is not trained yet (run the train stage)")
            runs.append((plat, seed, run))

    jobs = [(c, plat, seed, a, hz) for plat, seed, run in runs for c in _candidates(run)]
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
    cross_jobs = [(selected[(p, s)], env_p, s, a, hz) for p, s, _ in runs for env_p in a.platforms]
    print(f"[select] cross table: {len(cross_jobs)} model x platform evaluations", flush=True)
    cross = _pool_map(cross_jobs, a.workers)
    for (p, s, _), c in zip([(p, s, r) for p, s, r in runs for _ in a.platforms], cross):
        rows.append(dict(run=run_name(p, s, hz), platform=p, seed=s, env=c["env"],
                         checkpoint="selected.zip", selected="cross",
                         **{k: c[k] for k in ("return", "return_std", "upright")}))

    with open(study / "selection.csv", "w", newline="") as f:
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
        "control_freq_hz": hz, "tag": TAG,
        "timing_source": "B100_naive + B100_pivot_naive step_timing.csv (100 Hz, Q6.9)",
        "timing": TIMING_100HZ,
        "dr": {p: timing_dr(p, hz) for p in a.platforms},
        "train_args": train_argv(a.platforms[0], a.seeds[0], a, hz),
        "select_episodes": a.select_episodes, "seeds": a.seeds,
        "models": [{"platform": p, "seed": s,
                    "run": f"Training/runs/{run_name(p, s, hz)}",   # posix: read on the board
                    "checkpoint": "selected.zip"} for p, s, _ in runs],
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    manifest_path = study / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"\n[select] wrote {manifest_path.relative_to(HERE)} and selection.csv")


# --------------------------------------------------------------------------- rig
def stage_load(a) -> int:
    """The test of platform_naive_study.py with each platform's own timing-DR policy."""
    import platform_naive_study as load
    load.KIND = "matched"
    todo = load.jobs(a.seeds, [p for p in ("cpu", "baremetal") if p in a.platforms])
    if a.stage == "summary":
        return load.summarise(todo)
    return load.rig(todo, argparse.Namespace(dry_run=a.stage == "show", keep_buffer=False))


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
                   "run": f"Training/runs/{run_name(p, s, hz)}"} for s in a.seeds for p in platforms]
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
        group = f"{prefix(m['hz'])}_rig"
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
    """runs/B<hz>_rig on the board; SIM_REAL/ or this folder where results are kept after."""
    for root in (HERE / "runs", HERE / "SIM_REAL", HERE):
        if (root / f"{prefix(hz)}_rig").is_dir():
            return root / f"{prefix(hz)}_rig"
    return None


def _ms(v: list[float]) -> tuple[float, float]:
    m = sum(v) / len(v)
    return m, (math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0)


def stage_summary(a) -> None:
    found = {hz: rig_dir(hz) for hz in sorted(a.rates)}
    for hz, d in found.items():
        if d is None:
            print(f"[summary] {hz} Hz: no runs (looked for runs/{prefix(hz)}_rig and SIM_REAL/{prefix(hz)}_rig)")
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
        print(f"\n========== {hz} Hz: {rel(rig)} ==========", flush=True)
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


# --------------------------------------------------------------------------- no timing DR
def _read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def stage_train_nodr(a) -> None:
    for hz in sorted(a.rates):
        for seed in a.seeds:
            train_one(NODR, seed, a, hz)


def stage_select_nodr(a) -> None:
    platforms = [p for p in PLATFORMS if p in a.platforms]
    for hz in sorted(a.rates):
        study = HERE / f"{prefix(hz)}_{NODR}_study"
        runs = []
        for seed in a.seeds:
            run = TRAIN_RUNS / run_name(NODR, seed, hz)
            if not (run / "last.zip").exists():
                raise SystemExit(f"[select] {run.name} is not trained yet (train --nodr)")
            runs.append((seed, run))
        jobs = [(c, NODR, seed, a, hz) for seed, run in runs for c in _candidates(run)]
        print(f"[select] {hz} Hz no-DR: scoring {len(jobs)} checkpoints x "
              f"{a.select_episodes} episodes in the no-timing-DR sim", flush=True)
        scores = _pool_map(jobs, a.workers)
        rows = []
        for seed, run in runs:
            mine = [s for s in scores if Path(s["ckpt"]).parent in (run, run / "checkpoints")]
            best = max(mine, key=lambda s: s["return"])
            shutil.copyfile(best["ckpt"], run / "selected.zip")
            print(f"[select] {run.name}: {Path(best['ckpt']).name} (return "
                  f"{best['return']:.0f} +- {best['return_std']:.0f}) -> selected.zip")
            rows += [dict(rate_hz=hz, model=NODR, seed=seed, env=NODR,
                          checkpoint=Path(s["ckpt"]).name, selected=s is best,
                          **{k: s[k] for k in ("return", "return_std", "upright")})
                     for s in mine]

        # The sim's prediction: no-DR and matched model under each platform's timing.
        cross = []
        for seed, run in runs:
            for plat in platforms:
                cross.append((NODR, seed, (run / "selected.zip", plat, seed, a, hz)))
                matched = TRAIN_RUNS / run_name(plat, seed, hz) / "selected.zip"
                if matched.exists():
                    cross.append(("matched", seed, (matched, plat, seed, a, hz)))
        print(f"[select] {hz} Hz: {len(cross)} model x platform evaluations", flush=True)
        res = _pool_map([j for _, _, j in cross], a.workers)
        for (kind, seed, _), c in zip(cross, res):
            rows.append(dict(rate_hz=hz, model=kind, seed=seed, env=c["env"],
                             checkpoint="selected.zip", selected="cross",
                             **{k: c[k] for k in ("return", "return_std", "upright")}))
        study.mkdir(exist_ok=True)
        with open(study / "selection.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nSim, {hz} Hz, under each platform's timing DR, mean return over seeds:")
        print(f"  {'platform':10s} {'matched':>9s} {'no-DR':>9s} {'change %':>8s}")
        for plat in platforms:
            got = {k: [c["return"] for (kk, _, _), c in zip(cross, res)
                       if kk == k and c["env"] == plat] for k in ("matched", NODR)}
            mm = sum(got["matched"]) / len(got["matched"]) if got["matched"] else float("nan")
            nm = sum(got[NODR]) / len(got[NODR])
            print(f"  {plat:10s} {mm:9.0f} {nm:9.0f} {100 * (nm - mm) / mm:8.1f}")
        print(f"[select] wrote {(study / 'selection.csv').relative_to(HERE)}")


def nodr_jobs(a) -> list[dict]:
    """Per rate, per seed: platforms in rotating order; per platform both models,
    which one first alternates, so neither always runs on a warmer rig."""
    platforms = [p for p in PLATFORMS if p in a.platforms]
    jobs = []
    for hz in sorted(a.rates):
        for k, seed in enumerate(a.seeds):
            rot = platforms[k % len(platforms):] + platforms[:k % len(platforms)]
            for i, plat in enumerate(rot):
                kinds = ("matched", NODR) if (k + i) % 2 == 0 else (NODR, "matched")
                if TAG and plat == "pl":      # nothing to randomise: no PL timing-DR model
                    kinds = (NODR,)
                for kind in kinds:
                    src = run_name(NODR if kind == NODR else plat, seed, hz)
                    jobs.append({"hz": hz, "seed": seed, "platform": plat, "kind": kind,
                                 "run": f"Training/runs/{src}",
                                 "label": f"{prefix(hz)}_{NODR}/{kind}_on_{plat}_s{seed}"})
    return jobs


def nodr_cmd(m: dict, a, extra: list[str]) -> list[str]:
    bitstream = PL_BITSTREAM.get(m["hz"]) if m["platform"] == "pl" else None
    return [sys.executable, "finetune_async.py", m["run"], "--inference", m["platform"],
            "--checkpoint", "selected.zip", "--control-freq", str(m["hz"]), "--no-learn",
            "--episodes", str(a.nodr_episodes), "--dt-jitter-frac", "0.0",
            "--reset-settle-s", "5", *(["--bitstream", bitstream] if bitstream else []),
            "--run-name", m["label"], *extra]


def stage_rig_nodr(a, extra: list[str]) -> int:
    jobs = nodr_jobs(a)
    problems = []
    for src, hz in sorted({(m["run"], m["hz"]) for m in jobs}):
        run = HERE / src
        if not (run / "selected.zip").exists():
            problems.append(f"{src}: no selected.zip")
        elif _read_json(run / "config.json").get("control_freq_hz") != hz:
            problems.append(f"{src}: trained at "
                            f"{_read_json(run / 'config.json').get('control_freq_hz')} Hz, "
                            f"not {hz} Hz")
    if problems:
        raise SystemExit("[rig] cannot start:\n  " + "\n  ".join(problems)
                         + "\nRun train/select --nodr on the PC and pull the run folders here")
    failed = []
    for i, m in enumerate(jobs):
        out, tag = HERE / "runs" / m["label"], f"[rig {i + 1}/{len(jobs)}] {m['label']}"
        if _read_json(out / "run_summary.json").get("episodes", 0) >= a.nodr_episodes:
            print(f"{tag}: done, skipping")
            continue
        if out.exists():
            stale = out.with_name(f"{out.name}_incomplete_{time.strftime('%Y%m%d_%H%M%S')}")
            print(f"{tag}: unfinished folder moved to {stale.name}")
            out.rename(stale)
        cmd = nodr_cmd(m, a, extra)
        print(f"\n{tag}: {' '.join(cmd[1:])}", flush=True)
        if subprocess.run(cmd, cwd=HERE).returncode != 0 or _read_json(
                out / "run_summary.json").get("episodes", 0) < a.nodr_episodes:
            print(f"{tag}: FAILED or too few episodes (re-run the rig stage to retry it)")
            failed.append(m["label"])
    if failed:
        print(f"\n[rig] failed: {', '.join(failed)}")
    return 1 if failed else 0


def stage_summary_nodr(a) -> None:
    shown = 0
    for hz in sorted(a.rates):
        folder = next((r / f"{prefix(hz)}_{NODR}" for r in (HERE / "runs", HERE / "SIM_REAL")
                       if (r / f"{prefix(hz)}_{NODR}").is_dir()), None)
        if folder is None:
            print(f"[summary] {hz} Hz: no runs (looked for runs/{prefix(hz)}_{NODR} and SIM_REAL/{prefix(hz)}_{NODR})")
            continue
        shown += 1
        res = {}                                   # (kind, platform, seed) -> stats
        for d in sorted(folder.iterdir()):
            f = d / "metrics.csv"
            if "_incomplete_" in d.name or "_on_" not in d.name or not f.exists():
                continue
            kind, rest = d.name.split("_on_")
            plat, seed = rest.rsplit("_s", 1)
            with open(f, newline="") as fh:
                ev = [r for r in csv.DictReader(fh) if r.get("mode") == "eval"]
            if ev:
                res[(kind, plat, int(seed))] = {
                    "upright": 100 * sum(float(r["frac_upright"]) for r in ev) / len(ev),
                    "ret": sum(float(r["return"]) for r in ev) / sum(float(r["n_steps"]) for r in ev),
                    "n": len(ev)}
        print(f"\n========== {hz} Hz: {rel(folder)} ==========")
        print("Fixed policies, deterministic episodes; change = no-DR minus matched (negative = drop), same platform "
              "and seed;\nmean +- std over seeds. Return per control step.")
        print(f"  {'platform':10s} {'seeds':>5s} {'upright % matched':>18s} {'no-DR':>14s} "
              f"{'change (pts)':>14s} {'return/step matched':>20s} {'no-DR':>14s} {'change %':>14s}")

        def cell(v, spec):
            m, s = _ms(v)
            return format(m, spec) + ("" if len(v) < 2 else " +- " + format(s, spec.lstrip("+")))
        for plat in PLATFORMS:
            seeds = sorted(s for k, p, s in res if k == NODR and p == plat
                           and ("matched", p, s) in res)
            if not seeds:
                continue
            mu = [res[("matched", plat, s)]["upright"] for s in seeds]
            nu = [res[(NODR, plat, s)]["upright"] for s in seeds]
            mr = [res[("matched", plat, s)]["ret"] for s in seeds]
            nr = [res[(NODR, plat, s)]["ret"] for s in seeds]
            print(f"  {plat:10s} {len(seeds):5d} {cell(mu, '.1f'):>18s} {cell(nu, '.1f'):>14s} "
                  f"{cell([n - m for n, m in zip(nu, mu)], '+.1f'):>14s} "
                  f"{cell(mr, '.2f'):>20s} {cell(nr, '.2f'):>14s} "
                  f"{cell([100 * (n - m) / m for n, m in zip(nr, mr)], '+.1f'):>14s}")
        lone = sorted(f"{k}_on_{p}_s{s}" for k, p, s in res
                      if (("matched" if k == NODR else NODR), p, s) not in res)
        if lone:
            print(f"  (no partner run yet, left out: {', '.join(lone)})")
    if not shown:
        raise SystemExit("no no-DR runs to summarise")


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("all", "train", "select", "rig", "summary", "show"),
                   help="show = print the per-platform DR and commands, run nothing")
    p.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=[0, 1, 2])
    p.add_argument("--platforms", type=lambda s: s.split(","), default=list(PLATFORMS))
    p.add_argument("--total-steps", type=int, default=None,
                   help="default 360000 at 50 Hz, 100000 at 100 Hz")
    p.add_argument("--checkpoint-freq", type=int, default=None,
                   help="default 20000 at 50 Hz, 5000 at 100 Hz: checkpoint (= selection candidate) and periodic eval interval")
    p.add_argument("--rates", type=lambda s: [int(x) for x in s.split(",")], default=[50],
                   help="which models: 50 (default), "
                        "100, or 50,100 (50 Hz first)")
    p.add_argument("--tag", default="",
                   help="study tag in every folder name, e.g. v3 = the corrected simulator. "
                        "Required to train or select; empty = the runs from before")
    p.add_argument("--nodr", action="store_true",
                   help="the no-timing-DR comparison instead of the platform study (see above)")
    p.add_argument("--naive", action="store_true",
                   help="with --nodr (implied): no timing variation at all. Untagged models "
                        "only: also fix the observation staleness at "
                        f"{NAIVE_STALENESS_S * 1e3:g} ms instead of the 2-10 ms every model "
                        "is trained with; models B<rate>_naive_s<seed>, runs B<rate>_naive")
    p.add_argument("--load", action="store_true",
                   help="[rig, summary, show] the timing-DR policies with frozen weights, with "
                        "and without training running (v3, 100 Hz, Linux and bare metal)")
    p.add_argument("--nodr-episodes", type=int, default=NODR_EPISODES,
                   help="[rig --nodr] deterministic episodes per fixed-policy run")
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

    if a.load:
        if a.stage not in ("rig", "summary", "show"):
            p.error("--load works with rig, summary and show")
        if a.nodr or a.naive:
            p.error("--load runs the timing-DR policies; for the naive ones use "
                    "platform_naive_study.py")
        if a.tag not in ("", "v3") or extra:
            p.error("--load has fixed settings (v3, 100 Hz) and takes no extra arguments")
        if not set(a.platforms) & {"cpu", "baremetal"}:
            p.error("the PL has no timing-DR policy")
        return stage_load(a)

    global TAG
    TAG = a.tag
    if TAG and not TAG.isalnum():
        p.error("--tag takes letters and digits only")
    if a.stage in ("all", "train", "select") and not TAG:
        p.error("the simulator changed on 2026-12-25: training or selecting needs a new "
                "--tag (e.g. --tag v3), so the older models are not mixed with it")
    if TAG and a.rates != [100]:
        p.error("tagged models exist at 100 Hz only (timing measured there): add --rates 100")
    if a.naive:
        global NODR
        NODR, a.nodr = NAIVE, True
    if a.nodr:
        if a.stage == "show":
            for hz in sorted(a.rates):
                for seed in a.seeds:
                    print(f"python -m Training.train_sac_qat "
                          f"{' '.join(train_argv(NODR, seed, a, hz))}")
            for m in nodr_jobs(a):
                print(f"{m['label']}: python {' '.join(nodr_cmd(m, a, extra)[1:])}")
            return 0
        if a.stage in ("all", "train"):
            stage_train_nodr(a)
        if a.stage in ("all", "select"):
            stage_select_nodr(a)
        if a.stage == "rig":
            return stage_rig_nodr(a, extra)
        if a.stage == "summary":
            stage_summary_nodr(a)
        return 0
    if a.stage == "show":
        hz = a.rates[0]
        for plat in a.platforms:
            d = timing_dr(plat, hz)
            if TAG:
                print(f"{plat:10s} delay {d['delay_min_s']*1e3:.3f} ms + Exp(mean "
                      f"{d['delay_exp_s'][0]*1e3:.3f}-{d['delay_exp_s'][1]*1e3:.3f} ms), "
                      f"sample period 10 ms + Exp(mean {d['period_exp_s'][0]*1e3:.2f}-"
                      f"{d['period_exp_s'][1]*1e3:.2f} ms) in 2 ms samples")
            else:
                print(f"{plat:10s} delay {d['delay_min_s']*1e3:.3f}-{d['delay_max_s']*1e3:.3f} ms, "
                  f"delay jitter +-{d['delay_jitter_s']*1e3:.3f} ms, "
                  f"period jitter +-{100*d['dt_jitter_frac']:.2f} %")
            print(f"           python -m Training.train_sac_qat "
                  f"{' '.join(train_argv(plat, a.seeds[0], a, hz))}")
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

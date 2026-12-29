"""Timing-naive policies on every platform, with and without training running.

Each selected policy (Training/runs/B100v3_naive_s<seed>/selected.zip) runs on Linux
(cpu), bare metal and the PL with FROZEN weights: the learning rate is 0, so training
costs the same time but changes nothing. The learner trains during every other episode,
so one run gives both conditions with the same policy:

    episodes 1-2     left out (training needs rig data first)
    odd  episodes    training running  ("busy")
    even episodes    no training       ("idle")

On the board, in this folder:

    python platform_naive_study.py test        # one run: seed 0 on Linux (~4 min)
    python platform_naive_study.py rig         # all 30 runs (~2 h), skips finished ones
    python platform_naive_study.py check       # check and summarise, does not use the rig

    ... rig --seeds 0,1,2 --platforms cpu,pl   # a part of the study
    ... rig --dry-run                          # only show the commands

The platform order rotates per seed. Every run is checked when it ends, and the study
stops at the first problem. Ctrl-C ends the current run cleanly; start again to continue.
Bare metal needs the R5 firmware, loaded once per boot (Deploy/FPGA/rpu_firmware/README.md).
The FPGA is programmed automatically when the platform changes. STAY AT THE RIG: every run
starts moving the pendulum without asking.

Output: runs/B100v3_load/naive_on_<platform>_s<seed>. The copy of the simulation buffer
that finetune_async.py writes there is removed after a good run (the original stays in
Training/runs); --keep-buffer keeps it.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLATFORMS = ("cpu", "baremetal", "pl")
LABEL = {"cpu": "Linux", "baremetal": "Bare metal", "pl": "PL"}
GROUP = "B100v3_load"
KIND = "naive"              # "matched": platform_dr_study.py --load, each platform's own timing DR policy
HZ = 100
WARMUP = 2                  # episodes left out
EPISODES = WARMUP + 20      # 10 busy + 10 idle
# The PL's control rate is fixed in its bitstream; the default one is not 100 Hz.
PL_BITSTREAM = "Deploy/FPGA/FPGA_DEPLOYMENT_100HERTZ.xsa"


def source(platform: str, seed: int) -> Path:
    return HERE / "Training" / "runs" / f"B100v3_{'naive' if KIND == 'naive' else platform}_s{seed}"


def output(platform: str, seed: int) -> Path:
    """runs/ is not in git, so on the PC the results may lie one level up."""
    name = f"{KIND}_on_{platform}_s{seed}"
    run, copied = HERE / "runs" / GROUP / name, HERE / GROUP / name
    return copied if copied.exists() and not run.exists() else run


def jobs(seeds: list[int], platforms: list[str]) -> list[tuple[str, int]]:
    """Seed by seed; the first platform rotates, so none always runs on a warm rig."""
    out = []
    for seed in seeds:
        k = seed % len(platforms)
        out += [(p, seed) for p in platforms[k:] + platforms[:k]]
    return out


def command(platform: str, seed: int) -> list[str]:
    return [sys.executable, "finetune_async.py", f"Training/runs/{source(platform, seed).name}",
            "--inference", platform, "--checkpoint", "selected.zip",
            "--control-freq", str(HZ), "--learning-rate", "0",
            "--eval-every", "1", "--eval-learner", "alternate", "--keep-eval-samples",
            "--episodes", str(EPISODES), "--dt-jitter-frac", "0.0", "--reset-settle-s", "5",
            *(["--bitstream", PL_BITSTREAM] if platform == "pl" else []),
            "--run-name", f"{GROUP}/{output(platform, seed).name}"]


# ------------------------------------------------------------------ checks
def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def finished(run: Path) -> bool:
    return read_json(run / "run_summary.json").get("episodes", 0) >= EPISODES


def actor_weights(path: Path) -> dict:
    """Actor weights and biases. The activation observers do move in train mode, but the
    fixed-point (Q6.9) policy does not use them."""
    import torch
    with zipfile.ZipFile(path) as z:
        state = torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu")
    return {k: v for k, v in state.items()
            if k.startswith("actor.") and k.endswith((".weight", ".bias"))}


def learner_state(episode: int) -> str:
    """What the learner should do in this episode (numbered from 1)."""
    return "busy" if episode % 2 == 1 else "idle"


def check(platform: str, seed: int) -> list[str]:
    """Problems that make a run unusable; empty = good."""
    import torch
    run = output(platform, seed)
    if not finished(run):
        return [f"only {read_json(run / 'run_summary.json').get('episodes', 0)} "
                f"of {EPISODES} episodes"]
    bad = []
    before, after = actor_weights(source(platform, seed) / "selected.zip"), actor_weights(run / "last.zip")
    if not before or before.keys() != after.keys() or any(
            not torch.equal(before[k], after[k]) for k in before):
        bad.append("the weights of the policy changed")
    with open(run / "step_timing.csv", newline="") as f:
        seen: dict[int, set] = {}
        for r in csv.DictReader(f):
            seen.setdefault(int(r["episode"]), set()).add(r["learner"])
    wrong = [e for e in range(WARMUP + 1, EPISODES + 1) if seen.get(e) != {learner_state(e)}]
    if wrong:
        bad.append(f"training did not alternate as planned in episodes {wrong}")
    with open(run / "metrics.csv", newline="") as f:
        if any(r["mode"] != "eval" for r in csv.DictReader(f)):
            bad.append("some episodes had exploration noise")
    return bad


# ------------------------------------------------------------------ summary
def mean(v: list[float]) -> float:
    return sum(v) / len(v) if v else float("nan")


def number(x: str) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def stats(platform: str, seed: int) -> dict:
    """condition -> period jitter [ms], delay [ms], time upright [%], RMS [deg], effort."""
    run = output(platform, seed)
    with open(run / "metrics.csv", newline="") as f:
        episodes = [r for r in csv.DictReader(f) if int(r["episode"]) > WARMUP]
    with open(run / "step_timing.csv", newline="") as f:
        steps = [r for r in csv.DictReader(f) if int(r["episode"]) > WARMUP]
    out = {}
    for cond in ("idle", "busy"):
        ev = [r for r in episodes if learner_state(int(r["episode"])) == cond]
        st = [r for r in steps if learner_state(int(r["episode"])) == cond]
        period = [x for x in (number(r["period_ms"]) for r in st) if x is not None]
        m = mean(period)

        def col(name: str, rows=ev) -> float:
            return mean([x for x in (number(r[name]) for r in rows) if x is not None])
        out[cond] = (mean([(x - m) ** 2 for x in period]) ** 0.5, col("delay_ms", st),
                     100 * col("frac_upright"), col("theta_rms_deg"),
                     col("mean_abs_action_balanced"))
    return out


def summarise(todo: list[tuple[str, int]]) -> int:
    """Check every finished run and print the averages of the good ones."""
    good: dict[str, list[dict]] = {p: [] for p in PLATFORMS}
    n_bad = n_missing = 0
    for platform, seed in todo:
        run = output(platform, seed)
        if not run.exists():
            n_missing += 1
            continue
        bad = check(platform, seed)
        print(f"  {run.name:26s} {'OK' if not bad else 'PROBLEM: ' + '; '.join(bad)}")
        n_bad += bool(bad)
        if not bad:
            good[platform].append(stats(platform, seed))
    print(f"\n{sum(map(len, good.values()))} good, {n_bad} with problems, {n_missing} not run yet")
    if any(good.values()):
        print(f"\n{'platform':11s}{'training':10s}{'seeds':>6s}{'jitter ms':>11s}{'delay ms':>10s}"
              f"{'upright %':>11s}{'RMS deg':>9s}{'effort':>8s}")
        for p in PLATFORMS:
            for cond, name in (("idle", "no"), ("busy", "yes")) if good[p] else ():
                j, d, u, r, a = (mean(list(c)) for c in zip(*(s[cond] for s in good[p])))
                print(f"{LABEL[p]:11s}{name:10s}{len(good[p]):6d}{j:11.3f}{d:10.2f}"
                      f"{u:11.1f}{r:9.2f}{a:8.3f}")
    return 1 if n_bad else 0


# ------------------------------------------------------------------ rig
def run_job(cmd: list[str]) -> tuple[int, bool]:
    """(exit code, stopped by Ctrl-C). Always waits for the run to end by itself:
    subprocess.run would kill it after Ctrl-C, before it has released the motor."""
    proc = subprocess.Popen(cmd, cwd=HERE)
    stopped = False
    while True:
        try:
            return proc.wait(), stopped
        except KeyboardInterrupt:
            stopped = True
            print("\n[rig] stopping: waiting for the run to release the motor", flush=True)


def rig(todo: list[tuple[str, int]], a) -> int:
    missing = sorted({source(p, s).name for p, s in todo
                      if not (source(p, s) / "selected.zip").exists()})
    if missing:
        raise SystemExit(f"[rig] no selected.zip in Training/runs for: {', '.join(missing)}\n"
                         "Pull the policies first")
    if any(p == "pl" for p, _ in todo) and not (HERE / PL_BITSTREAM).exists():
        raise SystemExit(f"[rig] {PL_BITSTREAM} not found")
    for i, (platform, seed) in enumerate(todo, 1):
        run, cmd = output(platform, seed), command(platform, seed)
        tag = f"[rig {i}/{len(todo)}] {run.name}"
        if finished(run):
            print(f"{tag}: done, skipping")
            continue
        print(f"\n{tag}: python {' '.join(cmd[1:])}", flush=True)
        if a.dry_run:
            continue
        if run.exists():
            old = run.with_name(f"{run.name}_incomplete_{time.strftime('%Y%m%d_%H%M%S')}")
            run.rename(old)
            print(f"{tag}: unfinished run moved to {old.name}")
        code, stopped = run_job(cmd)
        if stopped and not finished(run):
            print(f"{tag}: stopped. Start the same command again to continue")
            return 130
        bad = ([f"finetune_async.py ended with code {code}"] if code else []) + check(platform, seed)
        if bad:
            print(f"\n{tag}: PROBLEM: {'; '.join(bad)}\nThe study stops here")
            return 1
        if not a.keep_buffer and (run / "replay_buffer").is_dir():
            shutil.rmtree(run / "replay_buffer")
        print(f"{tag}: OK")
        if stopped:
            return 130
    if a.dry_run:
        return 0
    print()
    return summarise(todo)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("test", "rig", "check"))
    p.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")],
                   default=list(range(10)))
    p.add_argument("--platforms", type=lambda s: s.split(","), default=list(PLATFORMS))
    p.add_argument("--dry-run", action="store_true", help="only show the commands")
    p.add_argument("--keep-buffer", action="store_true",
                   help="keep the copy of the simulation buffer in every run folder")
    a = p.parse_args(argv)
    if set(a.platforms) - set(PLATFORMS):
        p.error(f"--platforms: choose from {', '.join(PLATFORMS)}")
    todo = [("cpu", 0)] if a.stage == "test" else jobs(a.seeds, a.platforms)
    return summarise(todo) if a.stage == "check" else rig(todo, a)


if __name__ == "__main__":
    sys.exit(main())

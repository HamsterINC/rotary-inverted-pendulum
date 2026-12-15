"""disturbance_study.py - the rig runs of platform_dr_study.py again, with the
SAME sim models (selected.zip), settings and episode count, but with a
disturbance on the rig. Compare the result with the clean runs.

Run from reinforcement_learning/:

    python disturbance_study.py show                                 # print the runs, start nothing
    python disturbance_study.py rig --disturbance "magnet at ..., base inclined ... deg"
    python disturbance_study.py summary                              # either: clean vs disturbed

The disturbance is a fixed change to the rig that stays for the whole run:
a magnet attached to the arm and the base on an incline. Set it up before the
first run and leave it untouched; before every run the script says which
platform is next and waits for Enter, so you can check the magnet and the
incline are still exactly as described. Describe both precisely in
--disturbance (magnet position on the arm, distance, incline angle and
direction): the text is saved with every run, and the script refuses to mix
two different texts in one --group. A second setup gets its own --group.

rig:
    finetune_async.py on Training/runs/B50_<platform>_s<seed>/selected.zip,
    -> runs/<group>/<platform>_s<seed>_r<repeat>/
    The platform order rotates per seed and repeat, so slow rig drift does not
    favour one platform. Finished runs are skipped; a run with too few episodes
    (Ctrl-C, crash) is moved aside and done again. Extra arguments go to
    finetune_async.py.
    --fixed    no learning: the policy itself is tested, every episode is a
               deterministic eval. Uses its own group (<group>_fixed).
               Default is fine-tuning, like the earlier disturbance runs:
               can each platform adapt to the disturbance?
    After each learning run the real buffer is checked for pendulum angle
    jumps: a loose encoder (as on 11-14 Dec 2026) looks like a bad policy, and
    a magnet close to the pendulum's magnetic encoder could disturb it too.

summary:
    clean runs (--clean) and disturbed runs, per platform, over the first
    --compare-episodes episodes, so runs of different length compare fairly.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import signal
import subprocess
import sys
import time
from pathlib import Path

import platform_dr_study as study

HERE = Path(__file__).resolve().parent
GROUP = "B50_disturbance"
# run folders are written to runs/ on the board and sometimes moved afterwards
RUN_ROOTS = (HERE / "runs", HERE / "SIM_REAL")
EPISODES = 30                       # = the clean runs (platform_dr_study.FINETUNE_ARGS)
JUMP_RAD = 0.5                      # angle change not explained by the velocity, one tick


# --------------------------------------------------------------------------- helpers
def group_name(a) -> str:
    return a.group + ("_fixed" if a.fixed else "")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def finished(run: Path, episodes: int) -> bool:
    """finetune_async also writes run_summary.json after Ctrl-C: count episodes."""
    return read_json(run / "run_summary.json").get("episodes", 0) >= episodes


def run_plan(a) -> list[dict]:
    plan = []
    for rep in range(a.repeats):
        for seed in a.seeds:
            k = (seed + rep) % len(a.platforms)
            for plat in a.platforms[k:] + a.platforms[:k]:
                plan.append({"platform": plat, "seed": seed, "repeat": rep,
                             "name": f"{plat}_s{seed}_r{rep}",
                             "source": f"Training/runs/{study.run_name(plat, seed)}"})
    return plan


def finetune_cmd(m: dict, a, extra: list[str]) -> list[str]:
    # study.FINETUNE_ARGS first: argparse keeps the last value of a repeated flag
    return [sys.executable, "finetune_async.py", m["source"],
            "--inference", m["platform"], "--checkpoint", "selected.zip",
            "--control-freq", f"{study.CONTROL_FREQ:g}", *study.FINETUNE_ARGS,
            *extra, "--episodes", str(a.episodes), *(["--no-learn"] if a.fixed else []),
            "--run-name", f"{group_name(a)}/{m['name']}"]


def run_child(cmd: list[str]) -> tuple[int, bool]:
    """Run cmd; on Ctrl-C wait for it to disengage the motor and save, instead of
    killing it. Returns (exit code, interrupted)."""
    hit = []
    proc = subprocess.Popen(cmd, cwd=HERE)
    old = signal.signal(signal.SIGINT, lambda *_: hit.append(1))
    try:
        return proc.wait(), bool(hit)
    finally:
        signal.signal(signal.SIGINT, old)


def angle_jumps(run: Path):
    """(jumps, ticks): pendulum angle changes that the measured velocity cannot
    explain (an external force moves both, so it does not count). None without a buffer."""
    import numpy as np
    buf = run / "real_buffer"
    if not (buf / "observations.npy").exists():
        return None
    o = np.load(buf / "observations.npy")
    n = np.load(buf / "next_observations.npy")
    o, n = o.reshape(-1, o.shape[-1])[:, -6:], n.reshape(-1, n.shape[-1])[:, -6:]
    if len(o) == 0:
        return 0, 0
    if len(o) > 1 and len(o) % 2 == 0 and np.allclose(o[0::2, [0, 1, 3, 4]],
                                                      -o[1::2, [0, 1, 3, 4]], atol=1e-4):
        o, n = o[::2], n[::2]           # mirror augmentation stores every sample twice
    dt = 1.0 / study.CONTROL_FREQ
    d = np.arctan2(n[:, 1], n[:, 2]) - np.arctan2(o[:, 1], o[:, 2])
    e = d - dt * 0.5 * (o[:, 4] + n[:, 4])
    e = (e + np.pi) % (2 * np.pi) - np.pi
    return int((np.abs(e) > JUMP_RAD).sum()), len(o)


# --------------------------------------------------------------------------- rig
def stage_rig(a, extra: list[str]) -> int:
    plan = run_plan(a)
    missing = [m["source"] for m in plan if not (HERE / m["source"] / "selected.zip").exists()]
    if missing:
        raise SystemExit("no selected.zip in: " + ", ".join(sorted(set(missing)))
                         + "\n(run platform_dr_study.py select on the PC, then pull)")
    root = HERE / "runs" / group_name(a)
    for f in sorted(root.glob("*/disturbance.json")):
        other = read_json(f).get("disturbance")
        if other != a.disturbance:
            raise SystemExit(f"{root.name} already holds runs with disturbance '{other}'.\n"
                             "Use the same text, or another --group for a new disturbance.")

    failed = []
    for i, m in enumerate(plan):
        out, tag = root / m["name"], f"[{i + 1}/{len(plan)}] {m['name']}"
        if finished(out, a.episodes):
            print(f"{tag}: done, skipping")
            continue
        if out.exists():
            stale = out.with_name(f"{m['name']}_incomplete_{time.strftime('%Y%m%d_%H%M%S')}")
            print(f"{tag}: unfinished folder moved to {stale.name}")
            out.rename(stale)
        print(f"\n{tag}: next platform is {m['platform'].upper()}, "
              f"{a.episodes} episodes, {'fixed policy' if a.fixed else 'fine-tuning'}")
        print(f"    disturbance: {a.disturbance}")
        try:
            input("    Magnet and incline as described? Enter = start, Ctrl-C = stop here ")
        except (KeyboardInterrupt, EOFError):
            print("\nStopped. Run the same command again to continue.")
            return 1
        cmd = finetune_cmd(m, a, extra)
        out.mkdir(parents=True)
        (out / "disturbance.json").write_text(json.dumps({
            "disturbance": a.disturbance, "fixed_policy": a.fixed, **m,
            "selected_md5": hashlib.md5(
                (HERE / m["source"] / "selected.zip").read_bytes()).hexdigest(),
            "command": cmd[1:], "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
        print(f"    {' '.join(cmd[1:])}", flush=True)
        code, interrupted = run_child(cmd)
        jumps = angle_jumps(out)
        if jumps and jumps[0]:
            print(f"\n    WARNING: {jumps[0]} pendulum angle jumps in {jumps[1]} samples. "
                  "Check the encoder cable and magnet before trusting this run.")
        if interrupted:
            print("\nStopped. Run the same command again to continue.")
            return 1
        if code != 0 or not finished(out, a.episodes):
            print(f"{tag}: FAILED or too few episodes (run the same command to retry)")
            failed.append(m["name"])
    print(f"\nFailed: {', '.join(failed)}" if failed else
          "\nAll runs done. Next: python disturbance_study.py summary"
          + (" --fixed" if a.fixed else ""))
    return 1 if failed else 0


# --------------------------------------------------------------------------- summary
def find_group(name: str):
    for p in (Path(name), HERE / name, *(r / name for r in RUN_ROOTS)):
        if p.is_dir():
            return p
    return None


def num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def run_stats(run: Path, n_eps: int, evals_only: bool):
    with open(run / "metrics.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) < n_eps:
        return None
    rows = rows[:n_eps]
    if evals_only:
        rows = [r for r in rows if r["mode"] == "eval"]
    up = [num(r["frac_upright"]) for r in rows]
    k = min(5, len(up))
    return {"upright": 100 * sum(up) / len(up),
            "held": 100 * sum(r["balanced"] == "1" and r["dropped"] == "0"
                              for r in rows) / len(rows),
            "return": sum(num(r["return"]) for r in rows) / len(rows),
            "worst5": 100 * min(sum(up[i:i + k]) / k for i in range(len(up) - k + 1))}


def mean_std(v: list[float]) -> tuple[float, float]:
    m = sum(v) / len(v)
    return m, (math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1
               else float("nan"))


def stage_summary(a) -> int:
    dist, clean = find_group(group_name(a)), find_group(a.clean)
    if dist is None:
        raise SystemExit(f"no disturbed runs: {group_name(a)} is not in runs/ or SIM_REAL/")
    if clean is None:
        print(f"note: no clean runs found ({a.clean}); showing the disturbed runs only")
    n = a.compare_episodes or a.episodes
    texts = {read_json(f).get("disturbance") for f in dist.glob("*/disturbance.json")}
    print(f"Disturbance: {'; '.join(sorted(t for t in texts if t)) or '(not recorded)'}")
    # A clean run learns and explores; only its evals compare with a fixed policy.
    kind = "eval episodes only for the clean runs" if a.fixed else "train + eval"
    print(f"First {n} episodes of every run ({kind}), mean +- std over runs\n")
    print(f"  {'platform':10s} {'condition':10s} {'runs':>4s} {'upright %':>14s} "
          f"{'held %':>14s} {'worst 5 eps %':>14s} {'return':>14s}")
    rows = []
    for plat in study.PLATFORMS:
        for cond, folder in (("clean", clean), ("disturbed", dist)):
            stats = []
            for run in sorted(folder.glob(f"{plat}_s*")) if folder else []:
                if "_incomplete_" in run.name or not (run / "metrics.csv").exists():
                    continue
                s = run_stats(run, n, evals_only=a.fixed and cond == "clean")
                if s is None:
                    print(f"  ({cond} {run.name}: fewer than {n} episodes, left out)")
                    continue
                j = angle_jumps(run)
                if j and j[0]:
                    print(f"  WARNING {cond} {run.name}: {j[0]} pendulum angle jumps "
                          "(encoder fault?)")
                stats.append(s)
                rows.append({"platform": plat, "condition": cond, "run": run.name,
                             "episodes": n, **s, "angle_jumps": j[0] if j else ""})
            if stats:
                cells = []
                for key, spec in (("upright", ".1f"), ("held", ".1f"),
                                  ("worst5", ".1f"), ("return", ".0f")):
                    m, sd = mean_std([s[key] for s in stats])
                    cells.append(format(m, spec) + ("" if math.isnan(sd)
                                                    else " +- " + format(sd, spec)))
                print(f"  {plat:10s} {cond:10s} {len(stats):4d} "
                      + " ".join(f"{c:>14s}" for c in cells))
    if a.out and rows:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\ntable -> {a.out}")
    print("\nheld = caught and never dropped again; worst 5 eps = lowest mean upright "
          "over 5 episodes in a row")
    return 0


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("stage", choices=("show", "rig", "summary"))
    p.add_argument("--disturbance", default=None,
                   help="[rig] the setup, in enough detail to repeat it: magnet "
                        "position and distance, incline angle and direction")
    p.add_argument("--fixed", action="store_true", help="no learning: test the policy as it is")
    p.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=[0])
    p.add_argument("--platforms", type=lambda s: s.split(","), default=list(study.PLATFORMS))
    p.add_argument("--repeats", type=int, default=1, help="runs per model")
    p.add_argument("--episodes", type=int, default=EPISODES)
    p.add_argument("--group", default=GROUP, help="output folder under runs/")
    p.add_argument("--clean", default=study.RIG_GROUP,
                   help="[summary] undisturbed runs: folder, or group in runs/ or SIM_REAL/")
    p.add_argument("--compare-episodes", type=int, default=None,
                   help="[summary] episodes used per run (default: --episodes)")
    p.add_argument("--out", type=Path, default=None, help="[summary] also write a CSV")
    a, extra = p.parse_known_args(argv)
    bad = [x for x in a.platforms if x not in study.PLATFORMS]
    if bad:
        p.error(f"unknown platform(s) {bad}; choose from {study.PLATFORMS}")
    if extra and a.stage == "summary":
        p.error(f"unrecognised arguments {extra}")
    if a.stage == "rig" and not (a.disturbance or "").strip():
        p.error('rig needs --disturbance "magnet position, incline angle and direction"')
    if a.stage == "show":
        for m in run_plan(a):
            print(f"{m['name']}: python {' '.join(finetune_cmd(m, a, extra)[1:])}")
        return 0
    return stage_rig(a, extra) if a.stage == "rig" else stage_summary(a)


if __name__ == "__main__":
    raise SystemExit(main())

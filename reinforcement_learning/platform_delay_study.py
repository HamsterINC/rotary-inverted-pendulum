"""Delay without jitter: the timing-naive policies in the PL with a constant extra delay.

Linux and bare metal act later than the PL and also vary in time. Here the PL holds every
action for a fixed time, so only the delay changes: the period stays 10 ms, without jitter.
The delay is the average that the platform had in the same kind of episode (mean of the 10
timing-naive runs in B100v3_load):

    total delay (extra)     with training       without training
                            (odd episodes)      (even episodes)
    pl                      0.17 ms (0)         0.17 ms (0)
    pl_as_baremetal         1.93 ms (1.76)      1.81 ms (1.64)
    pl_as_linux             4.73 ms (4.56)      2.72 ms (2.55)

Everything else is the test of platform_naive_study.py: frozen weights, 22 episodes per
run, training running in every other episode, first 2 episodes left out.

On the board, in this folder:

    python platform_delay_study.py test        # one run: seed 0 with the Linux delays (~4 min)
    python platform_delay_study.py rig         # all 30 runs (~2 h), skips finished ones
    python platform_delay_study.py check       # check and summarise, does not use the rig

    ... rig --conditions pl,pl_as_linux        # only a part (~80 min)
    ... rig --seeds 0,1,2                      # a part of the policies
    ... rig --dry-run                          # only show the commands

Longer delays: how much delay do the policies tolerate? One run per policy with extra
delays of 5, 10 and 20 ms, 10 episodes each, changing every episode. The learner trains in
all of them (this does not affect the timing of the PL). The order differs per seed.

    python platform_delay_study.py sweep --seeds 0      # first run (~6 min)
    python platform_delay_study.py sweep                # all 10 runs (~1 h), skips finished ones
    python platform_delay_study.py sweep-check          # check and summarise

This needs FPGA_DEPLOYMENT_100HERTZ_DELAY_QUEUE.xsa: with 10 ms or more, an action is still
waiting when the next one is ready. Output: runs/B100v3_delay_sweep/naive_on_pl_sweep_s<seed>

The order of the conditions rotates per seed. Every run is checked when it ends, including
the measured delay and period. Ctrl-C ends the current run cleanly; start again to
continue. No R5 firmware needed. STAY AT THE RIG: every run starts moving the pendulum
without asking.

Output: runs/B100v3_delay/naive_on_<condition>_s<seed>
"""
from __future__ import annotations

import argparse
import csv
import itertools
import sys

import platform_naive_study as load

BASE_MS = 0.17                                   # the PL's own delay
# extra delay per episode kind of platform_naive_study.learner_state
EXTRA_MS = {"pl": {"busy": 0.0, "idle": 0.0},
            "pl_as_baremetal": {"busy": 1.76, "idle": 1.64},
            "pl_as_linux": {"busy": 4.56, "idle": 2.55}}
BITSTREAM = "Deploy/FPGA/FPGA_DEPLOYMENT_100HERTZ_DELAY.xsa"

load.GROUP = "B100v3_delay"
load.PLATFORMS = tuple(EXTRA_MS)
load.LABEL = {"pl": "PL", "pl_as_baremetal": "PL as BM", "pl_as_linux": "PL as Lin"}
load.PL_BITSTREAM = BITSTREAM
_command, _check = load.command, load.check


def command(condition: str, seed: int) -> list[str]:
    """The normal PL command; every condition uses the same bitstream."""
    cmd = _command("pl", seed)
    cmd[cmd.index("--run-name") + 1] = f"{load.GROUP}/{load.output(condition, seed).name}"
    extra = EXTRA_MS[condition]
    return cmd + ["--extra-delay-ms", str(extra["busy"]), "--extra-delay-idle-ms", str(extra["idle"])]


def check(condition: str, seed: int) -> list[str]:
    """The usual checks, plus: was the delay right and the period constant?"""
    bad = _check(condition, seed)
    run = load.output(condition, seed)
    if not (run / "step_timing.csv").exists():
        return bad
    with open(run / "step_timing.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    period = [x for x in (load.number(r["period_ms"]) for r in rows) if x is not None]
    for state, extra in EXTRA_MS[condition].items():
        delay = [x for x in (load.number(r["delay_ms"]) for r in rows
                             if load.learner_state(int(r["episode"])) == state) if x is not None]
        want = BASE_MS + extra
        if not delay or max(abs(x - want) for x in delay) > 0.02:
            bad.append(f"measured delay {min(delay, default=0):.3f} to {max(delay, default=0):.3f} "
                       f"ms in {state} episodes, expected {want:.2f}")
    if not period or max(abs(x - 1000 / load.HZ) for x in period) > 0.001:
        bad.append(f"period {min(period, default=0):.3f} to {max(period, default=0):.3f} ms, "
                   f"expected {1000 / load.HZ:.3f}")
    return bad


load.command, load.check = command, check


# ------------------------------------------------------------------ longer delays
SWEEP_MS = (5.0, 10.0, 20.0)
SWEEP_EPISODES = 10                              # per delay


def sweep_order(seed: int) -> tuple[float, ...]:
    """Extra delay of episodes 1, 2 and 3; the later episodes repeat this. (The first run,
    seed 0, started one place further: 20, 5, 10. The checks use the measured delay.)"""
    orders = list(itertools.permutations(SWEEP_MS))
    return orders[seed % len(orders)]


def sweep_command(condition: str, seed: int) -> list[str]:
    cmd = _command("pl", seed)
    cmd[cmd.index("--run-name") + 1] = f"{load.GROUP}/{load.output(condition, seed).name}"
    cmd[cmd.index("--eval-learner") + 1] = "train"
    return cmd + ["--extra-delay-cycle-ms", ",".join(f"{x:g}" for x in sweep_order(seed))]


def sweep_delays(run) -> dict[int, float | None]:
    """episode -> its extra delay as measured, or None if it is not one of SWEEP_MS in every step."""
    steps: dict[int, list] = {}
    with open(run / "step_timing.csv", newline="") as f:
        for r in csv.DictReader(f):
            steps.setdefault(int(r["episode"]), []).append(load.number(r["delay_ms"]))
    return {e: next((ms for ms in SWEEP_MS if all(d is not None and abs(d - BASE_MS - ms) <= 0.02
                                                 for d in v)), None) for e, v in steps.items()}


def sweep_check(condition: str, seed: int) -> list[str]:
    """Unchanged weights, no exploration, the right number of episodes per delay, constant delay and period."""
    import torch
    run = load.output(condition, seed)
    if not load.finished(run):
        return [f"not all {load.EPISODES} episodes were run"]
    bad = []
    before = load.actor_weights(load.source("pl", seed) / "selected.zip")
    after = load.actor_weights(run / "last.zip")
    if not before or before.keys() != after.keys() or any(
            not torch.equal(before[k], after[k]) for k in before):
        bad.append("the weights of the policy changed")
    with open(run / "metrics.csv", newline="") as f:
        if any(r["mode"] != "eval" for r in csv.DictReader(f)):
            bad.append("some episodes had exploration noise")
    delays = sweep_delays(run)
    wrong = [e for e in range(1, load.EPISODES + 1) if delays.get(e) is None]
    count = {ms: list(delays.values()).count(ms) for ms in SWEEP_MS}
    if wrong:
        bad.append(f"wrong or no delay in episodes {wrong}")
    elif set(count.values()) != {SWEEP_EPISODES}:
        bad.append(f"episodes per extra delay [ms]: {count}, expected {SWEEP_EPISODES} each")
    with open(run / "step_timing.csv", newline="") as f:
        period = [p for p in (load.number(r["period_ms"]) for r in csv.DictReader(f)) if p is not None]
    if not period or max(abs(x - 1000 / load.HZ) for x in period) > 0.001:
        bad.append("the period was not constant")
    return bad


def sweep_summary(todo: list[tuple[str, int]]) -> int:
    rows: dict[float, list] = {x: [] for x in SWEEP_MS}
    n_bad = 0
    for condition, seed in todo:
        run = load.output(condition, seed)
        if not run.exists():
            continue
        bad = sweep_check(condition, seed)
        print(f"  {run.name:26s} {'OK' if not bad else 'PROBLEM: ' + '; '.join(bad)}")
        n_bad += bool(bad)
        if bad:
            continue
        delays = sweep_delays(run)
        with open(run / "metrics.csv", newline="") as f:
            for r in csv.DictReader(f):
                rows[delays[int(r["episode"])]].append(r)
    if any(rows.values()):
        print(f"\n{'extra ms':>9s}{'episodes':>10s}{'balanced %':>12s}{'upright %':>11s}"
              f"{'RMS deg':>9s}{'effort':>8s}")
    for ms, rs in rows.items():
        def col(name: str) -> float:        # RMS and effort: balanced episodes only
            v = [load.number(r[name]) for r in rs]
            return load.mean([x for x in v if x is not None and x == x])
        if rs:
            print(f"{ms:9g}{len(rs):10d}{100 * load.mean([r['balanced'] == '1' for r in rs]):12.0f}"
                  f"{100 * col('frac_upright'):11.1f}{col('theta_rms_deg'):9.2f}"
                  f"{col('mean_abs_action_balanced'):8.3f}")
    return 1 if n_bad else 0


def sweep(a) -> int:
    load.GROUP = "B100v3_delay_sweep"
    load.EPISODES = len(SWEEP_MS) * SWEEP_EPISODES
    load.PL_BITSTREAM = "Deploy/FPGA/FPGA_DEPLOYMENT_100HERTZ_DELAY_QUEUE.xsa"
    load.command, load.check, load.summarise = sweep_command, sweep_check, sweep_summary
    todo = [("pl_sweep", s) for s in a.seeds]
    if a.stage == "sweep-check":
        return sweep_summary(todo)
    if not (load.HERE / load.PL_BITSTREAM).exists():
        raise SystemExit(f"[rig] {load.PL_BITSTREAM} not found")
    return load.rig(todo, a)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("test", "rig", "check", "sweep", "sweep-check"))
    p.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")],
                   default=list(range(10)))
    p.add_argument("--conditions", type=lambda s: s.split(","), default=list(EXTRA_MS))
    p.add_argument("--dry-run", action="store_true", help="only show the commands")
    p.add_argument("--keep-buffer", action="store_true",
                   help="keep the copy of the simulation buffer in every run folder")
    a = p.parse_args(argv)
    if a.stage.startswith("sweep"):
        return sweep(a)
    if set(a.conditions) - set(EXTRA_MS):
        p.error(f"--conditions: choose from {', '.join(EXTRA_MS)}")
    todo = ([("pl_as_linux", 0)] if a.stage == "test" else load.jobs(a.seeds, a.conditions))
    if a.stage == "check":
        return load.summarise(todo)
    if not (load.HERE / BITSTREAM).exists():
        raise SystemExit(f"[rig] {BITSTREAM} not found")
    return load.rig(todo, a)


if __name__ == "__main__":
    sys.exit(main())

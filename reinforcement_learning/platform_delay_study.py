"""Delay without jitter: the timing-naive policies in the PL with a constant extra delay.

Linux and bare metal act later than the PL and also vary in time. Here the PL holds every
action for a fixed time, so only the delay changes: the period stays 10 ms, without jitter.

    condition        extra delay   total delay   same average delay as
    pl                  0 ms         0.17 ms     (the normal PL)
    pl_bm_delay         1.76 ms      1.93 ms     bare metal with training running
    pl_linux_delay      4.56 ms      4.73 ms     Linux with training running

Everything else is the test of platform_naive_study.py: frozen weights, 22 episodes per
run, training running in every other episode, first 2 episodes left out.

On the board, in this folder:

    python platform_delay_study.py test        # one run: seed 0 with the Linux delay (~4 min)
    python platform_delay_study.py rig         # all 30 runs (~2 h), skips finished ones
    python platform_delay_study.py check       # check and summarise, does not use the rig

    ... rig --conditions pl,pl_linux_delay     # only a part (~80 min)
    ... rig --seeds 0,1,2                      # a part of the policies
    ... rig --dry-run                          # only show the commands

The order of the conditions rotates per seed. Every run is checked when it ends, including
the measured delay and period. Ctrl-C ends the current run cleanly; start again to
continue. No R5 firmware needed. STAY AT THE RIG: every run starts moving the pendulum
without asking.

Output: runs/B100v3_delay/naive_on_<condition>_s<seed>
"""
from __future__ import annotations

import argparse
import csv
import sys

import platform_naive_study as load

BASE_MS = 0.17                                   # the PL's own delay
EXTRA_MS = {"pl": 0.0, "pl_bm_delay": 1.76, "pl_linux_delay": 4.56}
BITSTREAM = "Deploy/FPGA/FPGA_DEPLOYMENT_100HERTZ_DELAY.xsa"

load.GROUP = "B100v3_delay"
load.PLATFORMS = tuple(EXTRA_MS)
load.LABEL = {"pl": "PL", "pl_bm_delay": "PL +1.76", "pl_linux_delay": "PL +4.56"}
load.PL_BITSTREAM = BITSTREAM
_command, _check = load.command, load.check


def command(condition: str, seed: int) -> list[str]:
    """The normal PL command; every condition uses the same bitstream."""
    cmd = _command("pl", seed)
    cmd[cmd.index("--run-name") + 1] = f"{load.GROUP}/{load.output(condition, seed).name}"
    return cmd + ["--extra-delay-ms", str(EXTRA_MS[condition])]


def check(condition: str, seed: int) -> list[str]:
    """The usual checks, plus: was the delay right and the period constant?"""
    bad = _check(condition, seed)
    run = load.output(condition, seed)
    if not (run / "step_timing.csv").exists():
        return bad
    set_ms = load.read_json(run / "source.json").get("extra_delay_ms")
    if set_ms != EXTRA_MS[condition]:
        bad.append(f"extra delay was set to {set_ms} ms")
    with open(run / "step_timing.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    delay = [x for x in (load.number(r["delay_ms"]) for r in rows) if x is not None]
    period = [x for x in (load.number(r["period_ms"]) for r in rows) if x is not None]
    want = BASE_MS + EXTRA_MS[condition]
    if not delay or max(abs(x - want) for x in delay) > 0.02:
        bad.append(f"measured delay {min(delay, default=0):.3f} to {max(delay, default=0):.3f} ms, "
                   f"expected {want:.2f}")
    if not period or max(abs(x - 1000 / load.HZ) for x in period) > 0.001:
        bad.append(f"period {min(period, default=0):.3f} to {max(period, default=0):.3f} ms, "
                   f"expected {1000 / load.HZ:.3f}")
    return bad


load.command, load.check = command, check


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("test", "rig", "check"))
    p.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")],
                   default=list(range(10)))
    p.add_argument("--conditions", type=lambda s: s.split(","), default=list(EXTRA_MS))
    p.add_argument("--dry-run", action="store_true", help="only show the commands")
    p.add_argument("--keep-buffer", action="store_true",
                   help="keep the copy of the simulation buffer in every run folder")
    a = p.parse_args(argv)
    if set(a.conditions) - set(EXTRA_MS):
        p.error(f"--conditions: choose from {', '.join(EXTRA_MS)}")
    todo = ([("pl_linux_delay", 0)] if a.stage == "test" else load.jobs(a.seeds, a.conditions))
    if a.stage == "check":
        return load.summarise(todo)
    if not (load.HERE / BITSTREAM).exists():
        raise SystemExit(f"[rig] {BITSTREAM} not found")
    return load.rig(todo, a)


if __name__ == "__main__":
    sys.exit(main())

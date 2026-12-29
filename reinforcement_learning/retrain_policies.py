"""retrain_policies.py - reproduce the simulation training of the paper's policies.

Run on the PC, from reinforcement_learning/, in an environment with MuJoCo,
PyTorch and Stable-Baselines3:

    python retrain_policies.py --check            # recompute the timing ranges, train nothing
    python retrain_policies.py --pilot            # seed 0 of naive and Linux timing DR (try these first)
    python retrain_policies.py                    # all 9 policies; finished ones are skipped

What it trains (100 Hz, Q6.9 quantisation-aware SAC, 100 000 steps, seeds 0-2):

    B100v3_cpu_s<seed>         timing DR with the measured Linux timing
    B100v3_baremetal_s<seed>   timing DR with the measured bare-metal timing
    B100v3_naive_s<seed>       timing-naive: no delay, no jitter; runs on all platforms

There is no PL timing-DR policy: the PL has a constant delay and no jitter.
Everything except the timing is identical. After training, every checkpoint is
scored over 50 simulated episodes and the best one becomes selected.zip. The
work itself is done by platform_dr_study.py; this script fixes the settings,
their order and the bookkeeping.

Timing DR (platform_dr_study.TIMING_100HZ, applied in Simulation/pendulum_env.py):

    delay          d_min + Exp(m_d)                       new sample every step
    sample period  10 ms + 2 ms * floor(Exp(m_p) / 2 ms)  new sample every step
    m_d, m_p       uniform in the measured range          once per episode

  per-episode level plus per-step variation   Sandha et al., CoRL 2020 (PMLR 155, 2021)
  exponential, scale drawn per episode        OpenAI et al., arXiv:1808.00177, 2018
  ranges set from measurements                Tan et al., RSS 2018, arXiv:1804.10332

--check recomputes those ranges from the logged rig runs (step_timing.csv).

Every run writes B100v3_study/training_record_<time>.json: commands, git commit,
SHA-256 of the code and of the resulting policies, package versions, durations.
It refuses to add policies to a study that was trained with different code.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import platform as host
import subprocess
import sys
import time
from pathlib import Path

import platform_dr_study as study

HERE = Path(__file__).resolve().parent
HZ = 100
# Everything that determines the trained weights.
SOURCES = ("platform_dr_study.py", "Simulation/pendulum_env.py",
           "Simulation/pendulum_geometry.py", "Training/train_sac.py",
           "Training/train_sac_qat.py", "Training/qat.py", "Training/reward.py",
           "Training/symmetry.py", "sysid_params.json")
# Rig runs of the naive policies at 100 Hz: (folder, episode modes).
TIMING_RUNS = (("B100_naive/naive_on_{p}_s{s}", ("eval",)),
               ("B100_pivot_naive/{p}_s{s}_r0", ("eval", "train")))
SAMPLE_MS = 1000.0 * 0.002


# ----------------------------------------------------------------- timing ranges
def measured_ranges(plat: str) -> dict:
    """The ranges of TIMING_100HZ, from the logs, in ms."""
    import numpy as np
    idle_p1, means, scales = [], [], []
    for folder, modes in TIMING_RUNS:
        for mode in modes:
            pooled = []
            for seed in (0, 1, 2):
                episodes: dict = {}
                with open(HERE / folder.format(p=plat, s=seed) / "step_timing.csv") as f:
                    for r in csv.DictReader(f):
                        if r["mode"] == mode:
                            episodes.setdefault(r["episode"], []).append(
                                (int(r["step"]), float(r["period_ms"]), float(r["delay_ms"])))
                for rows in episodes.values():
                    step, period, delay = np.array(rows).T
                    # sample -> sample = (action -> action) - change in delay
                    sample = (period[1:] - np.diff(delay))[np.diff(step) == 1]
                    sample = sample[np.isfinite(sample) & (sample > 9.0)]
                    extra = np.maximum((sample - 1000.0 / HZ) / SAMPLE_MS, 0).round().mean()
                    # mean of the exponential whose floor has this mean
                    scales.append(SAMPLE_MS / math.log(1 + 1 / extra) if extra > 0 else 0.0)
                    delay = delay[np.isfinite(delay)]
                    means.append(delay.mean())
                    pooled.append(delay)
            if mode == "eval":
                idle_p1.append(np.percentile(np.concatenate(pooled), 1))
    d_min = float(min(idle_p1))
    return {"delay_min": d_min, "delay_exp": (float(min(means)) - d_min, float(max(means)) - d_min),
            "period_exp": (float(min(scales)), float(max(scales)))}


def check_ranges() -> bool:
    """Compare the logs with the ranges used in training (tolerance 0.02 ms)."""
    ok = True
    print("timing ranges, ms          delay_min   delay mean extra   period extra scale")
    for plat in ("pl", "baremetal", "cpu"):
        used, got = study.TIMING_100HZ[plat], measured_ranges(plat)
        u = [1e3 * x for x in (used["delay_min_s"], *used["delay_exp_s"], *used["period_exp_s"])]
        g = [got["delay_min"], *got["delay_exp"], *got["period_exp"]]
        same = all(abs(x - y) <= 0.02 for x, y in zip(u, g))
        ok &= same
        for name, v in (("measured", [abs(round(x, 6)) for x in g]), ("used", u)):
            print(f"  {plat:9s} {name:9s}      {v[0]:6.3f}     {v[1]:5.3f} - {v[2]:5.3f}"
                  f"      {v[3]:5.3f} - {v[4]:5.3f}")
        if not same:
            print(f"  {plat}: DIFFERENT")
    return ok


# ------------------------------------------------------------------------ record
def sha256(path: Path, text: bool = False) -> str:
    data = path.read_bytes()
    return hashlib.sha256(data.replace(b"\r\n", b"\n") if text else data).hexdigest()


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def package_versions() -> dict:
    out = {"python": host.python_version()}
    for name in ("numpy", "torch", "stable-baselines3", "gymnasium", "mujoco"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def refuse_mixed_code(folder: Path, sources: dict) -> None:
    for f in sorted(folder.glob("training_record_*.json")):
        old = json.loads(f.read_text())["source_sha256"]
        changed = [k for k in sources if old.get(k) != sources[k]]
        if changed:
            raise SystemExit(f"{', '.join(changed)} changed since {f.name}. Policies of one "
                             "study must share the same code: use a new --tag.")


# -------------------------------------------------------------------------- main
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="v3", help="study name in every folder (default v3)")
    p.add_argument("--check", action="store_true", help="only check the timing ranges")
    p.add_argument("--pilot", action="store_true", help="seed 0 of naive and Linux timing DR only")
    p.add_argument("--smoke", action="store_true",
                   help="test this script: 1500 steps, seed 0, tag 'smoke'; useless policies")
    p.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    a = p.parse_args()

    if not check_ranges():
        raise SystemExit("the ranges in platform_dr_study.TIMING_100HZ do not match the logs")
    if a.check:
        return 0

    tag = "smoke" if a.smoke else a.tag
    study.TAG = tag
    one_seed = a.pilot or a.smoke
    seeds, platforms = ([0], ["cpu"]) if one_seed else ([0, 1, 2], ["cpu", "baremetal"])
    common = ["all", "--tag", tag, "--rates", str(HZ), "--seeds", ",".join(map(str, seeds)),
              "--platforms", ",".join(platforms), "--workers", "3"]   # workers: memory only
    if a.smoke:
        common += ["--total-steps", "1500", "--checkpoint-freq", "1000",
                   "--select-episodes", "2"]
    # Timing DR first: the naive selection also scores it for comparison.
    commands = [common, [*common, "--naive"]]
    for c in commands:
        print("python platform_dr_study.py", " ".join(c))
    if a.dry_run:
        return 0

    sources = {name: sha256(HERE / name, text=True) for name in SOURCES}
    folder = HERE / f"{study.prefix(HZ)}_study"
    folder.mkdir(exist_ok=True)
    refuse_mixed_code(folder, sources)
    dirty = [x for x in SOURCES + (Path(__file__).name,) if git("status", "--porcelain", "--", x)]
    if dirty:
        print("NOTE: not committed, so the git commit alone does not identify this code: "
              + ", ".join(dirty))

    record = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S"), "status": "running", "tag": tag,
        "commands": ["python platform_dr_study.py " + " ".join(c) for c in commands],
        "git_commit": git("rev-parse", "HEAD"), "uncommitted_sources": dirty,
        "source_sha256": sources, "packages": package_versions(),
        "timing_dr": {q: study.timing_dr(q, HZ) for q in (*platforms, study.NAIVE)},
        "stages": [], "policies": {},
    }
    out = folder / f"training_record_{time.strftime('%Y%m%d_%H%M%S')}.json"

    def save() -> None:
        out.write_text(json.dumps(record, indent=2))

    save()
    try:
        for c in commands:
            t0 = time.time()
            subprocess.run([sys.executable, "platform_dr_study.py", *c], cwd=HERE, check=True)
            record["stages"].append({"command": " ".join(c), "minutes": round((time.time() - t0) / 60, 1)})
            save()
        for q in (*platforms, study.NAIVE):
            for seed in seeds:
                name = study.run_name(q, seed, HZ)
                record["policies"][name] = sha256(study.TRAIN_RUNS / name / "selected.zip")
        record["status"] = "finished"
    except BaseException:
        record["status"] = "stopped early; run the same command again to continue"
        raise
    finally:
        record["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
        save()
        print(f"record: {out.relative_to(HERE)} ({record['status']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

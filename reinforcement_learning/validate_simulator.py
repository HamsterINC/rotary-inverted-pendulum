"""validate_simulator.py - replay logged rig actions in the simulator: errors and figure.

    python validate_simulator.py [--out FIGURE.pdf]
    python validate_simulator.py RUN_FOLDER... --out FIGURE.pdf    # new PL runs

Give new runs without weight or magnet: the simulator does not contain them. If the
motor response is not refitted, new runs are an independent test. Only PL runs, as
the replay uses the constant PL delay.

Default data: the fine-tuning runs in the PL without any disturbance (B100_rig/pl_s0-2).
The motor response
range comes from the same runs (fit_motor_response.py), as one number pair per run;
this replay checks the simulator as a whole. Every episode that starts at rest with the
pendulum hanging is replayed open loop: the simulator gets the measured start
angles and then only the logged actions, at the 100 Hz training rate, nominal
parameters, no randomisation. Errors are simulated minus measured angle over the
first second (the swing-up). Later the open-loop error grows by itself, because
the upright pendulum is unstable.

Writes the figure and a .csv with the same name (one row per episode). Episodes in
which the arm moves more than 1 deg in the first step are reported: the encoder zero
is then probably wrong (homing). They are kept in the errors.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import mujoco
import numpy as np

import fit_motor_response as logs
from Simulation.pendulum_env import RotaryInvertedPendulumEnv

RUNS = [f"B100_rig/pl_s{s}" for s in (0, 1, 2)]
N = 100                                           # steps of 10 ms
INK, SIM, ALL, GRID = "#1f1f1f", "#257de0", "#b9bec6", "#e6e6e6"


def starts_at_rest(obs, act) -> bool:
    return (len(act) >= 200 and abs(obs[0, 3]) < 0.02 and abs(obs[0, 4]) < 0.21
            and obs[0, 2] < -0.98)


def replay(obs, act, motor_response: bool):
    """(measured, simulated), each [N + 1, 2]: arm and pendulum angle, hanging = 0."""
    env = RotaryInvertedPendulumEnv(
        control_freq_hz=100.0, max_accel_rad_s2=150.0, max_velocity_rad_s=5.0,
        obs_history_len=1, action_smooth_window=1, firmware_obs_model=True,
        obs_norm="raw", transport_delay_s=logs.DELAY_S, terminate_on_hard_stop=False,
        episode_length_s=20.0, motor_response=motor_response)
    env.reset(seed=0)
    pen = np.unwrap(np.arctan2(obs[:N + 1, 1], obs[:N + 1, 2])) + np.pi
    pen -= 2 * np.pi * np.round(pen[0] / (2 * np.pi))
    real = np.column_stack([obs[:N + 1, 0], pen])
    q, arm, pend = env.data.qpos, env._motor_qpos_addr, env._pen_qpos_addr
    q[arm], q[pend] = real[0]
    env.data.qvel[:] = 0.0
    env._motor_target = env._prev_cmd_pos = real[0, 0]
    env._motor_vel = 0.0
    mujoco.mj_forward(env.model, env.data)
    sim = [real[0].copy()]
    for a in act[:N]:
        env.step([a])
        sim.append(np.array([q[arm], q[pend]]))
    return real, np.array(sim)


def figure(path, real, sim, act, errors) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#6b6b6b",
                         "axes.linewidth": 0.6, "pdf.fonttype": 42})
    t = np.arange(N + 1) / 100.0
    fig = plt.figure(figsize=(7.0, 3.7), constrained_layout=True)
    gs = fig.add_gridspec(6, 2, width_ratios=(1.25, 1))
    left = [fig.add_subplot(gs[2 * i:2 * i + 2, 0]) for i in range(3)]
    right = [fig.add_subplot(gs[3 * i:3 * i + 3, 1]) for i in range(2)]
    left[0].step(t[:N], act[:N] * logs.MAX_ACCEL, where="post", color=INK, lw=1.0)
    left[0].set_ylabel("Commanded\naccel. [rad/s$^2$]")
    left[0].set_title("(a) Replay of one episode", loc="left", fontsize=8)
    for ax, k, name in ((left[1], 0, "Arm [$^\\circ$]"), (left[2], 1, "Pendulum [$^\\circ$]")):
        ax.plot(t, np.degrees(real[:, k]), color=INK, lw=2.0, label="Measured")
        ax.plot(t, np.degrees(sim[:, k]), color=SIM, lw=1.4, ls=(0, (4, 1.5)), label="Simulated")
        ax.set_ylabel(name)
    left[1].legend(frameon=False, loc="lower left", bbox_to_anchor=(0.62, 0.48), handlelength=2.2)
    e = np.degrees(errors)                        # [episode, step, joint]
    for ax, k, name in ((right[0], 0, "Arm error [$^\\circ$]"), (right[1], 1, "Pendulum error [$^\\circ$]")):
        for x in e[:, :, k]:
            ax.plot(t, x, color=ALL, lw=0.6)
        ax.plot([], [], color=ALL, lw=0.6, label="Single episodes")
        ax.plot(t, np.sqrt((e[:, :, k] ** 2).mean(0)), color=SIM, lw=1.8, label="RMS over episodes")
        ax.set_ylabel(name)
    right[0].set_title(f"(b) Simulated minus measured, {len(e)} episodes", loc="left", fontsize=8)
    right[0].legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.24))
    for ax in left + right:
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_xlim(0, 1)
        if ax not in (left[2], right[1]):
            ax.tick_params(labelbottom=False)
    left[2].set_xlabel("Time [s]")
    right[1].set_xlabel("Time [s]")
    fig.align_ylabels(left)
    fig.align_ylabels(right)
    fig.savefig(path)
    print("wrote", path)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("runs", nargs="*", default=RUNS, help="run folders of the PL")
    p.add_argument("--out", default="simulator_validation.pdf")
    a = p.parse_args()
    for r in a.runs:
        with open(Path(r) / "source.json") as f:
            if json.load(f)["inference"] != "pl":
                p.error(f"{r} is not a PL run")
    episodes = [(r, o, u) for r in a.runs for o, u in logs.segments(r) if starts_at_rest(o, u)]
    if not episodes:
        p.error("no episode starts at rest with a hanging pendulum")
    rows, kept = [], []
    for run, obs, act in episodes:
        row = {"run": run}
        for name, on in (("no_motor_response", False), ("full", True)):
            real, sim = replay(obs, act, on)
            err = sim - real
            row[f"arm_rmse_deg_{name}"], row[f"pend_rmse_deg_{name}"] = (
                float(x) for x in np.degrees(np.sqrt((err[1:] ** 2).mean(0))))
        rows.append(row)
        jump = np.degrees(obs[1, 0] - obs[0, 0])
        if abs(jump) > 1.0:
            print(f"  check homing: episode {len(rows) - 1} ({run}), arm moves "
                  f"{jump:+.1f} deg in the first step")
        kept.append((real, sim, act, err))
    with open(Path(a.out).with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} episodes, RMS error over the first second, degrees")
    for key in list(rows[0])[1:]:
        v = np.array([r[key] for r in rows])
        print(f"  {key:32s} mean {v.mean():.2f}  median {np.median(v):.2f}  max {v.max():.2f}")
    # Shown: the episode with the median pendulum error.
    order = np.argsort([r["pend_rmse_deg_full"] for r in rows])
    i = int(order[len(order) // 2])
    print(f"  shown: episode {i} ({rows[i]['run']}), arm {rows[i]['arm_rmse_deg_full']:.2f}, "
          f"pendulum {rows[i]['pend_rmse_deg_full']:.2f}")
    span = np.degrees([np.ptp(k[0], axis=0) for k in kept]).mean(0)
    print(f"  mean measured range: arm {span[0]:.0f}, pendulum {span[1]:.0f}")
    figure(a.out, *kept[i][:3], np.array([k[3] for k in kept]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""fit_motor_response.py - identify how the arm follows its command, from rig logs.

    python fit_motor_response.py                 # the undisturbed PL runs behind the simulator constants
    python fit_motor_response.py <run folder>... # other PL runs

Uses the logged observations and actions of rig runs (real_buffer/ of fine-tuning
runs, motion/ of fixed-policy runs), so no extra rig time. Per control step the second difference of the measured arm angle is
compared with that of the commanded path (the actions integrated twice, applied
0.17 ms after the sample as in the PL) behind a damped spring:

    x'' = wn^2 (x_cmd - x) - 2 zeta wn x'

Grid search over frequency and damping, least squares. Steps near the velocity
cap or the rail brake are left out, because the action is not what was applied.
Use PL runs: on the other platforms the variable action delay is fitted as well.
"none" is the error without motor response, "free" that of an unconstrained
6-tap filter, the best any linear response can do.
Result: MOTOR_RESPONSE_* in Simulation/pendulum_env.py.
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np

T, H, TAPS = 0.01, 0.0002, 6
DELAY_S, MAX_ACCEL = 0.0001719, 150.0
FREQ, ZETA = np.arange(18.0, 71.0, 2.0), np.arange(0.2, 1.45, 0.1)
RUNS = ("B100_rig/pl_s?",)       # no disturbance: weight and magnet stay unseen in training


def model_taps() -> np.ndarray:
    """Second difference of the arm per unit action, [tap, frequency, damping]."""
    n = int(round(T / H))
    t = np.arange((TAPS + 1) * n) * H
    acc = np.where((t >= DELAY_S) & (t < DELAY_S + T), 1.0, 0.0)
    cmd = np.cumsum(np.cumsum(acc) * H) * H
    wn, z = 2 * np.pi * FREQ[:, None], ZETA[None]
    x = np.zeros((len(FREQ), len(ZETA)))
    v, p = x.copy(), [x, x]
    for i, c in enumerate(cmd):
        v = v + (wn * wn * (c - x) - 2 * z * wn * v) * H
        x = x + v * H
        if (i + 1) % n == 0:
            p.append(x)
    p = np.array(p)
    return ((p[2:] - 2 * p[1:-1] + p[:-2]) / T ** 2)[:TAPS]


def segments(run: str):
    """(observations[n+1], actions[n]) of uninterrupted stretches of a run."""
    folder = "motion" if os.path.isdir(f"{run}/motion") else "real_buffer"
    if not os.path.isdir(f"{run}/{folder}"):
        raise SystemExit(f"{run}: no motion/ or real_buffer/. Fixed-policy runs made "
                         f"before motion/ was added did not save the motion.")

    def load(name):
        return np.load(f"{run}/{folder}/{name}.npy")[:, 0]
    obs, nxt, act = load("observations"), load("next_observations"), load("actions")[:, 0]
    end = (load("dones") > 0) | (load("timeouts") > 0)
    if np.mean(np.all(nxt[:-1] == obs[1:], axis=1)) < 0.5:       # mirror augmentation on: every second
        obs, nxt, act, end = obs[::2], nxt[::2], act[::2], end[::2]   # row is a copy
    s = 0
    for i in range(len(act)):
        if i == len(act) - 1 or end[i] or not np.array_equal(nxt[i], obs[i + 1]):
            yield np.vstack([obs[s:i + 1], nxt[i]]).astype(float), act[s:i + 1].astype(float)
            s = i + 1


def moments(segs):
    x, y = [], []
    for obs, act in segs:
        pos, speed, u = obs[:, 0], np.abs(obs[:, 3]), act * MAX_ACCEL * T * T
        for k in range(TAPS, len(act) - 1):
            if speed[k - 5:k + 2].max() < 4.5 and np.abs(pos[k - 5:k + 2]).max() < 1.95:
                x.append(u[k - TAPS + 1:k + 1][::-1])
                y.append(pos[k + 1] - 2 * pos[k] + pos[k - 1])
    x, y = np.array(x).reshape(-1, TAPS), np.array(y)
    return x.T @ x, x.T @ y, y @ y, len(y)


def report(name: str, m, taps) -> None:
    a, b, c, n = m
    if n < 500:
        print(f"{name:32s} only {n} usable steps")
        return
    mse = (c - 2 * np.einsum("k,kij->ij", b, taps) + np.einsum("kij,kl,lij->ij", taps, a, taps)) / n
    i, j = np.unravel_index(mse.argmin(), mse.shape)
    none = np.r_[0.5, 0.5, np.zeros(TAPS - 2)]
    free = np.linalg.solve(a, b)
    err = [np.degrees(np.sqrt(max(e, 0) / 1)) for e in
           (mse[i, j], (c - 2 * none @ b + none @ a @ none) / n, (c - free @ b) / n)]
    print(f"{name:32s} n={n:6d}  {FREQ[i]:.0f} Hz  zeta {ZETA[j]:.1f}  "
          f"lag {1e3 * ZETA[j] / (np.pi * FREQ[i]):.2f} ms  "
          f"rms model/none/free {err[0]:.4f}/{err[1]:.4f}/{err[2]:.4f} deg")


def main() -> int:
    runs = sys.argv[1:] or sorted(d for g in RUNS for d in glob.glob(g))
    taps, total = model_taps(), None
    for run in runs:
        m = moments(segments(run))
        total = m if total is None else tuple(p + q for p, q in zip(total, m))
        report(run, m, taps)
    report("pooled", total, taps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

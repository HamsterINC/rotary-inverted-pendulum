"""pl_emulator.py - run the PL's fixed-point policy on the CPU, bit for bit.

`finetune_async.py --inference cpu --cpu-numerics pl` uses this in place of the
float torch actor, so a cpu run and a pl run differ only in WHERE the policy is
computed (and the timing that comes with it), not in the arithmetic:

  weights   the image actor_to_pl_words() uploads to the PL: every parameter,
            mu and log_std head, rounded to int16 Q6.9 (FRAC_W = 9)
  inputs    each observation value rounded to int16 Q6.9 (saturating), as the
            PL's s1_pos / s2_sin / ... registers (the env does this itself when
            obs_frac_bits is set, so the replay buffer sees the same values)
  layers    acc = (b << 9) + sum(a * w) in a 32-bit wrap-around accumulator,
            out = sat16(acc >> 9), ReLU on layers 1 and 2 (inference_chip)
  head      action = tanh(mean + exp(clamp(log_std, -5, 2)) * eps) with the PL's
            exp / tanh tables and eps as a Q3.12 code (sac_policy_head)
  output    the int16 Q.9 action code / 512, i.e. the PL's action grid

Reference: weight_loader.reference_heads / sac_action_reference, which model
the RTL. This module computes the same thing faster: the matmuls run in float64,
which is exact here (|int16 * int16| < 2^30 and at most a few hundred terms per
sum stay far below 2^53), then the integer rounding/saturation is applied.

What it does NOT copy: the PL's noise source (an LFSR); eps here is a numpy
Gaussian rounded to Q3.12. It has the same distribution, but not the PL's
sequence of draws.
"""
from __future__ import annotations

import threading

import numpy as np

from Deploy.FPGA.weight_loader import FRAC_W, actor_float_params, quantize, sac_action_reference

EPS_FRAC = 12                       # sac_policy_head eps format: Q3.12


def quantize_obs(obs, frac: int = FRAC_W) -> np.ndarray:
    """float observation -> the float value of its int16 Q.frac code."""
    return quantize(obs, frac).astype(np.float32) / np.float32(1 << frac)


def _forward_int(params, obs_codes: np.ndarray, frac: int):
    """(mean, log_std) int64 codes for a batch of int16 obs codes (N, in)."""
    a = obs_codes.astype(np.float64)
    n_layers = len(params) // 2
    for i in range(n_layers):
        W, b = params[2 * i], params[2 * i + 1]
        acc = (a @ W.T).astype(np.int64) + (b.astype(np.int64) << frac)
        acc = ((acc + (1 << 31)) % (1 << 32)) - (1 << 31)               # 32-bit wrap
        out = np.clip(acc >> frac, -32768, 32767)                       # arithmetic shift, sat16
        a = (np.where(acc < 0, 0, out) if i < n_layers - 1 else out).astype(np.float64)
    a = a.astype(np.int64)
    log_std = a[:, 1] if a.shape[1] > 1 else np.zeros(a.shape[0], dtype=np.int64)
    return a[:, 0], log_std


def split_image(image, dims) -> tuple[np.ndarray, ...]:
    """Flat weight image (rpu_client.actor_to_rpu_params order: W1, b1, W2, b2,
    W3, b3, torch layout) -> the params tuple _forward_int takes (float64)."""
    n_in, h1, h2, n_out = dims
    flat = np.asarray(image, dtype=np.float64).ravel()
    out, pos = [], 0
    for fan_in, fan_out in ((n_in, h1), (h1, h2), (h2, n_out)):
        out.append(flat[pos:pos + fan_out * fan_in].reshape(fan_out, fan_in))
        pos += fan_out * fan_in
        out.append(flat[pos:pos + fan_out])
        pos += fan_out
    if pos != flat.size:
        raise ValueError(f"image has {flat.size} values, dims {dims} need {pos}")
    return tuple(out)


def check_fixed_ticks(obs, mean, log_std, eps, action, params, frac: int = FRAC_W) -> dict:
    """Recompute logged fixed-point ticks (e.g. the R5's step log) with the PL
    reference and count where they differ. obs (N, in), the rest (N,), all as
    the logged floats; params from split_image of the image those ticks ran.
    eps is the logged noise (Q3.12), so stochastic ticks are checked too."""
    scale = float(1 << frac)
    obs = np.asarray(obs, dtype=np.float64)
    codes = np.round(obs * scale)
    off_grid = int(np.count_nonzero(np.abs(obs * scale - codes) > 1e-6))
    m_ref, ls_ref = _forward_int(params, codes.astype(np.int64), frac)
    eps_c = np.round(np.asarray(eps, dtype=np.float64) * (1 << EPS_FRAC)).astype(np.int64)
    a_ref, _ = sac_action_reference(m_ref, ls_ref, eps_c, frac)
    ls_ref = np.clip(ls_ref, -5 << frac, 2 << frac)
    got = lambda v: np.round(np.asarray(v, dtype=np.float64) * scale).astype(np.int64)
    d_mean = got(mean) - m_ref
    d_act = got(action) - np.asarray(a_ref, dtype=np.int64)
    return {"n": int(len(codes)), "obs_off_grid": off_grid,
            "mean_mismatch": int(np.count_nonzero(d_mean)),
            "log_std_mismatch": int(np.count_nonzero(got(log_std) - ls_ref)),
            "action_mismatch": int(np.count_nonzero(d_act)),
            "max_action_err": float(np.abs(d_act).max(initial=0)) / scale}


class PLEmulatedPolicy:
    """Drop-in replacement for async_control.PolicySnapshot that runs the PL's
    fixed-point network. refresh_from() re-exports the actor exactly like a PL
    weight upload; predict() returns the PL's action for the observation."""

    def __init__(self, actor, frac: int = FRAC_W, seed: int | None = None):
        self.frac = frac
        self._rng = np.random.default_rng(seed)
        self._lock = threading.Lock()
        self._params = None
        self.refresh_from(actor)

    @staticmethod
    def export(actor, frac: int = FRAC_W) -> tuple[np.ndarray, ...]:
        """int16 codes (as float64 for the matmuls) of W1, b1, W2, b2, W3, b3, with
        W3/b3 = [mu; log_std] when the actor has a log_std head (the PL image)."""
        try:
            floats = actor_float_params(actor, log_std=True)
        except ValueError:                       # no state-dependent log_std head
            floats = actor_float_params(actor, log_std=False)
        return tuple(quantize(p, frac).astype(np.float64) for p in floats)

    def refresh_from(self, actor) -> None:
        params = self.export(actor, self.frac)
        with self._lock:
            self._params = params

    def heads(self, obs) -> tuple[np.ndarray, np.ndarray]:
        """(mean, log_std) int16 codes for obs (in,) or (N, in)."""
        codes = quantize(np.atleast_2d(obs), self.frac)
        with self._lock:
            params = self._params
        return _forward_int(params, codes, self.frac)

    def predict(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Action in [-1, 1] on the Q.frac grid, shape (1,) like PolicySnapshot."""
        mean, log_std = self.heads(obs)
        if deterministic:
            eps = 0
        else:
            eps = np.clip(np.round(self._rng.standard_normal(mean.shape) * (1 << EPS_FRAC)),
                          -32768, 32767).astype(np.int64)
        action, _ = sac_action_reference(mean, log_std, eps, self.frac)
        return (action.astype(np.float32) / np.float32(1 << self.frac)).reshape(-1)[:1]


__all__ = ["PLEmulatedPolicy", "quantize_obs", "split_image", "check_fixed_ticks", "EPS_FRAC"]

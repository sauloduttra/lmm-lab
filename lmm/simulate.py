"""Monte-Carlo engine for the joint forward-LIBOR vector under any measure, and
the MC repricers that meet the Black / swaption oracles.

Under a forward's OWN measure ``Q^{i+1}`` the vol is deterministic, so ``L_i`` is
exact GBM: a single-step log-Euler draw is the EXACT terminal law (only sampling
noise).  Under a common measure the forwards acquire state-dependent drifts, so
we log-Euler on a sub-grid with an optional predictor-corrector to remove the
``O(dt)`` drift bias.  Every payoff is deflated by the numeraire at its ACTUAL
payment date -- the full forward vector is snapshotted at each tenor date so
``B_d(T_{i+1})`` (spot) and ``P(T_{i+1},T_N)`` (terminal) are available exactly.

Identities pinned here: MEAS-05 (spot numeraire reprices zeros), MEAS-06
(measure invariance of the caplet, the flagship), SIM-01 (own-measure log-Euler
exact; the ``O(dt)`` probe uses PLAIN EULER since predictor-corrector removes the
leading term -- adversarial correction), SIM-02 (forward control-variate /
antithetic variance reduction, guaranteed for the monotone own-measure caplet;
the ``>=1.5`` factor is an ATM claim -- adversarial correction).
"""
from __future__ import annotations

import numpy as np

from lmm.black import black_call
from lmm.curve import discounts_from_forwards
from lmm.measure import Measure, drift_vector, next_reset_index
from lmm.volcorr import black_vol, cholesky_factor

__all__ = [
    "rng_factory",
    "correlated_normals",
    "simulate_own_exact",
    "simulate_joint",
    "spot_numeraire_path",
    "terminal_bond_path",
    "price_caplet_mc",
    "reprice_zeros_mc",
    "terminal_expectation_mc",
    "mc_stats",
]


def rng_factory(seed: int) -> np.random.Generator:
    """A seeded NumPy Generator (reproducible, bit-stable MC)."""
    return np.random.default_rng(seed)


def correlated_normals(chol: np.ndarray, shape, rng: np.random.Generator) -> np.ndarray:
    """Standard normals with row covariance ``chol chol^T``; ``shape =
    (n_paths, N)``."""
    Z = rng.standard_normal(size=shape)
    return Z @ chol.T


def simulate_own_exact(i: int, v_i: float, L0_i: float, n_paths: int,
                       rng: np.random.Generator, antithetic: bool = False) -> np.ndarray:
    """Exact terminal law of ``L_i(T_i)`` under ``Q^{i+1}``:
    ``L_i(0) exp(-v_i^2/2 + v_i Z)``, ``Z ~ N(0,1)``.  No discretization error."""
    if antithetic:
        if n_paths % 2 != 0:
            raise ValueError("antithetic requires an even n_paths")
        nh = n_paths // 2
        z = rng.standard_normal(nh)
        Z = np.concatenate([z, -z])
    else:
        Z = rng.standard_normal(n_paths)
    return L0_i * np.exp(-0.5 * v_i * v_i + v_i * Z)


def _tenor_from_tau(tau: np.ndarray) -> np.ndarray:
    T = np.empty(tau.size + 1)
    T[0] = 0.0
    T[1:] = np.cumsum(tau)
    return T


def simulate_joint(measure: Measure, L0, tau, vols, rho, n_sub: int, n_paths: int,
                   rng: np.random.Generator, scheme: str = "predictor_corrector",
                   antithetic: bool = False) -> dict:
    """Evolve the joint forward vector from ``0`` to ``T_N`` under ``measure``.

    Returns a dict with ``snaps`` (``(n_paths, N+1, N)`` -- the full forward
    vector at every tenor date ``T_m``), ``L_reset`` (``(n_paths, N)`` -- each
    forward at its own reset, ``L_k(T_k) = snaps[:,k,k]``), plus ``T``, ``tau``,
    ``reset_times``.  ``scheme`` is ``'euler'`` or ``'predictor_corrector'``.
    """
    L0 = np.asarray(L0, dtype=float)
    tau = np.asarray(tau, dtype=float)
    rho = np.asarray(rho, dtype=float)
    N = L0.size
    T = _tenor_from_tau(tau)
    reset_times = T[:N]
    chol = cholesky_factor(rho)

    if antithetic and n_paths % 2 != 0:
        raise ValueError("antithetic requires an even n_paths")

    L = np.tile(L0, (n_paths, 1))
    snaps = np.empty((n_paths, N + 1, N))
    snaps[:, 0, :] = L

    for m in range(N):
        dt = tau[m] / n_sub
        sqrt_dt = np.sqrt(dt)
        for s in range(n_sub):
            t = T[m] + s * dt
            sig = np.array([vols[k].sigma(t) for k in range(N)])
            alive = reset_times > t
            sig = np.where(alive, sig, 0.0)

            if antithetic:
                nh = n_paths // 2
                dwh = correlated_normals(chol, (nh, N), rng) * sqrt_dt
                dW = np.concatenate([dwh, -dwh], axis=0)
            else:
                dW = correlated_normals(chol, (n_paths, N), rng) * sqrt_dt

            mu = drift_vector(measure, L, tau, sig, rho, t, reset_times)
            log_incr = sig * dW  # (n_paths, N)
            drift0 = (mu - 0.5 * sig * sig) * dt
            L_pred = L * np.exp(drift0 + log_incr)

            if scheme == "predictor_corrector":
                mu2 = drift_vector(measure, L_pred, tau, sig, rho, t, reset_times)
                mu_avg = 0.5 * (mu + mu2)
                L = L * np.exp((mu_avg - 0.5 * sig * sig) * dt + log_incr)
            elif scheme == "euler":
                L = L_pred
            else:
                raise ValueError(f"unknown scheme {scheme!r}")

        snaps[:, m + 1, :] = L

    L_reset = np.empty((n_paths, N))
    for k in range(N):
        L_reset[:, k] = snaps[:, k, k]

    return {"snaps": snaps, "L_reset": L_reset, "T": T, "tau": tau,
            "reset_times": reset_times}


def spot_numeraire_path(sim: dict, n: int) -> np.ndarray:
    """``B_d(T_n) = prod_{k=0}^{n-1} (1 + tau_k L_k(T_k))`` per path."""
    tau = sim["tau"]
    L_reset = sim["L_reset"]
    if n == 0:
        return np.ones(L_reset.shape[0])
    return np.prod(1.0 + tau[:n] * L_reset[:, :n], axis=1)


def terminal_bond_path(sim: dict, m: int) -> np.ndarray:
    """``P(T_m, T_N) = prod_{k=m}^{N-1} 1/(1 + tau_k L_k(T_m))`` per path, using
    the full forward vector snapshotted at ``T_m``."""
    tau = sim["tau"]
    snaps = sim["snaps"]
    N = tau.size
    if m >= N:
        return np.ones(snaps.shape[0])
    state = snaps[:, m, m:N]  # L_k(T_m) for k = m..N-1
    return 1.0 / np.prod(1.0 + tau[m:N] * state, axis=1)


def _antithetic_stats(samples: np.ndarray, antithetic: bool) -> dict:
    """Mean and SE of an antithetic estimator.  The estimator is the average of
    each ``(Z, -Z)`` pair, so we reduce the paired draws to their pair-means
    BEFORE computing the SE -- otherwise a naive i.i.d. SE ignores the negative
    pairing correlation and understates (misses) the variance reduction."""
    samples = np.asarray(samples, dtype=float)
    if antithetic:
        nh = samples.shape[0] // 2
        samples = 0.5 * (samples[:nh] + samples[nh:])
    return mc_stats(samples)


def mc_stats(samples: np.ndarray, target: float | None = None) -> dict:
    """Mean, standard error ``std/sqrt(n)`` and (if ``target`` given) the z-score
    ``(mean - target)/se``."""
    samples = np.asarray(samples, dtype=float)
    n = samples.size
    mean = float(np.mean(samples))
    se = float(np.std(samples, ddof=1) / np.sqrt(n))
    out = {"mean": mean, "se": se, "n": n}
    if target is not None:
        out["target"] = float(target)
        out["z"] = (mean - target) / se if se > 0 else 0.0
    return out


def price_caplet_mc(measure: Measure, i: int, K: float, L0, tau, vols, rho, P,
                    n_paths: int, rng: np.random.Generator, n_sub: int = 8,
                    scheme: str = "predictor_corrector", control_variate: bool = False,
                    antithetic: bool = False) -> dict:
    """MC price (and SE) of the caplet on ``L_i`` under ``measure``, deflated by
    the numeraire at the ACTUAL payment date ``T_{i+1}``.

    ``OWN``: exact single-step draw, discounted by ``P(0,T_{i+1})`` (with the
    optional ``L_i`` control variate / antithetic).  ``SPOT``: deflate by
    ``B_d(T_{i+1})``.  ``TERMINAL``: scale by ``P(0,T_N)`` and deflate by
    ``P(T_{i+1},T_N)``.
    """
    L0 = np.asarray(L0, dtype=float)
    tau = np.asarray(tau, dtype=float)
    P = np.asarray(P, dtype=float)
    T = _tenor_from_tau(tau)
    tau_i = tau[i]
    P_pay = P[i + 1]

    if measure is Measure.OWN:
        Ti = T[i]
        v_i = black_vol(vols[i], Ti)
        Li = simulate_own_exact(i, v_i, L0[i], n_paths, rng, antithetic=antithetic)
        disc_payoff = P_pay * tau_i * np.maximum(Li - K, 0.0)
        if control_variate:
            c = Li - L0[i]  # mean 0
            var_c = np.var(c, ddof=1)
            beta = np.cov(disc_payoff, c, ddof=1)[0, 1] / var_c if var_c > 0 else 0.0
            disc_payoff = disc_payoff - beta * c
        return _antithetic_stats(disc_payoff, antithetic)

    sim = simulate_joint(measure, L0, tau, vols, rho, n_sub, n_paths, rng,
                         scheme=scheme, antithetic=antithetic)
    Li = sim["L_reset"][:, i]
    payoff = tau_i * np.maximum(Li - K, 0.0)
    if measure is Measure.SPOT:
        Bd = spot_numeraire_path(sim, i + 1)
        samples = payoff / Bd
    elif measure is Measure.TERMINAL:
        PtN = terminal_bond_path(sim, i + 1)
        samples = P[len(tau)] * payoff / PtN
    else:
        raise ValueError(f"unsupported measure {measure!r}")
    return _antithetic_stats(samples, antithetic)


def reprice_zeros_mc(sim: dict, n: int, target: float | None = None) -> dict:
    """MC estimate of ``E^{Q^d}[1/B_d(T_n)]`` -- must return today's zero
    ``P(0,T_n)`` (spot numeraire reprices zeros, MEAS-05)."""
    Bd = spot_numeraire_path(sim, n)
    return mc_stats(1.0 / Bd, target=target)


def terminal_expectation_mc(sim: dict, i: int, target: float | None = None) -> dict:
    """MC estimate of ``E^{Q^N}[L_i(T_i)]`` (the terminal drift-sign probe)."""
    return mc_stats(sim["L_reset"][:, i], target=target)

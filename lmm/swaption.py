"""Forward-swap-rate dynamics, Rebonato's approximate Black swaption vol, and
Black payer/receiver swaption pricing.

The forward swap rate ``S_{a,b}`` is a martingale under the annuity measure
``Q^{a,b}`` (numeraire ``A(t)``).  Rebonato's approximation freezes the weights
and forwards at ``t=0`` and reads off an approximate Black vol from the forward
vols and correlations:

    (sigma^{a,b})^2 T_a ~= sum_{i,j=a}^{b-1}
        w_i w_j L_i(0) L_j(0) rho_ij / S(0)^2  *  int_0^{T_a} sigma_i sigma_j dt.

In the one-period case ``S = L_a`` and the double sum collapses to the caplet
integrated variance, so the Rebonato vol equals the caplet Black vol EXACTLY --
the normalization pin (SWPT-01).

Identities pinned here: SWPT-01 (one-period degeneracy), SWPT-02 (payer-receiver
parity), SWPT-03 (rho=I diagonal collapse -- which ZEROES the off-diagonal, so a
genuine off-diagonal check needs a non-trivial rho vs an independent brute-force
double sum -- adversarial correction), SWPT-04 (Rebonato vs MC, where the MC must
simulate the underlying forwards with their true drifts and rebuild S(T_a)
path-by-path, NOT simulate S as a driftless GBM which is a tautology -- adversarial
correction).
"""
from __future__ import annotations

import math

import numpy as np

from lmm.black import black_call, black_put
from lmm.curve import swap_rate, swap_weights
from lmm.measure import Measure
from lmm.simulate import mc_stats, simulate_joint, spot_numeraire_path
from lmm.volcorr import integrated_covariance

__all__ = [
    "rebonato_swaption_var",
    "rebonato_swaption_vol",
    "black_payer_swaption",
    "black_receiver_swaption",
    "swaption_parity_rhs",
    "swaption_mc",
]


def _tenor_from_tau(tau: np.ndarray) -> np.ndarray:
    T = np.empty(tau.size + 1)
    T[0] = 0.0
    T[1:] = np.cumsum(tau)
    return T


def rebonato_swaption_var(P, tau, L, vols, rho, a: int, b: int) -> float:
    """Rebonato ``(sigma^{a,b})^2 * T_a`` -- the total swaption variance."""
    P = np.asarray(P, dtype=float)
    tau = np.asarray(tau, dtype=float)
    L = np.asarray(L, dtype=float)
    rho = np.asarray(rho, dtype=float)
    T = _tenor_from_tau(tau)
    Ta = T[a]
    S = swap_rate(P, tau, a, b)
    w = swap_weights(P, tau, a, b)  # aligned to forwards a..b-1
    total = 0.0
    for ii in range(b - a):
        i = a + ii
        for jj in range(b - a):
            j = a + jj
            cov = integrated_covariance(vols[i], vols[j], Ta)
            total += w[ii] * w[jj] * L[i] * L[j] * rho[i, j] / (S * S) * cov
    return float(total)


def rebonato_swaption_vol(P, tau, L, vols, rho, a: int, b: int) -> float:
    """Annualized Rebonato swaption vol ``sqrt((sigma^{a,b})^2 T_a / T_a)``."""
    T = _tenor_from_tau(np.asarray(tau, dtype=float))
    Ta = T[a]
    return math.sqrt(rebonato_swaption_var(P, tau, L, vols, rho, a, b) / Ta)


def black_payer_swaption(A: float, S: float, K: float, vol: float, Ta: float) -> float:
    """Black payer swaption ``A * black_call(S, K, vol*sqrt(T_a))`` (``vol``
    annualized)."""
    return A * black_call(S, K, vol * math.sqrt(Ta))


def black_receiver_swaption(A: float, S: float, K: float, vol: float, Ta: float) -> float:
    """Black receiver swaption ``A * black_put(S, K, vol*sqrt(T_a))``."""
    return A * black_put(S, K, vol * math.sqrt(Ta))


def swaption_parity_rhs(P, A: float, a: int, b: int, K: float) -> float:
    """Payer - Receiver == forward swap value ``(P_a - P_b) - K A`` (also ``A(S-K)``)."""
    P = np.asarray(P, dtype=float)
    return float((P[a] - P[b]) - K * A)


def swaption_mc(a: int, b: int, K: float, L0, tau, vols, rho, P, n_paths: int, rng,
                n_sub: int = 8, scheme: str = "predictor_corrector",
                measure: Measure = Measure.SPOT) -> dict:
    """MC payer/receiver swaption by simulating the UNDERLYING forwards with
    their true state-dependent drifts and reconstructing ``S(T_a)`` path-by-path
    from ``P(T_a,T_j)`` -- the honest test of Rebonato's accuracy (SWPT-04).

    Returns ``{'payer': .., 'payer_se': .., 'receiver': .., 'receiver_se': ..}``.
    """
    L0 = np.asarray(L0, dtype=float)
    tau = np.asarray(tau, dtype=float)
    P = np.asarray(P, dtype=float)

    sim = simulate_joint(measure, L0, tau, vols, rho, n_sub, n_paths, rng, scheme=scheme)
    snaps = sim["snaps"]
    state = snaps[:, a, :]  # forward vector at T_a

    # P(T_a, T_j) for j = a .. b, from the reset/live forwards at T_a
    growth = 1.0 + tau[a:b] * state[:, a:b]          # (n_paths, b-a), k = a..b-1
    inv_cum = 1.0 / np.cumprod(growth, axis=1)        # P(T_a,T_{a+1}) .. P(T_a,T_b)
    P_ta = np.concatenate([np.ones((n_paths, 1)), inv_cum], axis=1)  # (n_paths, b-a+1)

    # annuity A(T_a) = sum_{j=a+1}^{b} tau_{j-1} P(T_a,T_j)
    A_ta = np.zeros(n_paths)
    for m in range(1, b - a + 1):
        A_ta += tau[a + m - 1] * P_ta[:, m]
    P_ta_b = P_ta[:, b - a]
    S_ta = (1.0 - P_ta_b) / A_ta

    if measure is Measure.SPOT:
        num = spot_numeraire_path(sim, a)  # B_d(T_a)
    else:
        raise ValueError("swaption_mc currently supports the SPOT measure")

    payer = A_ta * np.maximum(S_ta - K, 0.0) / num
    receiver = A_ta * np.maximum(K - S_ta, 0.0) / num
    sp = mc_stats(payer)
    sr = mc_stats(receiver)
    return {"payer": sp["mean"], "payer_se": sp["se"],
            "receiver": sr["mean"], "receiver_se": sr["se"]}

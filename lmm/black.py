"""Black-76 closed-form kernel and caplet/floorlet/cap/floor pricing.

Because each forward ``L_i`` is a driftless GBM under its own forward measure
``Q^{i+1}``, the caplet paying ``tau_i (L_i(T_i)-K)^+`` at ``T_{i+1}`` has an
EXACT Black price -- this module is the analytic ground truth every Monte-Carlo
measure check is graded against.

The at-the-money branch uses the cancellation-free ``F erf(v/(2 sqrt 2))`` form
rather than ``F (2 N(v/2) - 1)``: the latter reintroduces the very ``2*(~1/2)-1``
cancellation it purports to guard, disagreeing with the stable form by orders of
magnitude in the tiny-``v`` regime (adversarial correction to BLACK-02).

Identities pinned here: BLACK-01 (caplet-floorlet parity, vol-independent, RHS
exactly 0 at ATM), BLACK-02 (ATM closed form), BLACK-03 (vol limits; ATM time
value is ``O(v)``), BLACK-04 (RMS integrated vol, not terminal vol).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

__all__ = [
    "norm_cdf",
    "norm_pdf",
    "black_call",
    "black_put",
    "black_atm",
    "caplet",
    "floorlet",
    "cap",
    "floor",
    "implied_caplet_vol",
    "strip_caplet_vols",
    "cap_floor_parity_rhs",
]

_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)


def norm_cdf(x: float) -> float:
    """Standard normal CDF ``N(x) = 0.5 erfc(-x/sqrt 2)`` (tail-stable)."""
    return 0.5 * math.erfc(-x / _SQRT2)


def norm_pdf(x: float) -> float:
    """Standard normal PDF."""
    return math.exp(-0.5 * x * x) / _SQRT2PI


def black_call(F: float, K: float, v: float) -> float:
    """Undiscounted Black-76 call ``F N(d1) - K N(d2)``, ``v`` the total vol.

    ``v <= 0`` returns the intrinsic ``max(F-K, 0)``.
    """
    if v <= 0.0:
        return max(F - K, 0.0)
    d1 = (math.log(F / K) + 0.5 * v * v) / v
    d2 = d1 - v
    return F * norm_cdf(d1) - K * norm_cdf(d2)


def black_put(F: float, K: float, v: float) -> float:
    """Undiscounted Black-76 put ``K N(-d2) - F N(-d1)``.

    Satisfies ``black_call - black_put == F - K`` exactly (BLACK-01).
    """
    if v <= 0.0:
        return max(K - F, 0.0)
    d1 = (math.log(F / K) + 0.5 * v * v) / v
    d2 = d1 - v
    return K * norm_cdf(-d2) - F * norm_cdf(-d1)


def black_atm(F: float, v: float) -> float:
    """Cancellation-safe ATM (``F = K``) Black value ``F erf(v/(2 sqrt 2))``,
    equal to ``black_call(F, F, v)``.  Small-``v`` limit ``F v / sqrt(2 pi)``."""
    if v <= 0.0:
        return 0.0
    return F * math.erf(v / (2.0 * _SQRT2))


def caplet(P_pay: float, tau_i: float, F: float, K: float, v_i: float) -> float:
    """Caplet paying ``tau_i (L_i(T_i)-K)^+`` at ``T_{i+1}``:
    ``P(0,T_{i+1}) tau_i black_call(F, K, v_i)``.  ``v_i`` is the RMS integrated
    vol ``sqrt(int_0^{T_i} sigma_i^2 dt)`` (NOT terminal vol)."""
    return P_pay * tau_i * black_call(F, K, v_i)


def floorlet(P_pay: float, tau_i: float, F: float, K: float, v_i: float) -> float:
    """Floorlet paying ``tau_i (K-L_i(T_i))^+`` at ``T_{i+1}``."""
    return P_pay * tau_i * black_put(F, K, v_i)


def cap(P: np.ndarray, tau: np.ndarray, L: np.ndarray, K: float,
        v: np.ndarray, exclude_first: bool = True) -> float:
    """Cap = sum of caplets.  The first period (``i=0``) is usually already
    fixed and excluded."""
    P = np.asarray(P, dtype=float)
    tau = np.asarray(tau, dtype=float)
    L = np.asarray(L, dtype=float)
    v = np.asarray(v, dtype=float)
    start = 1 if exclude_first else 0
    return float(sum(caplet(P[i + 1], tau[i], L[i], K, v[i]) for i in range(start, L.size)))


def floor(P: np.ndarray, tau: np.ndarray, L: np.ndarray, K: float,
          v: np.ndarray, exclude_first: bool = True) -> float:
    """Floor = sum of floorlets."""
    P = np.asarray(P, dtype=float)
    tau = np.asarray(tau, dtype=float)
    L = np.asarray(L, dtype=float)
    v = np.asarray(v, dtype=float)
    start = 1 if exclude_first else 0
    return float(sum(floorlet(P[i + 1], tau[i], L[i], K, v[i]) for i in range(start, L.size)))


def implied_caplet_vol(price: float, P_pay: float, tau_i: float, F: float, K: float,
                       lo: float = 1e-9, hi: float = 5.0) -> float:
    """Invert the (monotone) caplet price for its Black vol ``v_i`` via Brent.

    ``price`` is the discounted caplet value ``P(0,T_{i+1}) tau_i
    black_call(F,K,v)``.
    """
    target = price / (P_pay * tau_i)
    intrinsic = max(F - K, 0.0)
    if target < intrinsic - 1e-14:
        raise ValueError("price below intrinsic; no implied vol")
    if target <= intrinsic + 1e-14:
        return lo                                        # v -> 0 (price at intrinsic)
    cap_val = black_call(F, K, hi)
    if target > cap_val + 1e-14:
        raise ValueError("price above the hi-vol bracket; increase hi or check the quote")
    f = lambda v: black_call(F, K, v) - target
    return float(brentq(f, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=200))


def strip_caplet_vols(cap_quotes: np.ndarray, P: np.ndarray, tau: np.ndarray,
                      L: np.ndarray, K: float) -> np.ndarray:
    """Strip per-caplet Black vols from CUMULATIVE cap prices.

    ``cap_quotes[k]`` is the price of the cap over caplets ``1..k`` (excluding
    the fixed first period); the ``k``-th caplet value is the increment
    ``cap_quotes[k] - cap_quotes[k-1]``, inverted for its vol.
    """
    cap_quotes = np.asarray(cap_quotes, dtype=float)
    P = np.asarray(P, dtype=float)
    tau = np.asarray(tau, dtype=float)
    L = np.asarray(L, dtype=float)
    vols = np.full(L.size, np.nan)
    prev = 0.0
    for k in range(1, L.size):
        caplet_price = cap_quotes[k] - prev
        vols[k] = implied_caplet_vol(caplet_price, P[k + 1], tau[k], L[k], K)
        prev = cap_quotes[k]
    return vols


def cap_floor_parity_rhs(P: np.ndarray, A: float, a: int, b: int, K: float) -> float:
    """Cap - Floor == payer-swap value ``(P(0,T_a) - P(0,T_b)) - K A``."""
    P = np.asarray(P, dtype=float)
    return float((P[a] - P[b]) - K * A)

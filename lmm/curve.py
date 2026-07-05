"""The deterministic t=0 backbone of the LIBOR Market Model.

The tenor structure ``0 = T_0 < T_1 < ... < T_N`` (accruals ``tau_i =
T_{i+1}-T_i``, ``i=0..N-1``), the discount<->forward-LIBOR bijection, and all
annuity / swap-rate algebra.  The accrual/pay indexing convention lives here
ONCE -- accrual ``tau_{j-1}`` on the bond ``P_j`` that pays at ``T_j`` -- so no
downstream module can get the off-by-one wrong.

Forward ``L_i`` spans ``[T_i, T_{i+1}]``, resets at ``T_i``, pays at ``T_{i+1}``,
for ``i = 0 .. N-1``.

Identities pinned here:
  * CURVE-01 -- round-trip bijection ``P <-> L`` (asymmetric conditioning: the
    ``L -> P -> L`` leg carries a catastrophic ``P_i/P_{i+1}-1`` cancellation for
    small ``tau_i L_i``, so the round-trip is checked ABSOLUTELY there, not
    relatively -- adversarial correction).
  * CURVE-02 -- floating-leg telescope ``P_a-P_b = sum tau_{j-1} P_j L_{j-1}``.
  * CURVE-03 -- swap rate is the annuity-weighted average of forwards; the
    weights sum to 1 UNCONDITIONALLY, but the convex-combination bracket
    ``min L <= S <= max L`` holds only when every spanned discount factor is
    positive (adversarial correction: it breaks at the arbitrage boundary
    ``L_i <= -1/tau_i``).
  * CURVE-04 -- single-period swap rate equals the forward.
  * CURVE-05 -- the frozen-forward spot numeraire reprices the curve zeros.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "TenorStructure",
    "forwards_from_discounts",
    "discounts_from_forwards",
    "annuity",
    "swap_rate",
    "swap_weights",
    "floating_leg_pv",
    "spot_numeraire_factor",
    "reinvest_factor_terminal",
]


@dataclass(frozen=True)
class TenorStructure:
    """``0 <= T_0 < T_1 < ... < T_N`` with accruals ``tau_i = T_{i+1}-T_i``.

    Exposes ``N`` (number of forwards/accrual periods), ``tau`` (length ``N``),
    the reset times ``T[:N]`` and the pay times ``T[1:]``.
    """

    T: np.ndarray

    def __post_init__(self) -> None:
        T = np.asarray(self.T, dtype=float)
        if T.ndim != 1 or T.size < 2:
            raise ValueError("T must be a 1-D array of at least two dates")
        if T[0] < 0.0:
            raise ValueError("T_0 must be >= 0")
        if not np.all(np.diff(T) > 0.0):
            raise ValueError("tenor dates must be strictly increasing")
        object.__setattr__(self, "T", T)

    @property
    def N(self) -> int:
        return self.T.size - 1

    @property
    def tau(self) -> np.ndarray:
        return np.diff(self.T)

    @property
    def reset_times(self) -> np.ndarray:
        """``T_0 .. T_{N-1}`` -- forward ``L_i`` resets at ``T_i``."""
        return self.T[:-1]

    @property
    def pay_times(self) -> np.ndarray:
        """``T_1 .. T_N`` -- forward ``L_i`` pays at ``T_{i+1}``."""
        return self.T[1:]


def forwards_from_discounts(P: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """``L_i = (P(0,T_i)/P(0,T_{i+1}) - 1)/tau_i``, ``i = 0 .. N-1``.

    Inverse of :func:`discounts_from_forwards`.  Note the ``P_i/P_{i+1}-1``
    difference is ill-conditioned for small ``tau_i L_i`` (relative error
    ``~eps/(tau_i L_i)``); this is a property of the map, not the code.
    """
    P = np.asarray(P, dtype=float)
    tau = np.asarray(tau, dtype=float)
    return (P[:-1] / P[1:] - 1.0) / tau


def discounts_from_forwards(L: np.ndarray, tau: np.ndarray, P0: float = 1.0) -> np.ndarray:
    """``P(0,T_n) = P0 * prod_{i=0}^{n-1} 1/(1 + tau_i L_i)`` (length ``N+1``).

    ``P[0] = P0`` (default 1).  Exact inverse of :func:`forwards_from_discounts`.
    """
    L = np.asarray(L, dtype=float)
    tau = np.asarray(tau, dtype=float)
    growth = 1.0 + tau * L
    P = np.empty(L.size + 1, dtype=float)
    P[0] = P0
    P[1:] = P0 / np.cumprod(growth)
    return P


def annuity(P: np.ndarray, tau: np.ndarray, a: int, b: int) -> float:
    """``A_{a,b} = sum_{j=a+1}^{b} tau_{j-1} P(0,T_j)`` (accrual ``tau_{j-1}`` on
    the bond ``P_j`` paying at ``T_j``)."""
    P = np.asarray(P, dtype=float)
    tau = np.asarray(tau, dtype=float)
    j = np.arange(a + 1, b + 1)
    return float(np.sum(tau[j - 1] * P[j]))


def swap_rate(P: np.ndarray, tau: np.ndarray, a: int, b: int) -> float:
    """Forward swap rate ``S_{a,b} = (P(0,T_a) - P(0,T_b)) / A_{a,b}``."""
    P = np.asarray(P, dtype=float)
    return float((P[a] - P[b]) / annuity(P, tau, a, b))


def swap_weights(P: np.ndarray, tau: np.ndarray, a: int, b: int) -> np.ndarray:
    """Annuity weights ``w_i = tau_i P_{i+1} / A`` for the spanned forwards
    ``L_a .. L_{b-1}`` (length ``b-a``).

    They sum to 1 unconditionally, so ``S_{a,b} = sum_i w_i L_i`` is an
    annuity-weighted average.  The weights are all nonnegative iff every
    ``P_{i+1} > 0`` (guaranteed for nonnegative and mildly negative rates); only
    then is ``S`` bracketed by the spanned forwards.
    """
    P = np.asarray(P, dtype=float)
    tau = np.asarray(tau, dtype=float)
    A = annuity(P, tau, a, b)
    i = np.arange(a, b)
    return tau[i] * P[i + 1] / A


def floating_leg_pv(P: np.ndarray, tau: np.ndarray, L: np.ndarray, a: int, b: int) -> float:
    """Floating-leg PV ``sum_{j=a+1}^{b} tau_{j-1} P_j L_{j-1}`` which telescopes
    to ``P(0,T_a) - P(0,T_b)`` (CURVE-02)."""
    P = np.asarray(P, dtype=float)
    tau = np.asarray(tau, dtype=float)
    L = np.asarray(L, dtype=float)
    i = np.arange(a, b)
    return float(np.sum(tau[i] * P[i + 1] * L[i]))


def spot_numeraire_factor(L_reset: np.ndarray, tau: np.ndarray, n: int) -> float:
    """Discretely-rebalanced spot money-market numeraire
    ``B_d(T_n) = prod_{k=0}^{n-1} (1 + tau_k L_k(T_k))`` (rolls at each reset);
    ``B_d(T_0) = 1``.

    With forwards frozen at ``L(0)`` this is exactly ``1/P(0,T_n)`` (CURVE-05).
    """
    L_reset = np.asarray(L_reset, dtype=float)
    tau = np.asarray(tau, dtype=float)
    if n == 0:
        return 1.0
    return float(np.prod(1.0 + tau[:n] * L_reset[:n]))


def reinvest_factor_terminal(L_reset: np.ndarray, tau: np.ndarray, m: int, N: int) -> float:
    """``1/P(T_m,T_N) = prod_{k=m}^{N-1} (1 + tau_k L_k)`` -- the terminal
    reinvestment factor over ``[T_m, T_N]``."""
    L_reset = np.asarray(L_reset, dtype=float)
    tau = np.asarray(tau, dtype=float)
    if m >= N:
        return 1.0
    return float(np.prod(1.0 + tau[m:N] * L_reset[m:N]))

"""The load-bearing core: the LMM drift of each forward under each pricing
measure, with the correct SIGN and INDEX RANGE, plus the change-of-numeraire
bookkeeping that reconstructs one drift from another.

Three measures (all drifts are of ``dL_i/L_i``; the ``-1/2 sigma_i^2`` Ito term
is added by the log-Euler simulator, not here):

  * OWN forward measure ``Q^{i+1}`` (numeraire ``P(.,T_{i+1})``): ``L_i`` is a
    DRIFTLESS martingale -- ``drift_own(i) == 0`` -- so ``E^{Q^{i+1}}[L_i(T_i)]
    = L_i(0)``.  This is the defining LMM identity.

  * TERMINAL measure ``Q^N`` (numeraire ``P(.,T_N)``): NEGATIVE, BACKWARD sum
    ``j = i+1 .. N-1`` (EXCLUSIVE of the diagonal ``j=i``, STOPS at ``N-1``), so
    the last forward ``L_{N-1}`` is driftless.

  * SPOT-LIBOR measure ``Q^d`` (rolling money-market numeraire ``B_d``):
    POSITIVE, FORWARD sum ``j = q(t) .. i`` INCLUSIVE of the diagonal ``j=i``
    own-vol term, so EVERY live forward -- including the front one -- has a
    strictly positive drift (adversarial correction to MEAS-04).

Identities pinned here: MEAS-01..08.  The terminal (negative, backward, stop at
N-1) and spot (positive, forward, include diagonal) signs and ranges are the two
most notorious traps in LMM; MEAS-07 shows the terminal drift is the mechanical
Girsanov accumulation of the adjacent change-of-numeraire shifts, term-by-term.
"""
from __future__ import annotations

import enum

import numpy as np

__all__ = [
    "Measure",
    "drift_own",
    "drift_terminal",
    "drift_spot",
    "next_reset_index",
    "adjacent_shift",
    "terminal_drift_from_shifts",
    "drift_vector",
]


class Measure(enum.Enum):
    OWN = "own"
    TERMINAL = "terminal"
    SPOT = "spot"


def _ratio(L: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """``tau L / (1 + tau L)`` -- the bounded drift kernel, in ``(0,1)`` for
    positive forwards."""
    tL = tau * L
    return tL / (1.0 + tL)


def drift_own(i: int) -> float:
    """``L_i`` is a martingale under its own measure ``Q^{i+1}``: drift ``0``."""
    return 0.0


def drift_terminal(i: int, L, tau, sig, rho, t: float = 0.0):
    """Terminal-measure drift of ``dL_i/L_i`` under ``Q^N``:

        -sig_i * sum_{j=i+1}^{N-1} tau_j rho_ij sig_j L_j / (1 + tau_j L_j).

    ``L`` may be a single state ``(N,)`` or a path batch ``(..., N)``; ``sig`` is
    the instantaneous vol vector ``sigma_.(t)``.  ``t`` labels the evaluation
    time and is accepted for signature symmetry -- the time dependence enters
    only through ``sig``.  Returns ``0`` for ``i = N-1`` (empty backward sum)."""
    L = np.asarray(L, dtype=float)
    tau = np.asarray(tau, dtype=float)
    sig = np.asarray(sig, dtype=float)
    rho = np.asarray(rho, dtype=float)
    N = L.shape[-1]
    if i >= N - 1:
        return np.zeros(L.shape[:-1]) if L.ndim > 1 else 0.0
    j = np.arange(i + 1, N)
    ratio = _ratio(L[..., j], tau[j])
    coeff = rho[i, j] * sig[j]
    s = np.sum(ratio * coeff, axis=-1)
    return -sig[i] * s


def next_reset_index(reset_times, t: float) -> int:
    """``q(t) = min{k : T_k > t}`` -- the index of the next forward to reset."""
    reset_times = np.asarray(reset_times, dtype=float)
    return int(np.searchsorted(reset_times, t, side="right"))


def drift_spot(i: int, L, tau, sig, rho, t: float = 0.0, q: int = 0):
    """Spot-LIBOR-measure drift of ``dL_i/L_i`` under ``Q^d``:

        +sig_i * sum_{j=q(t)}^{i} tau_j rho_ij sig_j L_j / (1 + tau_j L_j),

    INCLUSIVE of the diagonal ``j=i`` (so even the front live forward drifts up).
    ``t`` labels the evaluation time (``sig`` must already be ``sigma_.(t)``; the
    live index ``q`` is passed explicitly).  Returns ``0`` if ``i < q`` (already
    reset)."""
    L = np.asarray(L, dtype=float)
    tau = np.asarray(tau, dtype=float)
    sig = np.asarray(sig, dtype=float)
    rho = np.asarray(rho, dtype=float)
    if i < q:
        return np.zeros(L.shape[:-1]) if L.ndim > 1 else 0.0
    j = np.arange(q, i + 1)
    ratio = _ratio(L[..., j], tau[j])
    coeff = rho[i, j] * sig[j]
    s = np.sum(ratio * coeff, axis=-1)
    return sig[i] * s


def adjacent_shift(i: int, k: int, L, tau, sig, rho):
    """The drift ADDED to ``dL_i/L_i`` when moving ``Q^{k+1} -> Q^k`` (adjacent
    change of numeraire):

        +sig_i tau_k rho_ik sig_k L_k / (1 + tau_k L_k)."""
    L = np.asarray(L, dtype=float)
    tau = np.asarray(tau, dtype=float)
    sig = np.asarray(sig, dtype=float)
    rho = np.asarray(rho, dtype=float)
    return sig[i] * rho[i, k] * sig[k] * _ratio(L[..., k], tau[k])


def terminal_drift_from_shifts(i: int, L, tau, sig, rho):
    """Reconstruct the terminal drift by accumulating adjacent shifts from
    ``Q^{i+1}`` (zero drift) up to ``Q^N``:

        -sum_{k=i+1}^{N-1} adjacent_shift(i, k),

    which equals :func:`drift_terminal` term-by-term (Girsanov, MEAS-07)."""
    L = np.asarray(L, dtype=float)
    N = L.shape[-1]
    if i >= N - 1:
        return np.zeros(L.shape[:-1]) if L.ndim > 1 else 0.0
    total = np.zeros(L.shape[:-1]) if L.ndim > 1 else 0.0
    for k in range(i + 1, N):
        total = total + adjacent_shift(i, k, L, tau, sig, rho)
    return -total


def drift_vector(measure: Measure, L, tau, sig, rho, t: float, reset_times) -> np.ndarray:
    """Full drift vector ``mu`` (same shape as ``L``) under ``measure``, built
    from the per-``i`` routines so signs/ranges have one source of truth.  Used
    by the simulator; forwards already reset (``i < q(t)``) get zero drift."""
    L = np.asarray(L, dtype=float)
    N = L.shape[-1]
    mu = np.zeros_like(L)
    if measure is Measure.OWN:
        return mu
    if measure is Measure.TERMINAL:
        for i in range(N - 1):
            mu[..., i] = drift_terminal(i, L, tau, sig, rho, t)
        return mu
    if measure is Measure.SPOT:
        q = next_reset_index(reset_times, t)
        for i in range(q, N):
            mu[..., i] = drift_spot(i, L, tau, sig, rho, t, q)
        return mu
    raise ValueError(f"unknown measure {measure!r}")

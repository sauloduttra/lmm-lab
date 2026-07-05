"""Instantaneous volatility term structures and the instantaneous correlation
matrix, plus the integrated (co)variance quadratic forms that feed Black and
Rebonato.

Each per-forward vol object ``voli`` exposes ``sigma(t)`` (the instantaneous
volatility of forward ``i`` as a function of calendar time ``t <= T_i``) and a
closed-form ``integrated_variance``.  The Black volatility a caplet is priced
with is the ROOT-MEAN-SQUARE integrated vol ``v_i^2 = int_0^{T_i} sigma_i(t)^2
dt`` -- NOT the terminal value ``sigma_i(T_i) sqrt(T_i)`` (identity BLACK-04).

The Rebonato ``abcd`` humped form has a genuine closed-form integrated variance
built from the primitives ``I_n(m) = int_0^T u^n e^{-mu} du``.  Those primitives
carry ``1/m^k`` factors that lose all significance as ``m -> 0`` (identity
VOL-02); every one is therefore evaluated through an ``expm1`` closed form with a
small-argument Taylor branch, so the ``c -> 0`` limit (which collapses to the
pure-polynomial integral) is recovered without cancellation.

Identities pinned here: VOL-01 (abcd closed form == quadrature), VOL-02 (the
``c ~= 0`` branch), VOL-03 (diagonal covariance == variance; the off-diagonal
obeys the WEAK Cauchy-Schwarz ``<=`` -- equality on proportional integrands, a
common not exotic case -- adversarial correction), VOL-04 (correlation validity:
PSD, unit diagonal, entries in ``[-1,1]``, NON-increasing in ``|T_i-T_j|`` and
strictly decreasing only for ``beta > 0`` -- adversarial correction).
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np

__all__ = [
    "InstVol",
    "ConstantVol",
    "PiecewiseConstVol",
    "AbcdVol",
    "integrated_variance",
    "integrated_covariance",
    "quad_integrated_covariance",
    "black_vol",
    "corr_exp",
    "corr_two_param",
    "cholesky_factor",
    "assert_valid_corr",
]


# --------------------------------------------------------------------------- #
# Stable primitives  I_n(m) = int_0^T u^n e^{-m u} du,  n = 0, 1, 2            #
# I_n(m) = T^{n+1} g_n(m T);  g_n(0) = 1/(n+1); the g_n are cancellation-free. #
# --------------------------------------------------------------------------- #
_TAYLOR_Z = 1e-3  # switch to the series below this |z| = |m T|


def _g0(z: float) -> float:
    """g0(z) = (1 - e^{-z})/z, g0(0) = 1."""
    if abs(z) < _TAYLOR_Z:
        return 1.0 - z / 2.0 + z * z / 6.0 - z ** 3 / 24.0 + z ** 4 / 120.0
    return -math.expm1(-z) / z


def _g1(z: float) -> float:
    """g1(z) = (1 - (1+z) e^{-z})/z^2, g1(0) = 1/2."""
    if abs(z) < _TAYLOR_Z:
        return 0.5 - z / 3.0 + z * z / 8.0 - z ** 3 / 30.0 + z ** 4 / 144.0
    # 1 - (1+z) e^{-z} = -expm1(-z) - z e^{-z}
    return (-math.expm1(-z) - z * math.exp(-z)) / (z * z)


def _g2(z: float) -> float:
    """g2(z) = (2 - (z^2+2z+2) e^{-z})/z^3, g2(0) = 1/3."""
    if abs(z) < _TAYLOR_Z:
        return 1.0 / 3.0 - z / 4.0 + z * z / 10.0 - z ** 3 / 36.0 + z ** 4 / 168.0
    ez = math.exp(-z)
    # 2 - (z^2+2z+2) e^{-z} = -2 expm1(-z) - 2 z e^{-z} - z^2 e^{-z}
    return (-2.0 * math.expm1(-z) - 2.0 * z * ez - z * z * ez) / (z ** 3)


def _I0(m: float, T: float) -> float:
    return T * _g0(m * T)


def _I1(m: float, T: float) -> float:
    return T * T * _g1(m * T)


def _I2(m: float, T: float) -> float:
    return T ** 3 * _g2(m * T)


# --------------------------------------------------------------------------- #
# Volatility term structures                                                  #
# --------------------------------------------------------------------------- #
class InstVol(ABC):
    """A per-forward deterministic instantaneous volatility ``sigma_i(t)`` for
    ``t in [0, reset]`` (``reset = T_i``), zero afterwards."""

    reset: float

    @abstractmethod
    def sigma(self, t: float) -> float:
        """Instantaneous volatility at calendar time ``t``."""

    @abstractmethod
    def integrated_variance(self, T: float | None = None) -> float:
        """``int_0^T sigma_i(t)^2 dt`` (default ``T = reset``)."""


class ConstantVol(InstVol):
    """Flat instantaneous vol ``sigma_i(t) = sigma`` for ``t <= reset``."""

    def __init__(self, sigma: float, reset: float):
        self.sig = float(sigma)
        self.reset = float(reset)

    def sigma(self, t: float) -> float:
        return self.sig

    def integrated_variance(self, T: float | None = None) -> float:
        T = self.reset if T is None else T
        return self.sig * self.sig * T


class PiecewiseConstVol(InstVol):
    """Piecewise-constant vol: ``sigma_i(t) = values[k]`` on ``(edges[k],
    edges[k+1]]``.  ``edges`` starts at 0 and ends at ``reset``; ``values`` has
    one entry per interval."""

    def __init__(self, edges, values, reset: float | None = None):
        self.edges = np.asarray(edges, dtype=float)
        self.values = np.asarray(values, dtype=float)
        if self.edges.size != self.values.size + 1:
            raise ValueError("len(edges) must be len(values)+1")
        if not np.all(np.diff(self.edges) > 0):
            raise ValueError("edges must be strictly increasing")
        self.reset = float(self.edges[-1]) if reset is None else float(reset)

    def sigma(self, t: float) -> float:
        if t <= self.edges[0] or t > self.edges[-1]:
            # left endpoint inclusive of the first interval; zero after reset
            if t == self.edges[0]:
                return float(self.values[0])
            if t > self.edges[-1]:
                return 0.0
        k = int(np.searchsorted(self.edges, t, side="left")) - 1
        k = min(max(k, 0), self.values.size - 1)
        return float(self.values[k])

    def integrated_variance(self, T: float | None = None) -> float:
        T = self.reset if T is None else T
        total = 0.0
        for k in range(self.values.size):
            lo = self.edges[k]
            hi = min(self.edges[k + 1], T)
            if hi <= lo:
                break
            total += self.values[k] ** 2 * (hi - lo)
        return total


class AbcdVol(InstVol):
    """Rebonato humped form ``sigma_i(t) = phi * ((a + b u) e^{-c u} + d)`` with
    ``u = reset - t`` (time to reset).

    ``a, b, c, d`` are shared shape parameters; ``phi`` is the per-forward level.
    The integrated variance has the closed form (with ``u`` substitution)

        phi^2 [ a^2 I0(2c) + 2ab I1(2c) + b^2 I2(2c)
                + 2 d (a I0(c) + b I1(c)) + d^2 T ]

    evaluated through the cancellation-free ``I_n`` primitives above, so the
    ``c -> 0`` limit reduces continuously to ``int_0^T phi^2 ((a+d)+b u)^2 du``.
    """

    def __init__(self, a: float, b: float, c: float, d: float, phi: float, reset: float):
        self.a = float(a)
        self.b = float(b)
        self.c = float(c)
        self.d = float(d)
        self.phi = float(phi)
        self.reset = float(reset)

    def sigma(self, t: float) -> float:
        u = self.reset - t
        return self.phi * ((self.a + self.b * u) * math.exp(-self.c * u) + self.d)

    def integrated_variance(self, T: float | None = None) -> float:
        T = self.reset if T is None else T
        a, b, c, d = self.a, self.b, self.c, self.d
        core = (
            a * a * _I0(2.0 * c, T)
            + 2.0 * a * b * _I1(2.0 * c, T)
            + b * b * _I2(2.0 * c, T)
            + 2.0 * d * (a * _I0(c, T) + b * _I1(c, T))
            + d * d * T
        )
        return self.phi * self.phi * core


# --------------------------------------------------------------------------- #
# Integrated variance / covariance                                            #
# --------------------------------------------------------------------------- #
def integrated_variance(voli: InstVol, T: float | None = None) -> float:
    """``v_i^2 = int_0^T sigma_i(t)^2 dt`` via the vol object's closed form."""
    return voli.integrated_variance(T)


def quad_integrated_covariance(voli: InstVol, volj: InstVol, U: float, n: int = 400) -> float:
    """Independent Gauss-Legendre quadrature of ``int_0^U sigma_i(t) sigma_j(t)
    dt`` -- the cross-check leg for VOL-01 (never touches a closed form)."""
    if U <= 0.0:
        return 0.0
    nodes, weights = np.polynomial.legendre.leggauss(n)
    t = 0.5 * U * (nodes + 1.0)
    fi = np.array([voli.sigma(float(x)) for x in t])
    fj = np.array([volj.sigma(float(x)) for x in t])
    return 0.5 * U * float(np.dot(weights, fi * fj))


def integrated_covariance(voli: InstVol, volj: InstVol, U: float) -> float:
    """``int_0^U sigma_i(t) sigma_j(t) dt``.

    The diagonal (same vol object) returns the exact closed-form
    :func:`integrated_variance` (bit-identical to VOL-03's variance leg);
    off-diagonal pairs use high-order Gauss-Legendre quadrature.  Obeys the
    WEAK Cauchy-Schwarz ``|cov| <= sqrt(var_i var_j)`` (equality on proportional
    integrands, e.g. flat vols or a common expiry).
    """
    if voli is volj:
        return integrated_variance(voli, U)
    return quad_integrated_covariance(voli, volj, U)


def black_vol(voli: InstVol, T: float | None = None) -> float:
    """RMS integrated Black vol ``v_i = sqrt(int_0^T sigma_i^2 dt)``."""
    return math.sqrt(integrated_variance(voli, T))


# --------------------------------------------------------------------------- #
# Instantaneous correlation                                                   #
# --------------------------------------------------------------------------- #
def corr_exp(reset_times: np.ndarray, beta: float) -> np.ndarray:
    """``rho_ij = exp(-beta |T_i - T_j|)``, ``beta >= 0`` (PSD kernel)."""
    if beta < 0.0:
        raise ValueError("beta must be >= 0")
    T = np.asarray(reset_times, dtype=float)
    d = np.abs(T[:, None] - T[None, :])
    return np.exp(-beta * d)


def corr_two_param(reset_times: np.ndarray, rho_inf: float, beta: float) -> np.ndarray:
    """``rho_ij = rho_inf + (1 - rho_inf) exp(-beta |T_i - T_j|)``.

    A convex combination of the all-ones matrix and the exponential kernel, so
    it is PSD for ``0 <= rho_inf <= 1``, ``beta >= 0``, and tends to ``rho_inf``
    at large separation.
    """
    if not (0.0 <= rho_inf <= 1.0):
        raise ValueError("rho_inf must be in [0, 1]")
    if beta < 0.0:
        raise ValueError("beta must be >= 0")
    return rho_inf + (1.0 - rho_inf) * corr_exp(reset_times, beta)


def cholesky_factor(rho: np.ndarray, jitter: float = 0.0) -> np.ndarray:
    """Lower-triangular ``L`` with ``L L^T = rho``.  A rank-deficient kernel
    (e.g. ``beta = 0``) needs a small ``jitter`` on the diagonal to be
    factorable."""
    rho = np.asarray(rho, dtype=float)
    if jitter:
        rho = rho + jitter * np.eye(rho.shape[0])
    return np.linalg.cholesky(rho)


def assert_valid_corr(rho: np.ndarray, eps: float = 1e-12) -> None:
    """Validate: symmetric, unit diagonal, entries in ``[-1, 1]``, and PSD
    (``min eigenvalue >= -eps``).  Kernels are only positive SEMI-definite, so
    this is the correct check (plain Cholesky can fail on the rank-1 ``beta=0``
    matrix)."""
    rho = np.asarray(rho, dtype=float)
    if not np.allclose(rho, rho.T, rtol=1e-14, atol=1e-14):
        raise AssertionError("correlation matrix is not symmetric")
    if not np.allclose(np.diag(rho), 1.0, rtol=1e-14, atol=1e-14):
        raise AssertionError("correlation matrix has non-unit diagonal")
    if np.any(rho > 1.0 + 1e-12) or np.any(rho < -1.0 - 1e-12):
        raise AssertionError("correlation entries outside [-1, 1]")
    min_eig = float(np.min(np.linalg.eigvalsh(rho)))
    if min_eig < -eps:
        raise AssertionError(f"correlation matrix not PSD (min eig {min_eig:.2e})")

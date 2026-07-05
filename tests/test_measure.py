"""Measure / drift identities: MEAS-01..08 (algebraic + own-measure MC parts;
the common-measure MC checks MEAS-05/06 live in test_simulate).

Adversarial corrections encoded here:
  * MEAS-03 -- the last-forward-driftless coefficient is compared with ``==`` so
    an IEEE -0.0 passes (never signbit inspection).
  * MEAS-04 -- the spot drift is strictly positive for EVERY live forward,
    including the front one (the diagonal j=i own-vol term), so there is no
    "beyond the first live index" special case.
  * MEAS-07 -- reconstruction is asserted with allclose (a few ULP), not exact
    equality, since sigma_i factored outside vs inside the sum differs by ULPs.
  * MEAS-08 -- freezing is a no-op on a forward's OWN caplet ONLY under Q^{i+1}
    (own drift identically 0); under Q^N a non-terminal forward has a NONZERO
    own drift, so there freezing genuinely bites.
"""
import math

import numpy as np
import pytest

from lmm.measure import (Measure, drift_own, drift_terminal, drift_spot,
                         next_reset_index, adjacent_shift,
                         terminal_drift_from_shifts, drift_vector)
from lmm.simulate import simulate_own_exact, mc_stats
from lmm.volcorr import corr_exp, corr_two_param


def _setup(N=4, L=0.08, sig=0.40, beta=0.2):
    tau = np.full(N, 1.0)
    Lv = np.full(N, L)
    sigv = np.full(N, sig)
    T = np.concatenate([[0.0], np.cumsum(tau)])
    rho = corr_two_param(T[:N], 0.4, beta)
    return tau, Lv, sigv, rho, T


# MEAS-01: own-forward martingale, exact -------------------------------------

def test_meas01_drift_own_zero_and_exact_martingale():
    assert drift_own(3) == 0.0
    rng = np.random.default_rng(0)
    L0, v = 0.05, 0.20
    n = 500_000
    Li = simulate_own_exact(1, v, L0, n, rng)
    sigma_ln = L0 * math.sqrt(math.exp(v * v) - 1.0)
    band = 4.0 * sigma_ln / math.sqrt(n)
    assert abs(np.mean(Li) - L0) <= band
    # drift_vector under OWN is identically zero (nothing to evolve/freeze)
    tau, Lv, sigv, rho, T = _setup()
    mu = drift_vector(Measure.OWN, np.tile(Lv, (10, 1)), tau, sigv, rho, 0.0, T[:4])
    assert np.all(mu == 0.0)


# MEAS-02: terminal drift is negative, backward sum, stops at N-1 ------------

def test_meas02_terminal_drift_coeff_strictly_negative():
    tau, Lv, sigv, rho, T = _setup()
    N = len(Lv)
    for i in range(N - 1):
        assert drift_terminal(i, Lv, tau, sigv, rho) < 0.0
    # and it is a backward sum: adding a forward beyond N-1 would change nothing
    # (already excluded); check the i=0 value equals the explicit sum
    i = 0
    j = np.arange(1, N)
    ratio = tau[j] * Lv[j] / (1.0 + tau[j] * Lv[j])
    explicit = -sigv[i] * np.sum(rho[i, j] * sigv[j] * ratio)
    assert drift_terminal(i, Lv, tau, sigv, rho) == pytest.approx(explicit, rel=1e-14)


# MEAS-03: last forward driftless under Q^N ---------------------------------

def test_meas03_last_forward_driftless():
    tau, Lv, sigv, rho, T = _setup()
    N = len(Lv)
    coeff = drift_terminal(N - 1, Lv, tau, sigv, rho)
    assert coeff == 0.0                                  # -0.0 == 0.0 passes
    # sign-independent: negating the whole builder cannot change 0
    assert (-1.0) * coeff == 0.0


# MEAS-04: spot drift positive for EVERY live forward incl. the front -------

def test_meas04_spot_drift_strictly_positive_including_front():
    tau, Lv, sigv, rho, T = _setup()
    N = len(Lv)
    q = next_reset_index(T[:N], 0.5)                     # front live index at t=0.5
    for i in range(q, N):
        d = drift_spot(i, Lv, tau, sigv, rho, t=0.5, q=q)
        assert d > 0.0
    # the front forward's drift equals its own diagonal term
    i = q
    own = sigv[i] ** 2 * tau[i] * Lv[i] / (1.0 + tau[i] * Lv[i])
    assert drift_spot(q, Lv, tau, sigv, rho, t=0.5, q=q) == pytest.approx(own, rel=1e-14)


def test_next_reset_index():
    T_res = np.array([0.0, 1.0, 2.0, 3.0])
    assert next_reset_index(T_res, -0.1) == 0
    assert next_reset_index(T_res, 0.0) == 1             # T_0=0 already reset
    assert next_reset_index(T_res, 0.5) == 1
    assert next_reset_index(T_res, 1.0) == 2
    assert next_reset_index(T_res, 2.5) == 3


# MEAS-07: change-of-numeraire telescoping to the terminal drift -------------

def test_meas07_terminal_drift_from_shifts():
    tau = np.full(4, 0.5)
    Lv = np.full(4, 0.05)
    sigv = np.full(4, 0.30)
    T = np.concatenate([[0.0], np.cumsum(tau)])
    rho = corr_exp(T[:4], 0.2)
    N = 4
    for i in range(N):
        direct = drift_terminal(i, Lv, tau, sigv, rho)
        recon = terminal_drift_from_shifts(i, Lv, tau, sigv, rho)
        assert np.isclose(direct, recon, rtol=1e-13, atol=1e-18)
    # each adjacent shift is strictly positive (before the leading minus)
    for i in range(N - 1):
        for k in range(i + 1, N):
            assert adjacent_shift(i, k, Lv, tau, sigv, rho) > 0.0


# MEAS-08: freezing is a no-op on the OWN caplet only under Q^{i+1} ----------

def test_meas08_own_drift_zero_but_terminal_own_drift_nonzero():
    tau, Lv, sigv, rho, T = _setup()
    N = len(Lv)
    # under Q^{i+1} every own drift is exactly 0 -> nothing to freeze
    mu_own = drift_vector(Measure.OWN, Lv, tau, sigv, rho, 0.0, T[:N])
    assert np.all(mu_own == 0.0)
    # under Q^N a non-terminal forward has a genuinely NONZERO own drift, so
    # freezing that cross term WOULD move its own caplet (the corrected insight)
    for i in range(N - 1):
        assert drift_terminal(i, Lv, tau, sigv, rho) != 0.0
    assert drift_terminal(N - 1, Lv, tau, sigv, rho) == 0.0

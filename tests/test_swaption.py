"""Swaption identities: SWPT-01..04.

Adversarial corrections encoded here:
  * SWPT-03 -- rho=I ZEROES the off-diagonal, so that check only verifies the
    diagonal; a genuine off-diagonal check needs a NON-trivial rho compared to an
    INDEPENDENT brute-force double sum.
  * SWPT-04 -- the MC must simulate the underlying forwards with their true
    state-dependent drifts and rebuild S(T_a) path-by-path; simulating S as a
    driftless GBM with vol=rebonato_vol is a tautology.
"""
import math

import numpy as np
import pytest
from scipy.optimize import brentq

from lmm.curve import discounts_from_forwards, annuity, swap_rate, swap_weights
from lmm.black import caplet, black_call
from lmm.measure import Measure
from lmm.simulate import rng_factory
from lmm.swaption import (rebonato_swaption_var, rebonato_swaption_vol,
                          black_payer_swaption, black_receiver_swaption,
                          swaption_parity_rhs, swaption_mc)
from lmm.volcorr import ConstantVol, corr_exp, integrated_covariance, black_vol


def _flat(N=4, tau_v=0.5, L=0.05, sig=0.20, beta=0.1):
    tau = np.full(N, tau_v)
    L0 = np.full(N, L)
    T = np.concatenate([[0.0], np.cumsum(tau)])
    vols = [ConstantVol(sig, reset=T[i]) for i in range(N)]
    rho = corr_exp(T[:N], beta)
    P = discounts_from_forwards(L0, tau)
    return tau, L0, T, vols, rho, P


# SWPT-01: one-period degeneracy (normalization pin) ------------------------

def test_swpt01_one_period_equals_caplet():
    tau, L0, T, vols, rho, P = _flat(N=4, sig=0.20)
    a = 2
    # Rebonato vol of the one-period swap (a,a+1) equals the caplet vol sigma_a
    rv = rebonato_swaption_vol(P, tau, L0, vols, rho, a, a + 1)
    assert rv == pytest.approx(0.20, rel=1e-12)
    # Black payer swaption price equals the caplet price
    A = annuity(P, tau, a, a + 1)
    S = swap_rate(P, tau, a, a + 1)
    Ta = T[a]
    K = 0.05
    payer = black_payer_swaption(A, S, K, rv, Ta)
    v_a = black_vol(vols[a], Ta)
    cap_price = caplet(P[a + 1], tau[a], L0[a], K, v_a)
    assert payer == pytest.approx(cap_price, rel=1e-12)


# SWPT-02: payer-receiver parity --------------------------------------------

def test_swpt02_payer_receiver_parity():
    tau, L0, T, vols, rho, P = _flat(N=6)
    a, b = 1, 5
    A = annuity(P, tau, a, b)
    S = swap_rate(P, tau, a, b)
    Ta = T[a]
    rv = rebonato_swaption_vol(P, tau, L0, vols, rho, a, b)
    for K in [0.03, 0.05, S, 0.07]:
        payer = black_payer_swaption(A, S, K, rv, Ta)
        recv = black_receiver_swaption(A, S, K, rv, Ta)
        rhs = swaption_parity_rhs(P, A, a, b, K)
        assert payer - recv == pytest.approx(rhs, rel=1e-12, abs=1e-14)
        assert rhs == pytest.approx(A * (S - K), rel=1e-12, abs=1e-14)
    # vol-independence: a different Black vol gives the same payer-receiver diff
    payer2 = black_payer_swaption(A, S, 0.05, 0.4, Ta)
    recv2 = black_receiver_swaption(A, S, 0.05, 0.4, Ta)
    assert payer2 - recv2 == pytest.approx(swaption_parity_rhs(P, A, a, b, 0.05),
                                           rel=1e-12)


# SWPT-03: rho=I diagonal collapse + independent off-diagonal check ----------

def _brute_rebonato_var(P, tau, L, vols, rho, a, b, Ta):
    """Independent double sum (recomputes weights/forwards from the curve)."""
    A = annuity(P, tau, a, b)
    S = swap_rate(P, tau, a, b)
    w = tau[a:b] * P[a + 1:b + 1] / A
    tot = 0.0
    for ii, i in enumerate(range(a, b)):
        for jj, j in enumerate(range(a, b)):
            tot += (w[ii] * w[jj] * L[i] * L[j] * rho[i, j] / S ** 2
                    * integrated_covariance(vols[i], vols[j], Ta))
    return tot


def test_swpt03_rho_identity_diagonal_collapse():
    tau, L0, T, vols, rho, P = _flat(N=5)
    a, b = 1, 5
    Ta = T[a]
    N = len(L0)
    rho_I = np.eye(N)
    full = rebonato_swaption_var(P, tau, L0, vols, rho_I, a, b)
    # direct diagonal-only sum
    A = annuity(P, tau, a, b)
    S = swap_rate(P, tau, a, b)
    w = tau[a:b] * P[a + 1:b + 1] / A
    diag = sum(w[ii] ** 2 * L0[a + ii] ** 2 / S ** 2 * integrated_covariance(vols[a + ii], vols[a + ii], Ta)
               for ii in range(b - a))
    assert full == pytest.approx(diag, rel=1e-13)


def test_swpt03_offdiagonal_vs_independent_bruteforce():
    """The complementary check the correction demands: at a NON-trivial rho the
    routine must match an independent brute-force double sum (which would expose
    an off-diagonal / weight / freezing bug that rho=I hides)."""
    tau, L0, T, vols, rho, P = _flat(N=5, beta=0.3)
    a, b = 1, 5
    Ta = T[a]
    full = rebonato_swaption_var(P, tau, L0, vols, rho, a, b)
    brute = _brute_rebonato_var(P, tau, L0, vols, rho, a, b, Ta)
    assert full == pytest.approx(brute, rel=1e-13)


# SWPT-04: Rebonato vs an honest forward-simulation MC ----------------------

def test_swpt04_rebonato_vs_mc_from_forwards():
    tau, L0, T, vols, rho, P = _flat(N=4, sig=0.20, beta=0.08)
    a, b = 1, 4
    A0 = annuity(P, tau, a, b)
    S0 = swap_rate(P, tau, a, b)
    Ta = T[a]
    K = S0                                               # ATM
    rv = rebonato_swaption_vol(P, tau, L0, vols, rho, a, b)
    reb_price = black_payer_swaption(A0, S0, K, rv, Ta)

    rng = rng_factory(2718)
    mc = swaption_mc(a, b, K, L0, tau, vols, rho, P, 120_000, rng, n_sub=12)
    # payer price within 3 MC standard errors
    assert abs(mc["payer"] - reb_price) <= 3.0 * mc["payer_se"]
    # receiver leg: ATM (K=S0) => receiver == payer up to MC noise, and MC
    # payer-receiver parity reduces to ~0 at K=S0
    assert abs(mc["receiver"] - reb_price) <= 3.0 * mc["receiver_se"]
    assert abs((mc["payer"] - mc["receiver"]) - A0 * (S0 - K)) <= 3.0 * (mc["payer_se"] + mc["receiver_se"])
    # and the implied vol error is under 100 bps
    implied = brentq(lambda vol: black_payer_swaption(A0, S0, K, vol, Ta) - mc["payer"],
                     1e-4, 3.0, xtol=1e-10)
    assert abs(rv - implied) < 0.01

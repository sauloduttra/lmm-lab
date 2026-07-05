"""Volatility / correlation identities: VOL-01..04.

Adversarial corrections encoded here:
  * VOL-02 -- the abcd integrated variance must use the cancellation-free I_n
    primitives; the naive 1/c^k form is singular as c -> 0.
  * VOL-03 -- the diagonal covariance equals the variance; the off-diagonal
    obeys the WEAK Cauchy-Schwarz (<=), with equality on proportional integrands
    (flat vols, common expiry, i==j) -- NOT a strict inequality.
  * VOL-04 -- correlation kernels are only NON-increasing in general (flat at
    beta=0 / rho_inf=1); strictly decreasing only for beta>0. PSD via min-eig,
    not Cholesky (which can fail on the rank-1 beta=0 matrix).
"""
import math

import numpy as np
import pytest
from scipy.integrate import quad

from lmm.volcorr import (ConstantVol, PiecewiseConstVol, AbcdVol,
                         integrated_variance, integrated_covariance,
                         quad_integrated_covariance, black_vol, corr_exp,
                         corr_two_param, cholesky_factor, assert_valid_corr)


# VOL-01: abcd integrated variance closed form == quadrature ----------------

def test_vol01_abcd_closed_vs_quad():
    cases = [(0.02, 0.10, 0.8, 0.05, 1.3, 2.0),
             (0.10, 0.30, 1.2, 0.08, 1.0, 2.0),
             (0.05, -0.02, 0.5, 0.10, 0.9, 3.0),
             (0.0, 0.0, 0.8, 0.18, 1.0, 1.5)]        # a=b=0 -> flat d
    for a, b, c, d, phi, T in cases:
        vol = AbcdVol(a, b, c, d, phi, reset=T)
        closed = integrated_variance(vol, T)
        num, _ = quad(lambda t: vol.sigma(t) ** 2, 0.0, T, epsabs=1e-14, epsrel=1e-14)
        assert closed == pytest.approx(num, rel=1e-12)
    # a=b=0 degenerate: integrated variance == (phi d)^2 T
    vol0 = AbcdVol(0.0, 0.0, 0.8, 0.18, 1.0, reset=1.5)
    assert integrated_variance(vol0, 1.5) == pytest.approx(0.18 ** 2 * 1.5, rel=1e-14)


def test_vol02_c_near_zero_branch_matches_polynomial_limit():
    """The STABLE closed form matches an independent quadrature at every c --
    including tiny c where the naive 1/c^k primitives lose all significance --
    and it approaches the pure-polynomial integral as c -> 0."""
    a, b, d, T = 0.02, 0.10, 0.10, 1.0
    # closed form == quadrature (both compute the true value) at every c
    for c in [1e-2, 1e-4, 1e-6, 1e-8, 1e-12]:
        vol = AbcdVol(a, b, c, d, 1.0, reset=T)
        num = quad_integrated_covariance(vol, vol, T)
        assert integrated_variance(vol, T) == pytest.approx(num, rel=1e-9)
    # continuity: as c -> 0 it tends to int ((a+d)+b u)^2 du (O(c) approach)
    poly, _ = quad(lambda u: ((a + d) + b * u) ** 2, 0.0, T, epsabs=1e-14)
    tiny = AbcdVol(a, b, 1e-10, d, 1.0, reset=T)
    assert integrated_variance(tiny, T) == pytest.approx(poly, rel=1e-6)


def test_in_primitive_limits_via_constant_and_piecewise():
    # ConstantVol integrated variance is sigma^2 T exactly
    cv = ConstantVol(0.2, reset=3.0)
    assert integrated_variance(cv, 3.0) == pytest.approx(0.04 * 3.0, rel=1e-14)
    # PiecewiseConstVol sums interval variances
    pc = PiecewiseConstVol([0.0, 1.0, 2.0], [0.20, 0.30], reset=2.0)
    assert integrated_variance(pc, 2.0) == pytest.approx(0.04 * 1.0 + 0.09 * 1.0, rel=1e-14)
    assert integrated_variance(pc, 1.5) == pytest.approx(0.04 * 1.0 + 0.09 * 0.5, rel=1e-14)


# VOL-03: covariance -- diagonal == variance, weak Cauchy-Schwarz -----------

def test_vol03_diagonal_covariance_equals_variance():
    vol = AbcdVol(0.02, 0.10, 0.8, 0.05, 1.3, reset=2.0)
    assert integrated_covariance(vol, vol, 2.0) == integrated_variance(vol, 2.0)


def test_vol03_weak_cauchy_schwarz_with_equality_cases():
    # non-proportional pair: strict inequality
    vi = AbcdVol(0.02, 0.10, 0.8, 0.05, 1.0, reset=3.0)
    vj = AbcdVol(0.05, -0.03, 0.4, 0.09, 1.0, reset=2.0)
    U = 2.0
    cov = integrated_covariance(vi, vj, U)
    bound = math.sqrt(integrated_variance(vi, U) * integrated_variance(vj, U))
    assert abs(cov) <= bound * (1.0 + 1e-12)
    assert abs(cov) < bound                              # strictly, shapes differ
    # proportional (same shape, different phi): EQUALITY
    vp1 = AbcdVol(0.02, 0.10, 0.8, 0.05, 1.0, reset=2.0)
    vp2 = AbcdVol(0.02, 0.10, 0.8, 0.05, 1.7, reset=2.0)
    covp = quad_integrated_covariance(vp1, vp2, 2.0)
    boundp = math.sqrt(integrated_variance(vp1, 2.0) * integrated_variance(vp2, 2.0))
    assert covp == pytest.approx(boundp, rel=1e-10)      # equality on proportional
    # flat vols: equality regardless of horizon
    f1, f2 = ConstantVol(0.2, reset=2.0), ConstantVol(0.35, reset=2.0)
    assert quad_integrated_covariance(f1, f2, 2.0) == pytest.approx(0.2 * 0.35 * 2.0, rel=1e-12)


# VOL-04: correlation validity ----------------------------------------------

def test_vol04_corr_valid_and_psd():
    T = np.array([0.5, 1.0, 1.5, 2.0, 3.0])
    for beta in [0.0, 0.1, 0.5, 2.0]:
        rho = corr_exp(T, beta)
        assert_valid_corr(rho)
        assert np.allclose(np.diag(rho), 1.0)
    for rho_inf in [0.0, 0.3, 1.0]:
        rho = corr_two_param(T, rho_inf, 0.4)
        assert_valid_corr(rho)


def test_vol04_monotone_non_increasing_strict_only_for_beta_pos():
    T = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    # beta > 0: strictly decreasing along row 0
    rho = corr_exp(T, 0.5)
    row = rho[0]
    assert np.all(np.diff(row) < 0.0)
    # beta == 0: flat (all ones) -- only NON-increasing, not strict
    rho0 = corr_exp(T, 0.0)
    assert np.allclose(rho0, 1.0)
    assert np.all(np.diff(rho0[0]) <= 1e-15)
    # two-param -> rho_inf at large separation
    Tfar = np.array([0.0, 100.0])
    assert corr_two_param(Tfar, 0.3, 0.5)[0, 1] == pytest.approx(0.3, abs=1e-10)
    # rho_inf == 1 -> flat
    assert np.allclose(corr_two_param(T, 1.0, 0.5), 1.0)


def test_vol04_cholesky_and_black_vol():
    T = np.array([0.5, 1.0, 1.5, 2.0])
    rho = corr_exp(T, 0.3)
    chol = cholesky_factor(rho)
    assert np.allclose(chol @ chol.T, rho, rtol=1e-12)
    # beta=0 rank-1 needs jitter to factor
    rho0 = corr_exp(T, 0.0)
    with pytest.raises(np.linalg.LinAlgError):
        cholesky_factor(rho0)
    cholesky_factor(rho0, jitter=1e-10)                  # succeeds with jitter
    # black_vol == sqrt(integrated variance)
    vol = ConstantVol(0.25, reset=2.0)
    assert black_vol(vol, 2.0) == pytest.approx(0.25 * math.sqrt(2.0), rel=1e-14)

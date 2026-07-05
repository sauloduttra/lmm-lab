"""Black-76 identities: BLACK-01..04.

Adversarial corrections encoded here:
  * BLACK-01 -- caplet-floorlet parity is vol-independent and exact; near-ATM
    (F ~ K) it is checked with a combined |LHS-RHS| <= atol + rtol|RHS| so the
    catastrophic call-put cancellation does not spuriously fail a relative tol.
  * BLACK-02 -- black_atm is the cancellation-safe F*erf(v/(2 sqrt 2)); the
    small-v expansion F v/sqrt(2 pi) is the test that a 2N(v/2)-1 impl would fail.
  * BLACK-03 -- ATM time value is O(v) (slope F/sqrt(2 pi) at v->0), not O(v^2).
  * BLACK-04 -- caplet uses RMS integrated vol; the terminal-vol shortcut
    misprices a humped abcd (but agrees for flat vol).
"""
import math

import numpy as np
import pytest

from lmm.black import (black_call, black_put, black_atm, caplet, floorlet, cap,
                       floor, implied_caplet_vol, strip_caplet_vols,
                       cap_floor_parity_rhs, norm_cdf)
from lmm.curve import discounts_from_forwards, annuity, swap_rate
from lmm.volcorr import AbcdVol, ConstantVol, black_vol, integrated_variance

_SQRT2PI = math.sqrt(2.0 * math.pi)


# BLACK-01: caplet-floorlet parity ------------------------------------------

def test_black01_call_put_parity_vol_independent():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        F = rng.uniform(0.001, 0.15)
        K = rng.uniform(0.001, 0.15)
        v = rng.uniform(0.01, 1.5)
        lhs = black_call(F, K, v) - black_put(F, K, v)
        assert abs(lhs - (F - K)) <= 1e-14 + 1e-13 * abs(F - K)


def test_black01_parity_exact_at_atm():
    for v in [0.05, 0.2, 0.8, 1.5]:
        F = 0.05
        assert black_call(F, F, v) - black_put(F, F, v) == pytest.approx(0.0, abs=1e-14)
    # discounted caplet-floorlet == P tau (F-K)
    F, K, v = 0.05, 0.04, 0.22
    P_pay, tau_i = 0.95, 0.5
    lhs = caplet(P_pay, tau_i, F, K, v) - floorlet(P_pay, tau_i, F, K, v)
    assert lhs == pytest.approx(P_pay * tau_i * (F - K), rel=1e-13)


# BLACK-02: cancellation-safe ATM form --------------------------------------

def test_black02_atm_matches_general_over_realistic_vols():
    for F in [0.02, 0.05, 0.10]:
        for v in [3e-3, 1e-2, 0.1, 0.5, 1.5, 3.0]:
            assert black_atm(F, v) == pytest.approx(black_call(F, F, v), rel=1e-13)
            assert black_atm(F, v) == pytest.approx(F * math.erf(v / (2 * math.sqrt(2))), rel=1e-13)


def test_black02_small_v_expansion():
    """The guard that fails for a 2N(v/2)-1 implementation: F*erf(...) matches
    the F v/sqrt(2 pi) expansion down to tiny v."""
    F = 0.05
    for v in [1e-4, 1e-6, 1e-8]:
        assert black_atm(F, v) == pytest.approx(F * v / _SQRT2PI, rel=1e-4)


# BLACK-03: vol limits & O(v) ATM scaling -----------------------------------

def test_black03_intrinsic_limit_and_monotonicity():
    F, K = 0.05, 0.04
    assert black_call(F, K, 0.0) == pytest.approx(max(F - K, 0.0), abs=1e-12)
    assert black_call(F, 0.06, 0.0) == pytest.approx(0.0, abs=1e-12)
    # strictly increasing in v where vega is non-negligible: use ATM (deep-ITM
    # at tiny v has vega ~ 0, so its increments vanish into float noise).
    vs = np.linspace(1e-3, 2.0, 200)
    vals = [black_call(0.05, 0.05, v) for v in vs]
    assert np.all(np.diff(vals) > 0.0)
    atm = [black_atm(0.05, v) for v in vs]
    assert np.all(np.diff(atm) > 0.0)


def test_black03_atm_time_value_is_O_v():
    F = 0.05
    v0 = 1e-4
    slope = (black_atm(F, v0 + 1e-6) - black_atm(F, v0 - 1e-6)) / (2e-6)
    assert slope == pytest.approx(F / _SQRT2PI, rel=1e-4)
    # value scales linearly: black_atm / v -> F/sqrt(2 pi)
    assert black_atm(F, 1e-5) / 1e-5 == pytest.approx(F / _SQRT2PI, rel=1e-3)


# BLACK-04: RMS integrated vol, not terminal vol ----------------------------

def test_black04_rms_vs_terminal_vol():
    vol = AbcdVol(0.10, 0.30, 1.2, 0.08, 1.0, reset=2.0)
    Ti = 2.0
    v_rms = black_vol(vol, Ti)                            # sqrt(int sigma^2)
    sig_bar = math.sqrt(integrated_variance(vol, Ti) / Ti)
    P_pay, tau_i, F, K = 0.9, 0.5, 0.05, 0.05
    # RMS vol and its constant equivalent give the same caplet
    assert caplet(P_pay, tau_i, F, K, v_rms) == \
        pytest.approx(caplet(P_pay, tau_i, F, K, sig_bar * math.sqrt(Ti)), rel=1e-13)
    # the terminal-vol shortcut sig(T_i) sqrt(T_i) mis-prices a humped abcd
    v_term = vol.sigma(Ti) * math.sqrt(Ti)
    mis = abs(caplet(P_pay, tau_i, F, K, v_rms) - caplet(P_pay, tau_i, F, K, v_term))
    assert mis > 1e-6
    # for FLAT vol the terminal shortcut AGREES (sig(T_i) == sig_bar)
    flat = ConstantVol(0.22, reset=2.0)
    vf = black_vol(flat, Ti)
    assert vf == pytest.approx(flat.sigma(Ti) * math.sqrt(Ti), rel=1e-14)


# implied vol / stripping / cap-floor parity --------------------------------

def test_implied_caplet_vol_roundtrip():
    P_pay, tau_i, F, K, v = 0.93, 0.5, 0.05, 0.045, 0.24
    price = caplet(P_pay, tau_i, F, K, v)
    v_back = implied_caplet_vol(price, P_pay, tau_i, F, K)
    assert v_back == pytest.approx(v, rel=1e-10)


def test_strip_caplet_vols_roundtrip():
    L = np.array([0.03, 0.035, 0.04, 0.045, 0.05])
    tau = np.full(5, 0.5)
    P = discounts_from_forwards(L, tau)
    K = 0.04
    true_vols = np.array([np.nan, 0.25, 0.23, 0.21, 0.20])
    # build cumulative cap quotes from the true per-caplet vols
    cap_quotes = np.zeros(5)
    running = 0.0
    for k in range(1, 5):
        running += caplet(P[k + 1], tau[k], L[k], K, true_vols[k])
        cap_quotes[k] = running
    stripped = strip_caplet_vols(cap_quotes, P, tau, L, K)
    assert np.allclose(stripped[1:], true_vols[1:], rtol=1e-8)


def test_cap_floor_parity():
    L = np.array([0.03, 0.035, 0.04, 0.045, 0.05, 0.055])
    tau = np.full(6, 0.5)
    P = discounts_from_forwards(L, tau)
    v = np.full(6, 0.22)
    K = 0.042
    a, b = 0, 6
    A = annuity(P, tau, a, b)
    cap_val = cap(P, tau, L, K, v, exclude_first=True)
    floor_val = floor(P, tau, L, K, v, exclude_first=True)
    # exclude_first drops period 0 from BOTH; compare on the same periods via
    # the swap value over [T_1, T_6]
    A1 = annuity(P, tau, 1, 6)
    rhs = cap_floor_parity_rhs(P, A1, 1, 6, K)
    assert cap_val - floor_val == pytest.approx(rhs, rel=1e-12)

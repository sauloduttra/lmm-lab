"""Curve / swap-algebra identities: CURVE-01..05.

Adversarial corrections encoded here:
  * CURVE-01 -- the round-trip is direction-asymmetric: P->L->P is machine-clean
    (rtol 1e-14) but L->P->L carries a catastrophic P_i/P_{i+1}-1 cancellation
    for small tau_i L_i, so that leg is checked ABSOLUTELY (atol), not relatively.
  * CURVE-03 -- weights-sum-to-1 and S = weighted-forward-sum hold
    UNCONDITIONALLY; the convex bracket min L <= S <= max L holds only when every
    spanned discount factor is positive (it breaks at the arbitrage boundary).
"""
import numpy as np
import pytest

from lmm.curve import (TenorStructure, forwards_from_discounts,
                       discounts_from_forwards, annuity, swap_rate, swap_weights,
                       floating_leg_pv, spot_numeraire_factor,
                       reinvest_factor_terminal)


def test_tenor_structure_validation():
    ts = TenorStructure(np.array([0.0, 0.5, 1.0, 1.5, 2.0]))
    assert ts.N == 4
    assert np.allclose(ts.tau, 0.5)
    assert np.allclose(ts.reset_times, [0.0, 0.5, 1.0, 1.5])
    assert np.allclose(ts.pay_times, [0.5, 1.0, 1.5, 2.0])
    with pytest.raises(ValueError):
        TenorStructure(np.array([0.0, 1.0, 1.0]))       # not strictly increasing
    with pytest.raises(ValueError):
        TenorStructure(np.array([-0.1, 1.0]))           # T_0 < 0


# CURVE-01: round-trip bijection, asymmetric conditioning -------------------

def test_curve01_P_to_L_to_P_machine_clean():
    rng = np.random.default_rng(0)
    tau = rng.uniform(0.25, 1.0, size=10)
    for _ in range(200):
        L = rng.uniform(0.01, 0.30, size=10)          # well-conditioned rates
        P = discounts_from_forwards(L, tau)
        L2 = forwards_from_discounts(P, tau)
        P2 = discounts_from_forwards(L2, tau)
        assert np.allclose(P2, P, rtol=1e-14, atol=0.0)


def test_curve01_L_to_P_to_L_absolute():
    """The L->P->L leg is ill-conditioned for small tau*L (P_i/P_{i+1}-1
    cancellation); assert ABSOLUTE error, which stays ~1e-15 even at L=1e-6."""
    rng = np.random.default_rng(1)
    tau = rng.uniform(0.25, 1.0, size=8)
    for _ in range(200):
        L = rng.uniform(1e-6, 0.30, size=8)
        P = discounts_from_forwards(L, tau)
        L2 = forwards_from_discounts(P, tau)
        assert np.max(np.abs(L2 - L)) <= 1e-13         # absolute, not relative


def test_curve01_discount_recurrence():
    """The per-step recurrence P[i+1] = P[i]/(1+tau_i L_i) -- an independent
    check of the recursion, not a rewrite of the cumprod closed form."""
    tau = np.array([0.5, 0.5, 1.0, 0.25])
    L = np.array([0.03, 0.04, 0.05, 0.02])
    P = discounts_from_forwards(L, tau)
    assert P[0] == 1.0
    for i in range(L.size):
        assert P[i + 1] == pytest.approx(P[i] / (1.0 + tau[i] * L[i]), rel=1e-14)


# CURVE-02: floating-leg telescope ------------------------------------------

def test_curve02_floating_leg_telescope():
    rng = np.random.default_rng(2)
    tau = rng.uniform(0.25, 1.0, size=12)
    for _ in range(100):
        L = rng.uniform(0.01, 0.20, size=12)
        P = discounts_from_forwards(L, tau)
        for a, b in [(0, 12), (2, 7), (5, 11)]:
            lhs = P[a] - P[b]
            rhs = floating_leg_pv(P, tau, L, a, b)
            assert abs(lhs - rhs) <= 1e-14 + 1e-13 * abs(P[a])


# CURVE-03: swap = convex combination (algebra unconditional, bracket not) --

def test_curve03_weights_and_weighted_sum_unconditional():
    L = np.array([0.04, 0.045, 0.05, 0.048, 0.052, 0.055, 0.05, 0.047])
    tau = np.full(8, 0.5)
    P = discounts_from_forwards(L, tau)
    a, b = 1, 6
    w = swap_weights(P, tau, a, b)
    S = swap_rate(P, tau, a, b)
    assert abs(w.sum() - 1.0) <= 1e-13
    assert abs(S - np.sum(w * L[a:b])) <= 1e-13 * abs(S)
    assert L[a:b].min() <= S <= L[a:b].max()           # bracket holds (all P>0)


def test_curve03_bracket_breaks_at_negative_rate_boundary():
    """Adversarial: with forwards past the arbitrage boundary L_i <= -1/tau_i a
    weight goes negative, a discount factor turns non-positive, and the bracket
    is (correctly) allowed to fail -- while the algebra still holds."""
    tau = np.array([1.0, 1.0, 1.0])
    L = np.array([-1.846, -0.240, -1.939])
    P = discounts_from_forwards(L, tau)
    a, b = 0, 3
    w = swap_weights(P, tau, a, b)
    S = swap_rate(P, tau, a, b)
    assert abs(w.sum() - 1.0) <= 1e-12                 # still sums to 1
    assert abs(S - np.sum(w * L[a:b])) <= 1e-12 * abs(S)  # still weighted sum
    assert np.any(P[a + 1:b + 1] <= 0.0)               # a discount factor <= 0
    assert np.any(w < 0.0)                              # a weight is negative
    assert not (L[a:b].min() <= S <= L[a:b].max())     # bracket violated


# CURVE-04: single-period swap == forward -----------------------------------

def test_curve04_single_period_swap_equals_forward():
    L = np.array([0.04, 0.045, 0.05, 0.048, 0.052, 0.055, 0.05, 0.047])
    tau = np.full(8, 0.5)
    P = discounts_from_forwards(L, tau)
    for a in range(7):
        assert swap_rate(P, tau, a, a + 1) == pytest.approx(L[a], rel=1e-12)
        # exact sub-identity; the P_a-P_{a+1} subtraction of two O(1) discounts
        # loses ~1.5 digits, so machine-zero here is ~1e-15, not 1e-16
        assert abs((P[a] - P[a + 1]) - tau[a] * P[a + 1] * L[a]) <= 1e-15


# CURVE-05: frozen spot numeraire reprices zeros ----------------------------

def test_curve05_frozen_spot_numeraire_reprices_zeros():
    L = np.array([0.03, 0.04, 0.05, 0.045, 0.06])
    tau = np.array([0.5, 0.5, 1.0, 0.5, 0.25])
    P = discounts_from_forwards(L, tau)
    for n in range(len(L) + 1):
        Bd = spot_numeraire_factor(L, tau, n)
        assert 1.0 / Bd == pytest.approx(P[n], rel=1e-13)
    # negative-but-arb-free forward still fine (1+tau L > 0)
    Ln = np.array([-0.01, 0.02, 0.03])
    taun = np.array([0.5, 0.5, 0.5])
    Pn = discounts_from_forwards(Ln, taun)
    assert 1.0 / spot_numeraire_factor(Ln, taun, 3) == pytest.approx(Pn[3], rel=1e-13)


def test_reinvest_factor_terminal_is_inverse_bond():
    L = np.array([0.03, 0.04, 0.05, 0.045, 0.06])
    tau = np.array([0.5, 0.5, 1.0, 0.5, 0.25])
    P = discounts_from_forwards(L, tau)
    N = len(L)
    for m in range(N + 1):
        # 1/P(T_m,T_N) with frozen forwards == P(0,T_m)/P(0,T_N)
        rf = reinvest_factor_terminal(L, tau, m, N)
        assert rf == pytest.approx(P[m] / P[N], rel=1e-13)

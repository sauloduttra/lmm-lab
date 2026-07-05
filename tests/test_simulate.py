"""Monte-Carlo identities: MEAS-05 (spot reprices zeros), MEAS-06 (measure
invariance -- the flagship), the MEAS-02/03 MC drift-direction probes, and
SIM-01/02 (scheme exactness, O(dt) bias, variance reduction).

Adversarial corrections encoded here:
  * MEAS-05 -- the n=1 zero is exact to machine precision (L_0 is fixed at t=0),
    so it is checked absolutely, not via a z-band.
  * MEAS-06 -- every leg is deflated by the numeraire at the ACTUAL payment date
    T_{i+1} (B_d(T_{i+1}) spot, P(T_{i+1},T_N) terminal); mis-deflating to T_N is
    a ~10-sigma false bias.
  * SIM-01 -- own-measure single-step log-Euler is EXACT; the O(dt) drift bias is
    probed with plain EULER (predictor-corrector removes the leading term), and
    the caplet is compared to Black only AFTER correct numeraire deflation.
  * SIM-02 -- the >=1.5 variance-reduction factor is an ATM claim.
"""
import math

import numpy as np
import pytest

from lmm.curve import discounts_from_forwards
from lmm.black import caplet
from lmm.measure import Measure
from lmm.simulate import (rng_factory, simulate_joint, simulate_own_exact,
                          reprice_zeros_mc, terminal_expectation_mc,
                          price_caplet_mc, spot_numeraire_path, mc_stats)
from lmm.volcorr import ConstantVol, corr_exp, black_vol


def _flat_setup(N=3, tau_v=0.5, L=0.05, sig=0.20, beta=0.3):
    tau = np.full(N, tau_v)
    L0 = np.full(N, L)
    T = np.concatenate([[0.0], np.cumsum(tau)])
    vols = [ConstantVol(sig, reset=T[i]) for i in range(N)]
    rho = corr_exp(T[:N], beta)
    P = discounts_from_forwards(L0, tau)
    return tau, L0, T, vols, rho, P


# MEAS-05: spot numeraire reprices zeros -------------------------------------

def test_meas05_spot_reprices_zeros():
    tau, L0, T, vols, rho, P = _flat_setup(N=3)
    rng = rng_factory(2024)
    sim = simulate_joint(Measure.SPOT, L0, tau, vols, rho, n_sub=16,
                         n_paths=60_000, rng=rng, scheme="predictor_corrector")
    # n=1 is deterministic (L_0 fixed at t=0): exact
    st1 = reprice_zeros_mc(sim, 1, target=P[1])
    assert abs(st1["mean"] - P[1]) <= 1e-12
    # n=2,3 within a 4-sigma band
    for n in (2, 3):
        st = reprice_zeros_mc(sim, n, target=P[n])
        assert abs(st["z"]) <= 4.0
    # the wrong (terminal) drift+numeraire pairing breaks it loudly at high vol
    tau2, L2, T2, vols2, rho2, P2 = _flat_setup(N=3, sig=0.60)
    rng = rng_factory(2024)
    bad = simulate_joint(Measure.TERMINAL, L2, tau2, vols2, rho2, n_sub=16,
                         n_paths=80_000, rng=rng)
    stbad = reprice_zeros_mc(bad, 3, target=P2[3])
    assert abs(stbad["z"]) > 4.5


# MEAS-06: measure invariance of the caplet (the flagship) -------------------

def test_meas06_measure_invariance_flagship():
    tau, L0, T, vols, rho, P = _flat_setup(N=4)
    K, i = 0.05, 1
    v_i = black_vol(vols[i], T[i])
    black_price = caplet(P[i + 1], tau[i], L0[i], K, v_i)

    rng = rng_factory(11)
    own = price_caplet_mc(Measure.OWN, i, K, L0, tau, vols, rho, P, 80_000, rng,
                          control_variate=True)
    rng = rng_factory(12)
    spot = price_caplet_mc(Measure.SPOT, i, K, L0, tau, vols, rho, P, 80_000, rng,
                           n_sub=16)
    rng = rng_factory(13)
    term = price_caplet_mc(Measure.TERMINAL, i, K, L0, tau, vols, rho, P, 80_000, rng,
                           n_sub=16)
    for leg in (own, spot, term):
        assert abs(leg["mean"] - black_price) <= 4.0 * leg["se"]


def test_meas06_wrong_payment_index_is_a_false_bias():
    """Deflating the T_{i+1}-paid caplet by the terminal numeraire (P(T_N,T_N)=1)
    instead of P(T_{i+1},T_N) produces a large spurious bias -- the payment-index
    trap."""
    tau, L0, T, vols, rho, P = _flat_setup(N=4)
    K, i = 0.05, 1
    v_i = black_vol(vols[i], T[i])
    black_price = caplet(P[i + 1], tau[i], L0[i], K, v_i)
    rng = rng_factory(5)
    sim = simulate_joint(Measure.TERMINAL, L0, tau, vols, rho, n_sub=16,
                         n_paths=80_000, rng=rng)
    Li = sim["L_reset"][:, i]
    payoff = tau[i] * np.maximum(Li - K, 0.0)
    wrong = mc_stats(P[len(tau)] * payoff)               # deflator wrongly == 1
    z_wrong = (wrong["mean"] - black_price) / wrong["se"]
    assert abs(z_wrong) > 8.0


# MEAS-02 / MEAS-03: terminal drift direction (MC) --------------------------

def test_meas02_meas03_terminal_drift_direction():
    N = 4
    tau = np.full(N, 1.0)
    L0 = np.full(N, 0.08)
    T = np.concatenate([[0.0], np.cumsum(tau)])
    vols = [ConstantVol(0.40, reset=T[i]) for i in range(N)]
    rho = corr_exp(T[:N], 0.15)
    rng = rng_factory(99)
    sim = simulate_joint(Measure.TERMINAL, L0, tau, vols, rho, n_sub=12,
                         n_paths=60_000, rng=rng)
    # i=1,2 evolve and drift strictly DOWN under Q^N
    for i in (1, 2):
        st = terminal_expectation_mc(sim, i, target=L0[i])
        assert st["z"] <= -3.0
    # last forward is driftless -> within band
    st_last = terminal_expectation_mc(sim, N - 1, target=L0[N - 1])
    assert abs(st_last["z"]) <= 4.0


# SIM-01: scheme exactness and O(dt) bias -----------------------------------

def test_sim01_own_measure_exact_at_any_dt():
    """Own-measure log-Euler is EXACT (only sampling noise): the caplet matches
    Black at n_sub=1 AND at a finer grid -- there is no discretization error to
    shrink (unlike a common measure)."""
    tau, L0, T, vols, rho, P = _flat_setup(N=3)
    K, i = 0.05, 1
    v_i = black_vol(vols[i], T[i])
    black_price = caplet(P[i + 1], tau[i], L0[i], K, v_i)
    for n_sub in (1, 4):
        rng = rng_factory(1)
        sim = simulate_joint(Measure.OWN, L0, tau, vols, rho, n_sub=n_sub,
                             n_paths=80_000, rng=rng)
        Li = sim["L_reset"][:, i]
        st = mc_stats(P[i + 1] * tau[i] * np.maximum(Li - K, 0.0))
        assert abs(st["mean"] - black_price) <= 4.0 * st["se"]


def test_sim01_predictor_corrector_no_systematic_bias():
    """The predictor-corrector removes the leading O(dt) drift term, so under
    Q^N (with correct payment-date deflation, where Black is the exact target)
    the seed-averaged caplet bias is consistent with zero."""
    N = 4
    tau = np.full(N, 1.0)
    L0 = np.full(N, 0.08)
    T = np.concatenate([[0.0], np.cumsum(tau)])
    vols = [ConstantVol(0.40, reset=T[i]) for i in range(N)]
    rho = corr_exp(T[:N], 0.15)
    P = discounts_from_forwards(L0, tau)
    K, i = 0.08, 1
    black_price = caplet(P[i + 1], tau[i], L0[i], K, black_vol(vols[i], T[i]))

    biases, ses = [], []
    for seed in range(6):
        rng = rng_factory(seed)
        r = price_caplet_mc(Measure.TERMINAL, i, K, L0, tau, vols, rho, P,
                            40_000, rng, n_sub=8, scheme="predictor_corrector")
        biases.append(r["mean"] - black_price)
        ses.append(r["se"])
    mean_bias = float(np.mean(biases))
    se_of_mean = math.sqrt(sum(s * s for s in ses)) / len(ses)
    assert abs(mean_bias) <= 4.0 * se_of_mean


# SIM-02: control-variate / antithetic variance reduction (ATM) -------------

def test_sim02_control_variate_and_antithetic_atm():
    L0_i, v = 0.05, 0.30
    K = 0.05                                             # ATM
    P_pay, tau_i = 0.95, 0.5
    n = 60_000

    def own_caplet(control_variate, antithetic, seed):
        rng = rng_factory(seed)
        return price_caplet_mc(Measure.OWN, 1, K, [0.0, L0_i, 0.0],
                               np.array([0.5, tau_i, 0.5]),
                               [ConstantVol(v, 0.5), ConstantVol(v, 0.5), ConstantVol(v, 1.5)],
                               np.eye(3), [1.0, P_pay, 0.9, 0.85], n, rng,
                               control_variate=control_variate, antithetic=antithetic)

    plain = own_caplet(False, False, 3)
    cv = own_caplet(True, False, 3)
    anti = own_caplet(False, True, 3)
    # unbiased: same means within a few se
    assert abs(cv["mean"] - plain["mean"]) <= 4.0 * plain["se"]
    assert abs(anti["mean"] - plain["mean"]) <= 4.0 * plain["se"]
    # control variate reduces variance by >=1.5x at ATM
    assert (plain["se"] / cv["se"]) ** 2 >= 1.5
    # antithetic (with the correctly-PAIRED SE) also reduces variance at ATM;
    # a naive i.i.d. SE would be blind to the negative pairing correlation
    assert anti["se"] < plain["se"]
    assert (plain["se"] / anti["se"]) ** 2 >= 1.2

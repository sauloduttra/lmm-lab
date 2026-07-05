"""Rebonato's swaption-vol approximation, its exact one-period degeneracy, and
a check against an honest forward-simulation Monte Carlo.

    PYTHONPATH=. python examples/rebonato_swaption.py
"""
import math

import numpy as np
from scipy.optimize import brentq

from lmm import (ConstantVol, annuity, black_payer_swaption, black_vol, caplet,
                 corr_exp, discounts_from_forwards, rebonato_swaption_vol,
                 rng_factory, swap_rate, swaption_mc)

N = 4
tau = np.full(N, 0.5)
L0 = np.full(N, 0.05)
T = np.cumsum(np.r_[0.0, tau])
vols = [ConstantVol(0.20, reset=T[i]) for i in range(N)]
rho = corr_exp(T[:N], 0.08)
P = discounts_from_forwards(L0, tau)

# ---- one-period degeneracy: Rebonato vol == caplet vol EXACTLY --------------
a = 2
rv1 = rebonato_swaption_vol(P, tau, L0, vols, rho, a, a + 1)
print("One-period swaption (a, a+1) == caplet:")
print(f"  Rebonato vol = {rv1:.15f}   caplet vol sigma_a = 0.20")
A1 = annuity(P, tau, a, a + 1)
S1 = swap_rate(P, tau, a, a + 1)
payer1 = black_payer_swaption(A1, S1, 0.05, rv1, T[a])
cap1 = caplet(P[a + 1], tau[a], L0[a], 0.05, black_vol(vols[a], T[a]))
print(f"  payer swaption = {payer1:.12f}   caplet = {cap1:.12f}\n")

# ---- multi-period: Rebonato vs an honest forward-simulation MC --------------
a, b = 1, 4
A0 = annuity(P, tau, a, b)
S0 = swap_rate(P, tau, a, b)
K = S0                                                     # ATM
rv = rebonato_swaption_vol(P, tau, L0, vols, rho, a, b)
reb_price = black_payer_swaption(A0, S0, K, rv, T[a])

rng = rng_factory(2718)
mc = swaption_mc(a, b, K, L0, tau, vols, rho, P, 200_000, rng, n_sub=12)
implied = brentq(lambda vol: black_payer_swaption(A0, S0, K, vol, T[a]) - mc["payer"],
                 1e-4, 3.0, xtol=1e-10)

print(f"1x{b - a} payer swaption (a={a}, b={b}), ATM K = S0 = {S0:.6f}:")
print(f"  Rebonato vol      = {rv:.6f}")
print(f"  Rebonato price    = {reb_price:.9f}")
print(f"  MC price (fwd sim)= {mc['payer']:.9f}  +/- {mc['payer_se']:.2e}")
print(f"  MC-implied vol    = {implied:.6f}   (|Rebonato - MC| = {abs(rv - implied) * 1e4:.1f} bps)")

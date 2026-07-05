"""Curve algebra + Black caplets on a flat 5% / 20% semiannual tenor.

Shows the discount<->forward bijection, the annuity-weighted swap rate, an
ATM caplet reproduced from the self-computable golden, and the cap-floor ==
swap-value parity.

    PYTHONPATH=. python examples/caplets_and_curve.py
"""
import numpy as np

from lmm import (ConstantVol, annuity, black_vol, cap, cap_floor_parity_rhs,
                 caplet, discounts_from_forwards, floor, forwards_from_discounts,
                 swap_rate)

N = 8
tau = np.full(N, 0.5)
L0 = np.full(N, 0.05)
P = discounts_from_forwards(L0, tau)                       # P(0,T_n) = 1.025^-n
vols = [ConstantVol(0.20, reset=t) for t in np.cumsum(np.r_[0.0, tau])[:N]]
T = np.cumsum(np.r_[0.0, tau])

print("Flat 5% forwards, 20% flat vol, semiannual (tau = 0.5)\n")
print("  n |   T_n |     P(0,T_n) |   v_n (RMS) |   ATM caplet")
print("----+-------+--------------+-------------+-------------")
for i in range(1, N):
    v_i = black_vol(vols[i], T[i])
    c = caplet(P[i + 1], tau[i], L0[i], 0.05, v_i)
    print(f" {i:2d} | {T[i]:4.1f}  | {P[i]:12.9f} | {v_i:11.6f} | {c:.9f}")

# the self-computable golden: caplet on L_2 == 0.001849205311682837
v2 = black_vol(vols[2], T[2])
c2 = caplet(P[3], tau[2], L0[2], 0.05, v2)
print(f"\ngolden  caplet(L_2, ATM) = {c2:.18f}")
print(f"        expected          = 0.001849205311682837")

# swap rate is the annuity-weighted average of forwards (flat -> 5%-ish)
a, b = 1, 6
S = swap_rate(P, tau, a, b)
print(f"\nforward swap rate S(1,6)  = {S:.9f}  (annuity-weighted mean of forwards)")

# cap - floor == payer swap value over the same periods
K = 0.05
A = annuity(P, tau, 1, N)
cap_val = cap(P, tau, L0, K, np.full(N, 0.20))
floor_val = floor(P, tau, L0, K, np.full(N, 0.20))
rhs = cap_floor_parity_rhs(P, A, 1, N, K)
print(f"\ncap - floor               = {cap_val - floor_val:+.9e}")
print(f"(P_1 - P_N) - K*A         = {rhs:+.9e}   (payer-swap value, exact)")

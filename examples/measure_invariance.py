"""The flagship: one caplet, three measures, one price.

The caplet on L_i (payoff tau_i (L_i(T_i)-K)^+ paid at T_{i+1}) is priced
  (a) by the Black-76 closed form under its own forward measure Q^{i+1};
  (b) by Monte Carlo under the spot-LIBOR measure Q^d (POSITIVE forward-sum
      drift), deflating by B_d(T_{i+1});
  (c) by Monte Carlo under the terminal measure Q^N (NEGATIVE backward-sum
      drift), deflating by P(T_{i+1},T_N).
Two opposite-sign drifts, two different numeraires, one number.

    PYTHONPATH=. python examples/measure_invariance.py
"""
import numpy as np

from lmm import (ConstantVol, Measure, black_vol, caplet, corr_exp,
                 discounts_from_forwards, price_caplet_mc, rng_factory)

N = 4
tau = np.full(N, 0.5)
L0 = np.full(N, 0.05)
T = np.cumsum(np.r_[0.0, tau])
vols = [ConstantVol(0.20, reset=T[i]) for i in range(N)]
rho = corr_exp(T[:N], 0.3)
P = discounts_from_forwards(L0, tau)

i, K = 1, 0.05
v_i = black_vol(vols[i], T[i])
black_price = caplet(P[i + 1], tau[i], L0[i], K, v_i)

rng = rng_factory(11)
own = price_caplet_mc(Measure.OWN, i, K, L0, tau, vols, rho, P, 200_000, rng,
                      control_variate=True)
rng = rng_factory(12)
spot = price_caplet_mc(Measure.SPOT, i, K, L0, tau, vols, rho, P, 200_000, rng, n_sub=16)
rng = rng_factory(13)
term = price_caplet_mc(Measure.TERMINAL, i, K, L0, tau, vols, rho, P, 200_000, rng, n_sub=16)

print(f"Caplet on L_{i} (reset T_{i}={T[i]}, pays T_{i+1}={T[i+1]}), ATM K={K}\n")
print("  method              |        price |         SE |      z vs Black")
print("----------------------+--------------+------------+----------------")
print(f"  {f'Black-76 (Q^{i+1})':19s} | {black_price:.9f} |        --- |       ---")
for name, r in [("MC spot   (Q^d)", spot), ("MC terminal (Q^N)", term),
                ("MC own+CV (Q^{i+1})", own)]:
    z = (r["mean"] - black_price) / r["se"]
    print(f"  {name:19s} | {r['mean']:.9f} | {r['se']:.2e} |    {z:+.2f}")

print("\nThe spot drift is POSITIVE (forward sum, incl. diagonal); the terminal")
print("drift is NEGATIVE (backward sum, last forward driftless). Same price.")

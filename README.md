# lmm-lab

**The LIBOR Market Model (BGM) from first principles** in pure Python +
NumPy/SciPy. The lognormal forward-LIBOR dynamics under every relevant measure,
Black-76 caplets, the Rebonato `abcd` volatility surface and PSD correlation, a
measure-consistent Monte-Carlo engine, and Rebonato swaptions — every formula
derived from its definition and pinned by an algebraic identity, **no rates
library underneath**.

The discrete-tenor, market-observable cousin of the HJM instantaneous-forward
framework, and the far end of the portfolio's rates pillar:
[`tvm-lab`](https://github.com/sauloduttra/tvm-lab) →
[`fixedalt-lab`](https://github.com/sauloduttra/fixedalt-lab) →
[`shortrate-lab`](https://github.com/sauloduttra/shortrate-lab) →
[`g2pp-lab`](https://github.com/sauloduttra/g2pp-lab) →
[`hjm-lab`](https://github.com/sauloduttra/hjm-lab) → **LMM**.

**49/49 tests** verifying algebraic identities.

```
$ pytest tests/
=========================== 49 passed in 14s ============================
```

> Every mathematical identity in this repo was **adversarially verified by a
> multi-agent workflow before a line of code was written**. 28 identities were
> independently designed (three angles), synthesized, then attacked by one
> refutation agent each — **12 of 28 had a subtle error corrected**. Then the
> finished code was reviewed by a second adversarial workflow (four dimensions),
> **10 of 12 findings confirmed and applied**. Examples: the spot-LIBOR drift is
> strictly positive for **every** live forward — the `j=i` diagonal own-vol term
> means even the front forward drifts up (not "only beyond the first index"); the
> at-the-money Black value must be `F·erf(v/2√2)`, not `F·(2N(v/2)−1)`, which
> reintroduces the cancellation it claims to guard; and the flagship caplet must
> be deflated by the numeraire at its **actual payment date** `T_{i+1}` — a
> payment-index off-by-one masquerades as a ~10σ discretization "bias." See "How
> this was built."

## Why this exists

The LIBOR Market Model is the model banks actually quote caps and swaptions in:
it takes the *market-observable* discrete forward rates `L_i` as lognormal, so a
caplet is priced by the **exact Black-76 formula** — no calibration artefact
between the model and the quote. The subtlety is entirely in the **measure
machinery**: each forward is a martingale only under its own measure, and under
any common measure it picks up a state-dependent drift whose **sign and index
range** are the two most notorious traps in rates modelling. This repo makes
that machinery a function you can read, and every test pins an **algebraic
identity** — a martingale, a telescope, a put-call parity, a measure invariance
— rather than matching a library.

The headline is a **measure-invariance** check: the same caplet, priced under two
opposite-sign drifts and two different numeraires, lands on one number.

## The 6 modules

| Module | Topic | Headline API |
|---|---|---|
| `curve.py` | tenor structure + discount↔forward↔swap algebra | `TenorStructure`, `forwards_from_discounts`, `discounts_from_forwards`, `annuity`, `swap_rate`, `swap_weights`, `floating_leg_pv` |
| `volcorr.py` | instantaneous vol (flat / `abcd`) + PSD correlation | `ConstantVol`, `AbcdVol`, `integrated_variance`, `integrated_covariance`, `black_vol`, `corr_exp`, `corr_two_param`, `assert_valid_corr` |
| `black.py` | Black-76 caplets/caps/floors + stripping | `black_call`, `black_put`, `black_atm`, `caplet`, `cap`, `floor`, `implied_caplet_vol`, `strip_caplet_vols` |
| `measure.py` | the own / terminal / spot-LIBOR drifts | `drift_own`, `drift_terminal`, `drift_spot`, `next_reset_index`, `adjacent_shift`, `terminal_drift_from_shifts` |
| `simulate.py` | Monte-Carlo engine + MC repricers | `simulate_own_exact`, `simulate_joint`, `price_caplet_mc`, `reprice_zeros_mc`, `spot_numeraire_path`, `terminal_bond_path` |
| `swaption.py` | forward swap rate + Rebonato swaptions | `rebonato_swaption_vol`, `black_payer_swaption`, `black_receiver_swaption`, `swaption_parity_rhs`, `swaption_mc` |

## API in 30 seconds

```python
import numpy as np
from lmm import (discounts_from_forwards, ConstantVol, black_vol, caplet,
                 corr_exp, Measure, price_caplet_mc, rng_factory,
                 rebonato_swaption_vol, swap_rate, annuity)

tau = np.full(4, 0.5)                       # semiannual
L0  = np.full(4, 0.05)                       # flat 5% forwards
P   = discounts_from_forwards(L0, tau)       # P(0,T_n) = 1.025^-n
T   = np.cumsum(np.r_[0.0, tau])
vols = [ConstantVol(0.20, reset=T[i]) for i in range(4)]

# an ATM caplet by the exact Black-76 formula (RMS integrated vol)
v1 = black_vol(vols[1], T[1])                # 0.20 * sqrt(0.5)
caplet(P[2], tau[1], L0[1], 0.05, v1)        # 0.001341391500...

# the SAME caplet by Monte Carlo under the terminal measure Q^N (negative drift),
# deflated by P(T_2, T_N) -> agrees with Black to MC error (the flagship)
rng = rng_factory(0)
price_caplet_mc(Measure.TERMINAL, 1, 0.05, L0, tau, vols, corr_exp(T[:4], 0.3),
                P, 200_000, rng, n_sub=16)   # {'mean': ~0.001341, 'se': ~5e-6, ...}

# Rebonato's swaption vol; one-period case == the caplet vol exactly
rebonato_swaption_vol(P, tau, L0, vols, corr_exp(T[:4], 0.3), 2, 3)   # 0.20
```

## The algebraic identities we actually test

49 tests, every one an identity the formula must satisfy. Highlights:

### Curve & swap algebra
- **Round-trip bijection** `P ↔ L` with direction-aware conditioning (the
  `L→P→L` leg carries a catastrophic `P_i/P_{i+1}−1` cancellation, checked
  *absolutely*, not relatively)
- **Floating-leg telescope** `P_a−P_b = Σ τ_{j−1} P_j L_{j−1}` (pins the accrual
  index) and the **swap rate as a convex combination** `S = Σ w_j L_{j−1}`,
  `Σ w_j = 1` — with the bracket `min L ≤ S ≤ max L` shown to hold *only* while
  every discount factor is positive
- single-period swap `S_{a,a+1} = L_a`; the frozen spot numeraire reprices zeros

### Black & volatility
- **Caplet-floorlet parity** `caplet − floorlet = P·τ·(L−K)`, vol-independent,
  exactly 0 at ATM; the ATM value is `F·erf(v/2√2)` and its time value is `O(v)`
- **RMS integrated vol, not terminal vol** — the terminal-vol shortcut mis-prices
  a humped `abcd` caplet by ~10%
- **`abcd` integrated variance closed form == quadrature**, with a stable `c→0`
  branch (the naive `1/c^k` primitives are singular)
- correlation kernels are symmetric, unit-diagonal, **PSD**, and non-increasing

### Measure & drift (the load-bearing part)
- **Own-forward martingale** `E^{Q^{i+1}}[L_i(T_i)] = L_i(0)` — exact single-step
- **Terminal drift** negative, backward sum `j=i+1..N−1` (last forward driftless);
  **spot drift** positive, forward sum `j=q(t)..i` inclusive of the diagonal
- **Change-of-numeraire telescoping**: accumulating the adjacent Girsanov shifts
  reconstructs the terminal drift term-by-term (`~1e-19`)
- **Spot numeraire reprices zeros** `E^{Q^d}[1/B_d(T_n)] = P(0,T_n)`

### Monte Carlo (honest 4σ bands)
- **Measure invariance (flagship)** — the caplet price agrees under `Q^{i+1}`
  (Black), `Q^d` (spot, +drift) and `Q^N` (terminal, −drift), each deflated at
  the true payment date `T_{i+1}`
- own-measure log-Euler is **exact at any dt**; a seed-averaged probe confirms the
  predictor-corrector has no systematic `O(dt)` bias; the forward control variate
  and antithetic pairing reduce variance (with the correctly-paired SE)

### Swaptions
- one-period Rebonato vol **== the caplet Black vol exactly** (normalization pin);
  payer-receiver parity; a `ρ=I` diagonal collapse *and* an independent
  brute-force cross-check at non-trivial `ρ`; **Rebonato vs an honest
  forward-simulation MC** (≈6 bps here — the famous <1% accuracy)

Plus a static `ast` guard (allow-list, not blacklist) that no sibling rates lab
is imported anywhere.

## Worked example

```bash
PYTHONPATH=. python examples/caplets_and_curve.py     # curve, caplets, cap-floor parity
PYTHONPATH=. python examples/measure_invariance.py    # one caplet, three measures, one price
PYTHONPATH=. python examples/rebonato_swaption.py     # Rebonato vs forward-simulation MC
```

`measure_invariance.py` output:

```
Caplet on L_1 (reset T_1=0.5, pays T_2=1.0), ATM K=0.05

  method              |        price |         SE |      z vs Black
----------------------+--------------+------------+----------------
  Black-76 (Q^2)      | 0.001341392 |        --- |       ---
  MC spot   (Q^d)     | 0.001340524 |   4.75e-06 |    -0.18
  MC terminal (Q^N)   | 0.001350342 |   4.81e-06 |    +1.86
  MC own+CV (Q^{i+1}) | 0.001341035 |   2.26e-06 |    -0.16
```

## How this was built

This repo was built with the portfolio's **adversarial multi-agent workflow**,
before implementation:

1. **Design panel** — three independent agents proposed the module layout and the
   algebraic identities from different angles (measure-theory, calibration,
   numerics).
2. **Synthesis** — merged into one canonical spec of **28 identities** with
   self-computable golden vectors.
3. **Adversarial verification** — one agent per identity tried to refute it,
   recomputing in NumPy. **12 of 28 were corrected** before any code: the
   spot-drift diagonal (front forward drifts up), the `erf` ATM form, the weak
   Cauchy-Schwarz on proportional integrands, monotonicity only for `β>0`, the
   conditional convex bracket, the payment-date deflation, the tautology-free
   swaption MC, and more.
4. **Implementation** against the verified spec — 49 identity tests to green.
5. **Adversarial code review** — a second workflow, four dimensions (math,
   numerics, API, tests), each finding verified against the real code before
   applying. **10 of 12 confirmed**: an upper-bracket guard on the implied-vol
   solver, a pairing-aware antithetic standard error, and API/test-quality
   polish.

The result: identities that are right because they were proven right, not because
they happened to pass.

## What's intentionally NOT here yet

- **v0.2.0** — a SABR-LMM / stochastic-volatility smile (v0.1.0 is single
  lognormal Black vol per forward — no skew across strikes)
- **v0.2.0 alt** — displaced-diffusion / shifted-lognormal for negative rates
- **v0.3.0** — Bermudan swaptions & callable exotics via Longstaff-Schwartz
  (see [`lsmc-lab`](https://github.com/sauloduttra/lsmc-lab))
- **v0.3.0 alt** — full separable calibration of the `abcd` surface + correlation
  to a cap / co-terminal-swaption grid
- **v0.4.0** — terminal correlation, PCA factor reduction, and multi-curve
  (OIS-discounting) LMM

## Related repos

- [`hjm-lab`](https://github.com/sauloduttra/hjm-lab) — the continuous
  instantaneous-forward framework LMM is the discrete-tenor cousin of
- [`g2pp-lab`](https://github.com/sauloduttra/g2pp-lab),
  [`shortrate-lab`](https://github.com/sauloduttra/shortrate-lab) — the Gaussian
  short-rate models; caplets there are ZCB options (a *different* model)
- [`lsmc-lab`](https://github.com/sauloduttra/lsmc-lab) — Longstaff-Schwartz, the
  regression-MC route to the Bermudan swaptions on this roadmap
- [`fixedalt-lab`](https://github.com/sauloduttra/fixedalt-lab),
  [`tvm-lab`](https://github.com/sauloduttra/tvm-lab) — the deterministic-curve
  foundations
- [`monte-carlo-lab`](https://github.com/sauloduttra/monte-carlo-lab) — the MC
  conventions reused here

## References

- Brace, A., Gatarek, D. & Musiela, M. (1997). *The Market Model of Interest Rate Dynamics.* Mathematical Finance 7:127–155.
- Jamshidian, F. (1997). *LIBOR and Swap Market Models and Measures.* Finance and Stochastics 1:293–330.
- Miltersen, K., Sandmann, K. & Sondermann, D. (1997). *Closed Form Solutions for Term Structure Derivatives with Log-Normal Interest Rates.* J. Finance 52:409–430.
- Rebonato, R. (2002). *Modern Pricing of Interest-Rate Derivatives: The LIBOR Market Model and Beyond.* Princeton.
- Brigo, D. & Mercurio, F. (2006). *Interest Rate Models — Theory and Practice.* Springer.

## License
MIT.

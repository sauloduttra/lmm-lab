"""lmm-lab: the LIBOR Market Model (BGM) from first principles.

The lognormal forward-LIBOR market model -- the discrete-tenor, market-observable
counterpart of the HJM instantaneous-forward framework and the capstone of the
portfolio's rates pillar (tvm -> fixedalt -> shortrate -> g2pp -> HJM -> LMM).
The discount<->forward algebra, Black-76 caplets, the abcd volatility surface and
PSD correlation, the measure-consistent drifts (own / terminal / spot-LIBOR),
a Monte-Carlo engine, and Rebonato swaptions -- every formula derived from its
definition and pinned by an algebraic identity, no rates library underneath.
"""
from lmm import black, curve, measure, simulate, swaption, volcorr

from lmm.curve import (
    TenorStructure,
    annuity,
    discounts_from_forwards,
    floating_leg_pv,
    forwards_from_discounts,
    reinvest_factor_terminal,
    spot_numeraire_factor,
    swap_rate,
    swap_weights,
)
from lmm.volcorr import (
    AbcdVol,
    ConstantVol,
    InstVol,
    PiecewiseConstVol,
    assert_valid_corr,
    black_vol,
    cholesky_factor,
    corr_exp,
    corr_two_param,
    integrated_covariance,
    integrated_variance,
    quad_integrated_covariance,
)
from lmm.black import (
    black_atm,
    black_call,
    black_put,
    cap,
    cap_floor_parity_rhs,
    caplet,
    floor,
    floorlet,
    implied_caplet_vol,
    norm_cdf,
    norm_pdf,
    strip_caplet_vols,
)
from lmm.measure import (
    Measure,
    adjacent_shift,
    drift_own,
    drift_spot,
    drift_terminal,
    drift_vector,
    next_reset_index,
    terminal_drift_from_shifts,
)
from lmm.simulate import (
    correlated_normals,
    mc_stats,
    price_caplet_mc,
    reprice_zeros_mc,
    rng_factory,
    simulate_joint,
    simulate_own_exact,
    spot_numeraire_path,
    terminal_bond_path,
    terminal_expectation_mc,
)
from lmm.swaption import (
    black_payer_swaption,
    black_receiver_swaption,
    rebonato_swaption_var,
    rebonato_swaption_vol,
    swaption_mc,
    swaption_parity_rhs,
)

__all__ = [
    "black", "curve", "measure", "simulate", "swaption", "volcorr",
    *curve.__all__, *volcorr.__all__, *black.__all__, *measure.__all__,
    *simulate.__all__, *swaption.__all__,
]

__version__ = "0.1.0"

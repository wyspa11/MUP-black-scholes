import numpy as np
import pytest

from bs.analytic import call_delta, call_gamma, call_price
from bs.greeks import grid_greeks
from bs.mpdata import CallSettings, price_mpdata

K, r, sigma = 100.0, 0.05, 0.2


def greek_errors(S, V, T, lo=0.8 * K, hi=1.25 * K):
    s, delta, gamma = grid_greeks(S, V)
    m = (s >= lo) & (s <= hi)
    return (
        np.abs(delta - call_delta(s, K, T, r, sigma))[m].max(),
        np.abs(gamma - call_gamma(s, K, T, r, sigma))[m].max(),
    )


@pytest.fixture(scope="module")
def runs():
    out = {}
    for T, C_opt in ((1.0, 0.01), (1.0, 0.005), (0.1, 0.01), (0.1, 0.005)):
        settings = CallSettings(T=T, C_opt=C_opt)
        for n_iters in (1, 2):
            S, V, _ = price_mpdata(settings, n_iters)
            out[T, C_opt, n_iters] = S, V
    return out


def test_grid_greeks_rejects_nonuniform_grid():
    with pytest.raises(AssertionError):
        grid_greeks(np.array([1.0, 2.0, 3.0, 4.0]), np.zeros(4))


def test_formula_second_order():
    errs = []
    for dx in (0.02, 0.01, 0.005):
        S = K * np.exp(np.arange(-round(0.7 / dx), round(0.7 / dx) + 1) * dx)
        errs.append(greek_errors(S, call_price(S, K, 1.0, r, sigma), 1.0))
    errs = np.array(errs)
    assert errs[0, 0] < 1e-3 and errs[0, 1] < 3e-5
    np.testing.assert_array_less(3.5, errs[:-1] / errs[1:])
    np.testing.assert_array_less(errs[:-1] / errs[1:], 4.5)


def test_mpdata_greeks_long_maturity(runs):
    err_d, err_g = greek_errors(*runs[1.0, 0.01, 2], 1.0)
    up_d, up_g = greek_errors(*runs[1.0, 0.01, 1], 1.0)
    assert err_d < 1.5e-3 and err_g < 1e-4
    assert err_d < up_d and err_g < up_g


def test_mpdata_greeks_short_maturity(runs):
    err_d, err_g = greek_errors(*runs[0.1, 0.005, 2], 0.1)
    assert err_d < 4e-3 and err_g < 1e-3


@pytest.mark.parametrize("T", [1.0, 0.1])
def test_gamma_error_decreases_with_refinement(runs, T):
    coarse = greek_errors(*runs[T, 0.01, 2], T)[1]
    fine = greek_errors(*runs[T, 0.005, 2], T)[1]
    assert fine < coarse


@pytest.mark.parametrize("T, C_opt", [(1.0, 0.01), (0.1, 0.005)])
def test_mpdata_greeks_nonoscillatory(runs, T, C_opt):
    s, delta, gamma = grid_greeks(*runs[T, C_opt, 2])
    m = (s >= K / 2) & (s <= 2 * K)
    delta, gamma = delta[m], gamma[m]
    g_max = gamma.max()
    assert gamma.min() >= -1e-4 * g_max
    peaks = (gamma[1:-1] > gamma[:-2]) & (gamma[1:-1] > gamma[2:]) & (gamma[1:-1] > 1e-3 * g_max)
    assert peaks.sum() == 1
    assert np.diff(delta).min() >= -1e-6

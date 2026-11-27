import numpy as np
import pytest
from scipy.stats import norm


def bs_call(S, K, sigma, r, T):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_put(S, K, sigma, r, T):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def test_pympdata_import():
    import PyMPDATA

    assert hasattr(PyMPDATA, "Solver")


def test_bs_call_reference():
    assert bs_call(100.0, 100.0, 0.2, 0.05, 1.0) == pytest.approx(10.4506, abs=1e-4)


def test_put_call_parity():
    S = np.linspace(50.0, 200.0, 31)
    lhs = bs_call(S, 100.0, 0.2, 0.05, 1.0) - bs_put(S, 100.0, 0.2, 0.05, 1.0)
    np.testing.assert_allclose(lhs, S - 100.0 * np.exp(-0.05), atol=1e-10)

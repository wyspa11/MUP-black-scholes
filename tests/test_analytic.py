import numpy as np
import pytest

from bs.analytic import call_delta, call_gamma, call_price, put_price

K, T, r, sigma = 100.0, 1.0, 0.05, 0.2
S = np.linspace(50.0, 200.0, 151)


def test_call_reference_value():
    assert call_price(100.0, K, T, r, sigma) == pytest.approx(10.450583572185565, abs=1e-10)


def test_put_call_parity():
    np.testing.assert_allclose(
        call_price(S, K, T, r, sigma) - put_price(S, K, T, r, sigma),
        S - K * np.exp(-r * T),
        atol=1e-10,
    )


def test_greeks_match_finite_differences():
    h = 3e-4 * S
    up, mid, down = (call_price(S + s * h, K, T, r, sigma) for s in (1, 0, -1))
    np.testing.assert_allclose(call_delta(S, K, T, r, sigma), (up - down) / (2 * h), rtol=1e-5)
    np.testing.assert_allclose(call_gamma(S, K, T, r, sigma), (up - 2 * mid + down) / h**2, rtol=1e-5)


def test_greeks_bounds_and_gamma_peak():
    delta = call_delta(S, K, T, r, sigma)
    gamma = call_gamma(S, K, T, r, sigma)
    assert np.all((delta > 0) & (delta < 1))
    assert np.all(gamma > 0)
    assert abs(S[np.argmax(gamma)] - K) <= 0.1 * K


@pytest.mark.parametrize("fun", [call_price, put_price, call_delta, call_gamma])
@pytest.mark.parametrize("shape", [(), (7,), (3, 4)])
def test_output_shape(fun, shape):
    x = np.full(shape, 100.0) if shape else 100.0
    assert np.shape(fun(x, K, T, r, sigma)) == shape

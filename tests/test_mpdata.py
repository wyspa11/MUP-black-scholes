import numpy as np
import pytest

from bs.errors import l2_error
from bs.mpdata import CallSettings, price_mpdata


@pytest.fixture(scope="module")
def runs():
    settings = CallSettings()
    out = {}
    for n_iters in (1, 2):
        S, V, sim = price_mpdata(settings, n_iters)
        out[n_iters] = S, V, sim, l2_error(S, V, settings.analytical_solution(S), K=settings.K)
    return settings, out


def test_strike_on_grid(runs):
    settings, out = runs
    S, _, sim, _ = out[2]
    assert S[sim.ix_match] == pytest.approx(settings.K, rel=1e-12)


def test_courant_and_lambda(runs):
    settings, out = runs
    S, _, sim, _ = out[2]
    dx = np.log(S[1] / S[0])
    assert sim.C < 0
    assert sim.C == pytest.approx((settings.sigma**2 / 2 - settings.r) * sim.dt / dx, rel=1e-10)
    assert sim.l2 == pytest.approx(dx**2 / (settings.sigma**2 * sim.dt), rel=1e-10)


@pytest.mark.parametrize("n_iters", [1, 2])
def test_nonnegative(runs, n_iters):
    assert runs[1][n_iters][1].min() >= -1e-12


def test_mpdata_beats_upwind(runs):
    _, out = runs
    assert out[2][3] < out[1][3]


def test_mpdata_error_threshold(runs):
    assert runs[1][2][3] < 1e-2


def test_domain_extension_does_not_change_strike_price(runs):
    settings, out = runs
    S, V, sim, err = out[2]
    S_w, V_w, sim_w = price_mpdata(CallSettings(S_min=5.0, S_max=2000.0), 2)
    assert S_w[sim_w.ix_match] == pytest.approx(S[sim.ix_match], rel=1e-12)
    assert abs(V_w[sim_w.ix_match] - V[sim.ix_match]) < 1e-2 * err


def test_l2_error_masks_interval():
    S = np.array([10.0, 50.0, 100.0, 200.0, 500.0])
    V_num = np.array([100.0, 1.0, 1.0, 1.0, -100.0])
    assert l2_error(S, V_num, np.zeros_like(S)) == pytest.approx(1.0)

import numpy as np
import pytest
from PyMPDATA_examples.Arabas_and_Farhat_2020.simulation import Simulation

from bs.analytic import call_price
from bs.cn import price_cn, price_cn_on
from bs.convergence import C_OPTS, empirical_order
from bs.errors import l2_error
from bs.mpdata import CallSettings

K, T, r, sigma = 100.0, 1.0, 0.05, 0.2
BS_ATM = 10.450583572185565


def error(S, V):
    return l2_error(S, V, call_price(S, K, T, r, sigma))


@pytest.fixture(scope="module")
def default():
    sim = Simulation(CallSettings())
    return sim, price_cn_on(sim), price_cn_on(sim, n_rannacher=2)


@pytest.fixture(scope="module")
def big_step():
    sim = Simulation(CallSettings(C_opt=0.0025))
    nt = 10
    dx = np.log(sim.S[1] / sim.S[0])
    d = sigma**2 / 2 * (T / nt) / dx**2
    V = {n: price_cn(sim.S, K, T, r, sigma, nt, n_rannacher=n) for n in (0, 2)}
    return sim, d, V


def test_cn_rejects_nonuniform_grid():
    with pytest.raises(AssertionError):
        price_cn(np.array([50.0, 100.0, 120.0, 200.0]), K, T, r, sigma, 10)


def test_cn_default_grid_error(default):
    sim, V, _ = default
    assert error(sim.S, V) < 1e-2


def test_cn_strike_price(default):
    sim, V, _ = default
    assert V[sim.ix_match] == pytest.approx(BS_ATM, abs=3e-2)


def test_cn_price_bounds(default):
    sim, V, _ = default
    assert V.min() >= -1e-12
    assert np.all(V <= sim.S)


def test_cn_convergence_order():
    h, err = [], []
    for C_opt in C_OPTS:
        sim = Simulation(CallSettings(C_opt=C_opt))
        h.append(np.log(sim.S[1] / sim.S[0]))
        err.append(error(sim.S, price_cn_on(sim)))
    assert 1.8 <= empirical_order(np.array(h), np.array(err)) <= 2.2


def test_cn_large_time_step_stable(big_step):
    sim, d, V = big_step
    assert d > 10
    assert np.all(np.isfinite(V[0]))
    assert np.all(np.abs(V[0]) <= sim.S)
    assert error(sim.S, V[0]) < 3e-2
    assert abs(V[0][sim.ix_match] - BS_ATM) < 0.3


def test_rannacher_helps_large_time_step(big_step):
    sim, _, V = big_step
    assert error(sim.S, V[2]) < error(sim.S, V[0])


def test_rannacher_keeps_default_accuracy(default):
    sim, V, V_ran = default
    assert error(sim.S, V_ran) == pytest.approx(error(sim.S, V), rel=0.1)

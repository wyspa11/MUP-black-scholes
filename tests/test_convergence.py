import numpy as np
import pytest

from bs.convergence import L2_OPTS, call_series, corridor_series, empirical_order, orders, select


@pytest.fixture(scope="module")
def call():
    return call_series()


@pytest.fixture(scope="module")
def corridor():
    return corridor_series()


def test_empirical_order_synthetic():
    h = np.geomspace(1e-3, 1e-1, 7)
    assert empirical_order(h, h**2) == pytest.approx(2.0, abs=1e-12)


@pytest.mark.parametrize("l2_opt", L2_OPTS)
def test_mpdata_error_decreases_monotonically(call, l2_opt):
    _, err, _ = select(call, 2, l2_opt)
    assert np.all(np.diff(err) > 0)


@pytest.mark.parametrize("l2_opt", L2_OPTS)
def test_mpdata_order_near_two(call, l2_opt):
    assert 1.6 <= orders(call)[2, l2_opt] <= 2.4


@pytest.mark.parametrize("l2_opt", L2_OPTS)
def test_mpdata_beats_upwind(call, l2_opt):
    _, err_up, _ = select(call, 1, l2_opt)
    _, err_mp, _ = select(call, 2, l2_opt)
    assert np.all(err_mp < err_up)
    assert orders(call)[2, l2_opt] > orders(call)[1, l2_opt]


def test_corridor_order_matches_paper(corridor):
    assert 1.8 <= orders(corridor)[2, 2] <= 2.5
    assert orders(corridor, "err_paper")[2, 2] == pytest.approx(orders(corridor)[2, 2] + 1, abs=0.3)

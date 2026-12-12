import numpy as np
import pytest
from scipy.linalg import solve_banded
from PyMPDATA_examples.Arabas_and_Farhat_2020.simulation import Simulation

from bs import (
    C_OPTS,
    L2_OPTS,
    MPDATA_L2_MIN,
    CallSettings,
    call_delta,
    call_gamma,
    call_price,
    call_series,
    cost_series,
    empirical_order,
    grid,
    l2_error,
    metrics_table,
    nt_for_l2,
    orders,
    pick_time,
    price_cn,
    price_cn_on,
    price_mpdata,
    price_mpdata_nt,
    select,
    time_series,
)

K, T, r, sigma = 100.0, 1.0, 0.05, 0.2
S = np.linspace(50.0, 200.0, 151)
BS_ATM = 10.450583572185565


@pytest.fixture(scope="module")
def call():
    return call_series()


@pytest.fixture(scope="module")
def cost_records():
    return cost_series(repeats=1)


@pytest.fixture(scope="module")
def time_records():
    return time_series()


@pytest.fixture(scope="module")
def table():
    return {(r["scenario"], r["method"]): r for r in metrics_table()}


def error(S, V):
    return l2_error(S, V, call_price(S, K, T, r, sigma))


def cn_reference(S, K, T, r, sigma, nt, n_rannacher):
    dx = np.log(S[1] / S[0])
    dt = T / nt
    d = sigma**2 / 2 * dt / dx**2
    C = (sigma**2 / 2 - r) * dt / dx
    ell, p = d + C / 2, d - C / 2
    ab = np.zeros((3, S.size))
    ab[0, 2:] = -p / 2
    ab[1, 1:-1] = 1 + d
    ab[2, :-2] = -ell / 2
    ab[1, 0] = ab[1, -1] = 1.0
    u = np.maximum(S - K, 0.0)
    rhs = np.empty_like(u)
    tau = 0.0
    for n in range(nt):
        rannacher = n < n_rannacher
        for h in (dt / 2, dt / 2) if rannacher else (dt,):
            tau += h
            rhs[1:-1] = u[1:-1] if rannacher else ell / 2 * u[:-2] + (1 - d) * u[1:-1] + p / 2 * u[2:]
            rhs[0] = 0.0
            rhs[-1] = S[-1] * np.exp(r * tau) - K
            u = solve_banded((1, 1), ab, rhs)
    return np.exp(-r * T) * u


def test_call_reference_value():
    assert call_price(100.0, K, T, r, sigma) == pytest.approx(BS_ATM, abs=1e-10)


def test_greeks_match_finite_differences():
    h = 3e-4 * S
    up, mid, down = (call_price(S + s * h, K, T, r, sigma) for s in (1, 0, -1))
    np.testing.assert_allclose(call_delta(S, K, T, r, sigma), (up - down) / (2 * h), rtol=1e-5)
    np.testing.assert_allclose(call_gamma(S, K, T, r, sigma), (up - 2 * mid + down) / h**2, rtol=1e-5)


def test_cn_matches_banded_reference():
    sim = Simulation(CallSettings())
    for nt in (10, sim.nt):
        for n_rannacher in (0, 2):
            np.testing.assert_allclose(
                price_cn(sim.S, K, T, r, sigma, nt, n_rannacher),
                cn_reference(sim.S, K, T, r, sigma, nt, n_rannacher),
                rtol=0,
                atol=1e-9,
            )


def test_cn_convergence_order():
    h, err = [], []
    for C_opt in C_OPTS:
        sim = Simulation(CallSettings(C_opt=C_opt))
        h.append(np.log(sim.S[1] / sim.S[0]))
        err.append(error(sim.S, price_cn_on(sim)))
    assert 1.8 <= empirical_order(np.array(h), np.array(err)) <= 2.2


def test_mpdata_grid():
    S, _, sim = price_mpdata(CallSettings(), 2)
    settings = sim.settings
    dx = np.log(S[1] / S[0])
    assert S[sim.ix_match] == pytest.approx(settings.K, rel=1e-12)
    assert sim.C < 0
    assert sim.C == pytest.approx((settings.sigma**2 / 2 - settings.r) * sim.dt / dx, rel=1e-10)
    assert sim.l2 == pytest.approx(dx**2 / (settings.sigma**2 * sim.dt), rel=1e-10)


def test_mpdata_order_near_two(call):
    for l2_opt in L2_OPTS:
        assert 1.6 <= orders(call)[2, l2_opt] <= 2.4


def test_mpdata_beats_upwind_series(call):
    for l2_opt in L2_OPTS:
        _, err_up = select(call, 1, l2_opt)
        _, err_mp = select(call, 2, l2_opt)
        assert np.all(err_mp < err_up)
        assert orders(call)[2, l2_opt] > orders(call)[1, l2_opt]


def test_mpdata_stability_limit():
    sim, dx = grid()
    assert np.all(np.isfinite(price_mpdata_nt(sim, nt_for_l2(sim, dx, MPDATA_L2_MIN))))
    assert not np.all(np.isfinite(price_mpdata_nt(sim, nt_for_l2(sim, dx, 0.95 * MPDATA_L2_MIN))))


def test_spatial_error_plateau(time_records):
    cn = sorted((r for r in time_records if r["method"] == "CN"), key=lambda r: r["dt"])
    assert cn[0]["err_bs"] == pytest.approx(cn[1]["err_bs"], rel=1e-3)
    assert cn[0]["err_time"] < 1e-3 * cn[0]["err_bs"]


def test_mpdata_bs_error_grows_with_lambda2(time_records):
    _, err = pick_time(time_records, "MPDATA", key="err_bs")
    assert np.all(np.diff(err[::-1]) > 0)


def test_rannacher_series_uses_fewer_steps(cost_records):
    nt_cn = {r["dx"]: r["nt"] for r in cost_records if r["method"] == "CN"}
    for r in cost_records:
        if r["method"] == "CN+R":
            assert 6 * r["nt"] < nt_cn[r["dx"]]


def test_large_step_cn_oscillates(table):
    cn = table["A", "CN"]
    assert cn["d"] > 40
    assert cn["n_peaks"] > 1
    assert cn["gamma_min"] < 0
    assert cn["err_gamma_rel"] > 10
    assert not cn["delta_monotone"]


def test_large_step_rannacher_smooth(table):
    ran = table["A", "CN+R"]
    assert ran["n_peaks"] == 1
    assert ran["gamma_min"] >= 0
    assert ran["err_gamma_rel"] < 1e-2
    assert ran["err_delta"] < 2e-3
    assert ran["delta_monotone"]


def test_mpdata_fine_grid_nonoscillatory(table):
    mp = table["C", "MPDATA"]
    assert mp["gamma_min"] >= -1e-4 * mp["gamma_peak"]
    assert mp["n_peaks"] == 1
    assert mp["delta_monotone"]
    assert mp["err_gamma_rel"] < 1e-2


def test_l2_error_masks_interval():
    S = np.array([10.0, 50.0, 100.0, 200.0, 500.0])
    V_num = np.array([100.0, 1.0, 1.0, 1.0, -100.0])
    assert l2_error(S, V_num, np.zeros_like(S)) == pytest.approx(1.0)

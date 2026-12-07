import numpy as np
import pytest
from scipy.linalg import solve_banded
from PyMPDATA_examples.Arabas_and_Farhat_2020.simulation import Simulation

from bs import (
    C_OPTS,
    L2_OPTS,
    METHODS,
    MPDATA_L2_MIN,
    SCENARIOS,
    CallSettings,
    call_delta,
    call_gamma,
    call_price,
    call_series,
    corridor_series,
    cost_series,
    cpu_times,
    empirical_order,
    grid,
    grid_greeks,
    l2_error,
    metrics_table,
    nt_for_l2,
    orders,
    pick_cost,
    pick_time,
    price_cn,
    price_cn_on,
    price_mpdata,
    price_mpdata_nt,
    put_price,
    select,
    time_at_error,
    time_order,
    time_series,
)

K, T, r, sigma = 100.0, 1.0, 0.05, 0.2
S = np.linspace(50.0, 200.0, 151)
BS_ATM = 10.450583572185565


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


@pytest.mark.parametrize("n_rannacher", [0, 2])
@pytest.mark.parametrize("nt", [10, None])
def test_cn_matches_banded_reference(nt, n_rannacher):
    sim = Simulation(CallSettings())
    nt = nt or sim.nt
    np.testing.assert_allclose(
        price_cn(sim.S, K, T, r, sigma, nt, n_rannacher),
        cn_reference(sim.S, K, T, r, sigma, nt, n_rannacher),
        rtol=0,
        atol=1e-9,
    )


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
    _, err = select(call, 2, l2_opt)
    assert np.all(np.diff(err) > 0)


@pytest.mark.parametrize("l2_opt", L2_OPTS)
def test_mpdata_order_near_two(call, l2_opt):
    assert 1.6 <= orders(call)[2, l2_opt] <= 2.4


@pytest.mark.parametrize("l2_opt", L2_OPTS)
def test_mpdata_beats_upwind_series(call, l2_opt):
    _, err_up = select(call, 1, l2_opt)
    _, err_mp = select(call, 2, l2_opt)
    assert np.all(err_mp < err_up)
    assert orders(call)[2, l2_opt] > orders(call)[1, l2_opt]


def test_corridor_order_matches_paper(corridor):
    assert 1.8 <= orders(corridor)[2, 2] <= 2.5


@pytest.fixture(scope="module")
def cost_records():
    return cost_series(repeats=1)


def test_cpu_times():
    times, result = cpu_times(lambda: 3000, lambda n: sum(range(n)), repeats=7)
    assert result == sum(range(3000))
    assert times.shape == (7,)
    assert np.all(times > 0)
    assert times.min() <= np.median(times) <= times.max()


@pytest.mark.parametrize("method", METHODS)
def test_error_decreases_with_refinement(cost_records, method):
    _, _, err = pick_cost(cost_records, method)
    assert np.all(np.diff(err) > 0)


def test_times_positive(cost_records):
    assert all(r["time"] > 0 for r in cost_records)


def test_rannacher_series_uses_fewer_steps(cost_records):
    nt_cn = {r["dx"]: r["nt"] for r in cost_records if r["method"] == "CN"}
    for r in cost_records:
        if r["method"] == "CN+R":
            assert 6 * r["nt"] < nt_cn[r["dx"]]


def test_rannacher_series_keeps_accuracy(cost_records):
    err = {(r["method"], r["dx"]): r["err"] for r in cost_records}
    for (method, dx), e in err.items():
        if method == "CN+R":
            assert e < 1.6 * err["CN", dx]


def test_time_at_error_within_series(cost_records):
    for method in METHODS:
        _, t, _ = pick_cost(cost_records, method)
        assert t.min() <= time_at_error(cost_records, method, 1e-3) <= t.max()


def greek_errors(S, V, T, lo=0.8 * K, hi=1.25 * K):
    s, delta, gamma = grid_greeks(S, V)
    m = (s >= lo) & (s <= hi)
    return (
        np.abs(delta - call_delta(s, K, T, r, sigma))[m].max(),
        np.abs(gamma - call_gamma(s, K, T, r, sigma))[m].max(),
    )


@pytest.fixture(scope="module")
def greek_runs():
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


def test_mpdata_greeks_long_maturity(greek_runs):
    err_d, err_g = greek_errors(*greek_runs[1.0, 0.01, 2], 1.0)
    up_d, up_g = greek_errors(*greek_runs[1.0, 0.01, 1], 1.0)
    assert err_d < 1.5e-3 and err_g < 1e-4
    assert err_d < up_d and err_g < up_g


def test_mpdata_greeks_short_maturity(greek_runs):
    err_d, err_g = greek_errors(*greek_runs[0.1, 0.005, 2], 0.1)
    assert err_d < 4e-3 and err_g < 1e-3


@pytest.mark.parametrize("T", [1.0, 0.1])
def test_gamma_error_decreases_with_refinement(greek_runs, T):
    coarse = greek_errors(*greek_runs[T, 0.01, 2], T)[1]
    fine = greek_errors(*greek_runs[T, 0.005, 2], T)[1]
    assert fine < coarse


@pytest.mark.parametrize("T, C_opt", [(1.0, 0.01), (0.1, 0.005)])
def test_mpdata_greeks_nonoscillatory(greek_runs, T, C_opt):
    s, delta, gamma = grid_greeks(*greek_runs[T, C_opt, 2])
    m = (s >= K / 2) & (s <= 2 * K)
    delta, gamma = delta[m], gamma[m]
    g_max = gamma.max()
    assert gamma.min() >= -1e-4 * g_max
    peaks = (gamma[1:-1] > gamma[:-2]) & (gamma[1:-1] > gamma[2:]) & (gamma[1:-1] > 1e-3 * g_max)
    assert peaks.sum() == 1
    assert np.diff(delta).min() >= -1e-6


@pytest.fixture(scope="module")
def mpdata_runs():
    settings = CallSettings()
    out = {}
    for n_iters in (1, 2):
        S, V, sim = price_mpdata(settings, n_iters)
        out[n_iters] = S, V, sim, l2_error(S, V, settings.analytical_solution(S), K=settings.K)
    return settings, out


def test_strike_on_grid(mpdata_runs):
    settings, out = mpdata_runs
    S, _, sim, _ = out[2]
    assert S[sim.ix_match] == pytest.approx(settings.K, rel=1e-12)


def test_courant_and_lambda(mpdata_runs):
    settings, out = mpdata_runs
    S, _, sim, _ = out[2]
    dx = np.log(S[1] / S[0])
    assert sim.C < 0
    assert sim.C == pytest.approx((settings.sigma**2 / 2 - settings.r) * sim.dt / dx, rel=1e-10)
    assert sim.l2 == pytest.approx(dx**2 / (settings.sigma**2 * sim.dt), rel=1e-10)


@pytest.mark.parametrize("n_iters", [1, 2])
def test_nonnegative(mpdata_runs, n_iters):
    assert mpdata_runs[1][n_iters][1].min() >= -1e-12


def test_mpdata_beats_upwind_default(mpdata_runs):
    _, out = mpdata_runs
    assert out[2][3] < out[1][3]


def test_mpdata_error_threshold(mpdata_runs):
    assert mpdata_runs[1][2][3] < 1e-2


def test_domain_extension_does_not_change_strike_price(mpdata_runs):
    settings, out = mpdata_runs
    S, V, sim, err = out[2]
    S_w, V_w, sim_w = price_mpdata(CallSettings(S_min=5.0, S_max=2000.0), 2)
    assert S_w[sim_w.ix_match] == pytest.approx(S[sim.ix_match], rel=1e-12)
    assert abs(V_w[sim_w.ix_match] - V[sim.ix_match]) < 1e-2 * err


def test_l2_error_masks_interval():
    S = np.array([10.0, 50.0, 100.0, 200.0, 500.0])
    V_num = np.array([100.0, 1.0, 1.0, 1.0, -100.0])
    assert l2_error(S, V_num, np.zeros_like(S)) == pytest.approx(1.0)


@pytest.fixture(scope="module")
def table():
    return {(r["scenario"], r["method"]): r for r in metrics_table()}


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


@pytest.mark.parametrize("scenario, limit", [("B", 0.05), ("C", 0.01)])
def test_short_maturity_rannacher(table, scenario, limit):
    ran = table[scenario, "CN+R"]
    assert ran["n_peaks"] == 1
    assert ran["err_gamma_rel"] < limit


@pytest.mark.parametrize("method", SCENARIOS["B"]["methods"])
def test_refinement_reduces_gamma_error(table, method):
    assert table["C", method]["err_gamma"] < table["B", method]["err_gamma"]


def test_mpdata_fine_grid_nonoscillatory(table):
    mp = table["C", "MPDATA"]
    assert mp["gamma_min"] >= -1e-4 * mp["gamma_peak"]
    assert mp["n_peaks"] == 1
    assert mp["delta_monotone"]
    assert mp["err_gamma_rel"] < 1e-2


def test_pympdata_import():
    import PyMPDATA

    assert hasattr(PyMPDATA, "Solver")


def test_pympdata_examples_import():
    from PyMPDATA_examples import Arabas_and_Farhat_2020

    assert Arabas_and_Farhat_2020 is not None


@pytest.fixture(scope="module")
def time_records():
    return time_series()


def by_nt(records, method):
    return {r["nt"]: r for r in records if r["method"] == method}


def test_rannacher_second_order_in_time(time_records):
    assert 1.9 <= time_order(time_records, "CN+R") <= 2.1


def test_cn_second_order_in_time_at_small_d(time_records):
    assert 1.9 <= time_order(time_records, "CN", d_max=1) <= 2.1


def test_rannacher_beats_cn_at_large_d(time_records):
    cn, ran = by_nt(time_records, "CN"), by_nt(time_records, "CN+R")
    large = [nt for nt, r in cn.items() if r["d"] > 20]
    assert len(large) >= 3
    for nt in large:
        assert cn[nt]["err_time"] > 1.5 * ran[nt]["err_time"]


def test_mpdata_bs_error_grows_with_lambda2(time_records):
    _, err = pick_time(time_records, "MPDATA", key="err_bs")
    assert np.all(np.diff(err[::-1]) > 0)


def test_mpdata_only_in_stable_range(time_records):
    assert all(r["d"] <= 1 / (2 * MPDATA_L2_MIN) + 1e-12 for r in time_records if r["method"] == "MPDATA")


def test_time_error_decreases(time_records):
    for method in ("CN+R", "MPDATA"):
        rows = sorted((r for r in time_records if r["method"] == method), key=lambda r: -r["dt"])
        assert np.all(np.diff([r["err_time"] for r in rows]) < 0)


def test_spatial_error_plateau(time_records):
    cn = sorted((r for r in time_records if r["method"] == "CN"), key=lambda r: r["dt"])
    assert cn[0]["err_bs"] == pytest.approx(cn[1]["err_bs"], rel=1e-3)
    assert cn[0]["err_time"] < 1e-3 * cn[0]["err_bs"]


def test_mpdata_stability_limit():
    sim, dx = grid()
    assert np.all(np.isfinite(price_mpdata_nt(sim, nt_for_l2(sim, dx, MPDATA_L2_MIN))))
    assert not np.all(np.isfinite(price_mpdata_nt(sim, nt_for_l2(sim, dx, 0.95 * MPDATA_L2_MIN))))

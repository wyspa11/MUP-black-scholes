import numpy as np
import pytest

from bs.mpdata import price_mpdata_nt
from bs.time_convergence import MPDATA_L2_MIN, grid, nt_for_l2, pick, time_order, time_series


@pytest.fixture(scope="module")
def records():
    return time_series()


def by_nt(records, method):
    return {r["nt"]: r for r in records if r["method"] == method}


def test_rannacher_second_order_in_time(records):
    assert 1.9 <= time_order(records, "CN+R") <= 2.1


def test_cn_second_order_in_time_at_small_d(records):
    assert 1.9 <= time_order(records, "CN", d_max=1) <= 2.1


def test_rannacher_beats_cn_at_large_d(records):
    cn, ran = by_nt(records, "CN"), by_nt(records, "CN+R")
    large = [nt for nt, r in cn.items() if r["d"] > 20]
    assert len(large) >= 3
    for nt in large:
        assert cn[nt]["err_time"] > 1.5 * ran[nt]["err_time"]


def test_mpdata_bs_error_grows_with_lambda2(records):
    _, err = pick(records, "MPDATA", key="err_bs")
    assert np.all(np.diff(err[::-1]) > 0)


def test_mpdata_only_in_stable_range(records):
    assert all(r["d"] <= 1 / (2 * MPDATA_L2_MIN) + 1e-12 for r in records if r["method"] == "MPDATA")


def test_time_error_decreases(records):
    for method in ("CN+R", "MPDATA"):
        rows = sorted((r for r in records if r["method"] == method), key=lambda r: -r["dt"])
        assert np.all(np.diff([r["err_time"] for r in rows]) < 0)


def test_spatial_error_plateau(records):
    cn = sorted((r for r in records if r["method"] == "CN"), key=lambda r: r["dt"])
    assert cn[0]["err_bs"] == pytest.approx(cn[1]["err_bs"], rel=1e-3)
    assert cn[0]["err_time"] < 1e-3 * cn[0]["err_bs"]


def test_mpdata_stability_limit():
    sim, dx = grid()
    assert np.all(np.isfinite(price_mpdata_nt(sim, nt_for_l2(sim, dx, MPDATA_L2_MIN))))
    assert not np.all(np.isfinite(price_mpdata_nt(sim, nt_for_l2(sim, dx, 0.95 * MPDATA_L2_MIN))))

import pytest

from bs.scenarios import SCENARIOS, metrics_table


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

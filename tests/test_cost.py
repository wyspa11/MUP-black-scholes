import numpy as np
import pytest

from bs.cost import METHODS, cost_series, cpu_times, pick, time_at_error


@pytest.fixture(scope="module")
def records():
    return cost_series(repeats=1)


def test_cpu_times():
    times, result = cpu_times(lambda: 3000, lambda n: sum(range(n)), repeats=7)
    assert result == sum(range(3000))
    assert times.shape == (7,)
    assert np.all(times > 0)
    assert times.min() <= np.median(times) <= times.max()


@pytest.mark.parametrize("method", METHODS)
def test_error_decreases_with_refinement(records, method):
    _, _, err = pick(records, method)
    assert np.all(np.diff(err) > 0)


def test_times_positive(records):
    assert all(r["time"] > 0 for r in records)


def test_rannacher_series_uses_fewer_steps(records):
    nt_cn = {r["dx"]: r["nt"] for r in records if r["method"] == "CN"}
    for r in records:
        if r["method"] == "CN+R":
            assert 6 * r["nt"] < nt_cn[r["dx"]]


def test_rannacher_series_keeps_accuracy(records):
    err = {(r["method"], r["dx"]): r["err"] for r in records}
    for (method, dx), e in err.items():
        if method == "CN+R":
            assert e < 1.6 * err["CN", dx]


def test_time_at_error_within_series(records):
    for method in METHODS:
        _, t, _ = pick(records, method)
        assert t.min() <= time_at_error(records, method, 1e-3) <= t.max()

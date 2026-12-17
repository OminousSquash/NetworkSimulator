from pathlib import Path

import numpy as np
import pytest

from hftsim.data.fundamental import FundamentalPrice
from hftsim.data.synthetic import CalibratedFlow, load_params

ROOT = Path(__file__).resolve().parent.parent


def make(seed=0, horizon=100.0, rate=2.0):
    return FundamentalPrice(start_mid=1000.0, step_rate=rate, step_values=[-0.5, 0.5],
                            step_probs=[0.5, 0.5], rng=np.random.default_rng(seed), horizon=horizon)


def test_path_starts_at_start_mid_and_is_piecewise_constant():
    f = make()
    assert f.mid_at(0.0) == 1000.0
    assert f.times[0] == 0.0
    assert np.all(np.diff(f.times) > 0)
    assert f.times[-1] <= f.horizon
    for i in range(1, len(f.times)):
        t = f.times[i]
        assert f.mid_at(t) == f.mids[i]                       # the step applies at its own time
        assert f.mid_at(np.nextafter(t, 0)) == f.mids[i - 1]  # and not a moment before


def test_reading_the_future_does_not_change_the_past():
    """The bug this fixes: reading a later time used to move the shared mid,
    so a venue reading an earlier time afterwards saw the future price."""
    f = make()
    early = f.mid_at(10.0)
    f.mid_at(90.0)
    assert f.mid_at(10.0) == early


def test_same_seed_same_path_and_step_rate():
    a, b = make(seed=3), make(seed=3)
    assert np.array_equal(a.times, b.times) and np.array_equal(a.mids, b.mids)
    long = make(seed=4, horizon=5000.0, rate=2.0)
    assert (len(long.times) - 1) / 5000.0 == pytest.approx(2.0, rel=0.05)


def test_zero_rate_never_moves():
    f = make(rate=0.0)
    assert f.mid_at(99.0) == 1000.0


def test_invalid_inputs():
    with pytest.raises(ValueError):
        make(horizon=0)
    with pytest.raises(ValueError):
        make().mid_at(-1.0)


def test_venue_order_does_not_change_prices():
    """Two venues sharing one path: the orders each venue generates must not
    depend on whether the other venue's generator was consumed first."""
    params = load_params(ROOT / "params/mine.yaml")

    def orders(consume_b_first):
        rng = np.random.default_rng(11)
        r_mid, r_a, r_b = rng.spawn(3)
        fund = FundamentalPrice.from_params(params["mid"], params["start_mid_ticks"], r_mid, horizon=60.0)
        gen_a = CalibratedFlow(params, fund, r_a, "A").events(60.0)
        gen_b = CalibratedFlow(params, fund, r_b, "B").events(60.0)
        if consume_b_first:
            b = list(gen_b)
            a = list(gen_a)
        else:
            a = list(gen_a)
            b = list(gen_b)
        return [(t, repr(m)) for t, _, m in a], [(t, repr(m)) for t, _, m in b]

    assert orders(False) == orders(True)

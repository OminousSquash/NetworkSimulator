from types import SimpleNamespace

import pytest

from hftsim.firm.arbitrage import Attempt
from hftsim.messages import Trade
from hftsim.metrics import firm_pnl

FIRM = 1000  # ids >= FIRM belong to the firm in these tests


def firm(attempts):
    return SimpleNamespace(name="firm", owns=lambda oid: oid >= FIRM,
                           stats=SimpleNamespace(attempts=attempts))


def attempt(buy_id, sell_id, qty, buy_price=100, sell_price=103):
    return Attempt(0.0, "A", "B", qty, buy_price, sell_price, buy_id, sell_id, sell_price - buy_price)


def trade(buyer, seller, qty, price, venue="A"):
    return Trade(0, venue, buyer, seller, qty, price, "BUY", 0.0)


def test_fully_matched_arbitrage():
    trades = [trade(1000, 5, 10, 100), trade(6, 1001, 10, 103, "B")]
    p = firm_pnl(firm([attempt(1000, 1001, 10)]), trades, final_mid=999.0)
    assert (p.cash, p.position, p.total) == (30.0, 0, 30.0)
    assert (p.matched, p.inventory) == (30.0, 0.0)
    assert (p.both_legs, p.fully_matched, p.one_leg, p.no_legs) == (1, 1, 0, 0)
    assert (p.fills, p.volume) == (2, 20)


def test_one_leg_left_is_marked_to_final_mid():
    trades = [trade(1000, 5, 10, 100)]           # bought 10 at 100; the sell missed
    p = firm_pnl(firm([attempt(1000, 1001, 10)]), trades, final_mid=98.0)
    assert p.position == 10
    assert p.total == pytest.approx(-1000 + 10 * 98)   # -20: inventory loss
    assert p.matched == 0 and p.inventory == pytest.approx(-20)
    assert (p.one_leg, p.both_legs) == (1, 0)


def test_partial_fill_on_one_leg():
    # Buy 10 @ 100 fully, sell only 4 @ 103: 4 matched, 6 left long.
    trades = [trade(1000, 5, 10, 100), trade(6, 1001, 4, 103, "B")]
    p = firm_pnl(firm([attempt(1000, 1001, 10)]), trades, final_mid=101.0)
    assert p.position == 6
    assert p.matched == pytest.approx(4 * 3)
    assert p.total == pytest.approx(-1000 + 412 + 6 * 101)
    assert p.inventory == pytest.approx(p.total - p.matched)
    assert (p.both_legs, p.fully_matched) == (1, 0)


def test_leg_filled_in_several_trades_uses_average_price():
    trades = [trade(1000, 5, 4, 100), trade(1000, 7, 6, 101), trade(8, 1001, 10, 103, "B")]
    p = firm_pnl(firm([attempt(1000, 1001, 10, buy_price=101)]), trades, final_mid=0.0)
    assert p.matched == pytest.approx(10 * (103 - 100.6))
    assert p.total == pytest.approx(p.matched)


def test_missed_attempt_and_other_peoples_trades_ignored():
    trades = [trade(1, 2, 50, 100)]
    p = firm_pnl(firm([attempt(1000, 1001, 10)]), trades, final_mid=100.0)
    assert (p.total, p.fills, p.no_legs) == (0.0, 0, 1)


def test_dollars_conversion():
    p = firm_pnl(firm([]), [], final_mid=0.0)
    assert p.dollars(250) == pytest.approx(2.5)

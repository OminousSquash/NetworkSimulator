import numpy as np
import pytest

from hftsim.exchange.orderbook import OrderBook
from hftsim.messages import NewOrder


def buy(oid, price, qty):
    return NewOrder(oid, "BUY", price, qty)


def sell(oid, price, qty):
    return NewOrder(oid, "SELL", price, qty)


def mkt(oid, side, qty):
    return NewOrder(oid, side, None, qty, market=True)


def level_ids(book_side):
    """{price: [order_ids oldest first]} for one side of the book."""
    return {p: list(level.keys()) for p, level in book_side.items()}


@pytest.fixture
def book():
    return OrderBook("A")


# ------------------------------------------------------------------ resting

def test_empty_book(book):
    assert book.best_bid() is None and book.best_ask() is None
    tob = book.top_of_book(0.0)
    assert (tob.bid_price, tob.bid_quantity, tob.ask_price, tob.ask_quantity) == (None, 0, None, 0)


def test_non_crossing_orders_rest(book):
    assert book.add(buy(1, 100, 5), 0.0) == []
    assert book.add(sell(2, 102, 7), 0.0) == []
    assert book.best_bid() == (100, 5)
    assert book.best_ask() == (102, 7)


def test_level_quantity_is_summed(book):
    book.add(buy(1, 100, 5), 0.0)
    book.add(buy(2, 100, 3), 0.0)
    book.add(buy(3, 99, 50), 0.0)
    assert book.best_bid() == (100, 8)


def test_top_of_book_snapshot(book):
    book.add(buy(1, 100, 5), 0.0)
    book.add(sell(2, 102, 7), 0.0)
    tob = book.top_of_book(3.5)
    assert (tob.venue, tob.time) == ("A", 3.5)
    assert (tob.bid_price, tob.bid_quantity, tob.ask_price, tob.ask_quantity) == (100, 5, 102, 7)


# ------------------------------------------------------------------ matching

def test_crossing_buy_trades_at_resting_price(book):
    book.add(sell(1, 101, 5), 0.0)
    (t,) = book.add(buy(2, 103, 5), 1.0)
    assert (t.buyer_id, t.seller_id, t.price, t.quantity, t.aggressor) == (2, 1, 101, 5, "BUY")
    assert t.time_of_trade == 1.0 and t.venue == "A"
    assert book.best_ask() is None and book.best_bid() is None  # fully filled, nothing rests


def test_crossing_sell_trades_at_resting_price(book):
    book.add(buy(1, 101, 5), 0.0)
    (t,) = book.add(sell(2, 99, 5), 1.0)
    assert (t.buyer_id, t.seller_id, t.price, t.quantity, t.aggressor) == (1, 2, 101, 5, "SELL")


def test_time_priority_within_level(book):
    book.add(buy(1, 100, 5), 0.0)
    book.add(buy(2, 100, 5), 0.0)
    trades = book.add(sell(3, 100, 7), 1.0)
    assert [(t.buyer_id, t.quantity) for t in trades] == [(1, 5), (2, 2)]
    assert level_ids(book.bids) == {100: [2]}
    assert book.best_bid() == (100, 3)


def test_sweep_multiple_levels_then_rest(book):
    book.add(sell(1, 101, 5), 0.0)
    book.add(sell(2, 102, 5), 0.0)
    book.add(sell(3, 104, 5), 0.0)
    trades = book.add(buy(4, 102, 12), 1.0)
    assert [(t.seller_id, t.price, t.quantity) for t in trades] == [(1, 101, 5), (2, 102, 5)]
    assert book.best_bid() == (102, 2)   # remainder rests at its limit
    assert book.best_ask() == (104, 5)   # stopped before the level above the limit
    assert level_ids(book.asks) == {104: [3]}


def test_trade_ids_increase(book):
    book.add(sell(1, 101, 1), 0.0)
    book.add(sell(2, 101, 1), 0.0)
    trades = book.add(buy(3, 101, 2), 0.0)
    assert [t.trade_id for t in trades] == [1, 2]


def test_market_buy_sweeps_and_drops_remainder(book):
    book.add(sell(1, 101, 3), 0.0)
    book.add(sell(2, 105, 4), 0.0)
    trades = book.add(mkt(3, "BUY", 50), 1.0)
    assert [(t.price, t.quantity) for t in trades] == [(101, 3), (105, 4)]
    assert book.best_ask() is None
    assert book.best_bid() is None       # market orders never rest
    assert 3 not in book.order_index


def test_market_sell_into_empty_book_does_nothing(book):
    assert book.add(mkt(1, "SELL", 10), 0.0) == []
    assert book.best_bid() is None and book.best_ask() is None


def test_filled_orders_leave_index(book):
    book.add(sell(1, 101, 5), 0.0)
    book.add(buy(2, 101, 5), 0.0)
    assert book.order_index == {}
    assert not book.asks and not book.bids


# ------------------------------------------------------------------ cancel

def test_cancel_from_middle_keeps_queue_order(book):
    for oid in (1, 2, 3):
        book.add(buy(oid, 100, 5), 0.0)
    assert book.cancel(2) is True
    assert level_ids(book.bids) == {100: [1, 3]}
    assert 2 not in book.order_index


def test_cancel_last_order_removes_level(book):
    book.add(sell(1, 102, 5), 0.0)
    book.add(sell(2, 103, 5), 0.0)
    assert book.cancel(1) is True
    assert book.best_ask() == (103, 5)


def test_cancel_unknown_or_filled_returns_false(book):
    assert book.cancel(999) is False
    book.add(sell(1, 101, 5), 0.0)
    book.add(buy(2, 101, 5), 0.0)       # fills order 1
    assert book.cancel(1) is False
    book.add(buy(3, 90, 1), 0.0)
    assert book.cancel(3) is True
    assert book.cancel(3) is False       # second cancel of the same order


def test_cancelled_order_is_not_matched(book):
    book.add(buy(1, 100, 5), 0.0)
    book.add(buy(2, 100, 5), 0.0)
    book.cancel(1)
    (t,) = book.add(sell(3, 100, 5), 1.0)
    assert t.buyer_id == 2


# ------------------------------------------------------------------ validation

@pytest.mark.parametrize("order", [
    NewOrder(1, "buy", 100, 5),          # wrong case
    NewOrder(1, "BUY", 100, 0),          # zero quantity
    NewOrder(1, "SELL", 100, -3),        # negative quantity
    NewOrder(1, "BUY", None, 5),         # limit order without a price
])
def test_malformed_orders_rejected(book, order):
    with pytest.raises(ValueError):
        book.add(order, 0.0)


def test_duplicate_resting_id_rejected(book):
    book.add(buy(1, 100, 5), 0.0)
    with pytest.raises(ValueError):
        book.add(buy(1, 99, 5), 0.0)


# ------------------------------------------------------------------ invariants

def test_random_flow_keeps_book_consistent():
    """Throw a few thousand random orders and cancels at the book and check
    the invariants after every step: never crossed, no empty levels, and the
    index matches exactly what is resting."""
    rng = np.random.default_rng(0)
    book = OrderBook("A")
    live = []
    for oid in range(1, 5001):
        r = rng.random()
        if r < 0.3 and live:
            book.cancel(live.pop(rng.integers(len(live))))
        else:
            side = "BUY" if rng.random() < 0.5 else "SELL"
            if r > 0.95:
                book.add(mkt(oid, side, int(rng.integers(1, 20))), 0.0)
            else:
                book.add(NewOrder(oid, side, int(rng.integers(95, 106)), int(rng.integers(1, 20))), 0.0)
                live.append(oid)

        bid, ask = book.best_bid(), book.best_ask()
        if bid and ask:
            assert bid[0] < ask[0], "book is crossed"
        for side_name, book_side in (("BUY", book.bids), ("SELL", book.asks)):
            for price, level in book_side.items():
                assert level, "empty level left behind"
                for o_id, o in level.items():
                    assert o.quantity > 0
                    assert book.order_index[o_id] == (side_name, price)
        resting = sum(len(l) for l in book.bids.values()) + sum(len(l) for l in book.asks.values())
        assert resting == len(book.order_index)


# ------------------------------------------------------------------ immediate-or-cancel

def ioc(oid, side, price, qty):
    return NewOrder(oid, side, price, qty, ioc=True)


def test_ioc_fills_what_crosses_and_drops_the_rest(book):
    book.add(sell(1, 101, 3), 0.0)
    book.add(sell(2, 102, 3), 0.0)
    trades = book.add(ioc(3, "BUY", 101, 10), 1.0)
    assert [(t.price, t.quantity) for t in trades] == [(101, 3)]   # respects its limit
    assert book.best_bid() is None                                   # remainder not rested
    assert 3 not in book.order_index
    assert book.best_ask() == (102, 3)


def test_ioc_that_does_not_cross_leaves_no_trace(book):
    book.add(buy(1, 100, 5), 0.0)
    assert book.add(ioc(2, "SELL", 101, 5), 1.0) == []
    assert book.best_ask() is None and book.best_bid() == (100, 5)


def test_ioc_fully_filled_sell(book):
    book.add(buy(1, 100, 5), 0.0)
    (t,) = book.add(ioc(2, "SELL", 100, 5), 1.0)
    assert (t.buyer_id, t.seller_id, t.quantity, t.aggressor) == (1, 2, 5, "SELL")
    assert book.best_bid() is None

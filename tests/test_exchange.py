from pathlib import Path

import numpy as np
import pytest

from hftsim.exchange.exchange import Exchange
from hftsim.messages import NewOrder, CancelOrder, Trade, TopOfBook
from hftsim.network import Constant, Link, Network
from hftsim.simulator_engine.simulator import Simulator

ROOT = Path(__file__).resolve().parent.parent


class FakeSim:
    """Stands in for Simulator: just a clock."""

    def __init__(self, time=0.0):
        self.time = time


class FakeNetwork:
    """Records send() calls instead of delivering them."""

    def __init__(self):
        self.sent = []

    def send(self, src, dst, msg):
        self.sent.append((src, dst, msg))


class Recorder:
    """A subscriber endpoint that records what it receives and when."""

    def __init__(self, sim):
        self.sim, self.received = sim, []

    def receive(self, msg):
        self.received.append((self.sim.time, msg))


def buy(oid, price, qty):
    return NewOrder(oid, "BUY", price, qty)


def sell(oid, price, qty):
    return NewOrder(oid, "SELL", price, qty)


@pytest.fixture
def net():
    return FakeNetwork()


def exchange(net, subscribers=("firm",)):
    return Exchange(FakeSim(time=10.0), "A", list(subscribers), net)


# ---------------------------------------------------------------- what is published

def test_resting_order_publishes_top_of_book(net):
    ex = exchange(net)
    ex.receive(buy(1, 100, 5))
    (src, dst, msg), = net.sent
    assert (src, dst) == ("A", "firm")
    assert isinstance(msg, TopOfBook)
    assert (msg.venue, msg.time, msg.bid_price, msg.bid_quantity, msg.ask_price) == ("A", 10.0, 100, 5, None)


def test_order_behind_best_publishes_nothing(net):
    ex = exchange(net)
    ex.receive(buy(1, 100, 5))
    net.sent.clear()
    ex.receive(buy(2, 99, 5))   # below the best bid: top of book unchanged
    assert net.sent == []
    assert len(ex.tob_history) == 1


def test_quantity_change_at_best_is_published(net):
    ex = exchange(net)
    ex.receive(buy(1, 100, 5))
    net.sent.clear()
    ex.receive(buy(2, 100, 3))
    (_, _, msg), = net.sent
    assert msg.bid_quantity == 8


def test_crossing_order_publishes_trades_then_top_of_book(net):
    ex = exchange(net)
    ex.receive(sell(1, 101, 5))
    net.sent.clear()
    ex.receive(buy(2, 101, 3))
    assert [type(m) for _, _, m in net.sent] == [Trade, TopOfBook]
    trade = net.sent[0][2]
    assert (trade.buyer_id, trade.seller_id, trade.quantity, trade.price) == (2, 1, 3, 101)
    assert net.sent[1][2].ask_quantity == 2
    assert ex.trades == [trade]


def test_cancel_at_best_publishes_and_miss_is_counted(net):
    ex = exchange(net)
    ex.receive(sell(1, 101, 5))
    ex.receive(sell(2, 103, 5))
    net.sent.clear()
    ex.receive(CancelOrder(1))
    (_, _, msg), = net.sent
    assert msg.ask_price == 103
    net.sent.clear()
    ex.receive(CancelOrder(999))
    assert net.sent == []
    assert ex.cancel_misses == 1


def test_every_subscriber_gets_the_same_snapshot(net):
    ex = exchange(net, subscribers=("near", "far"))
    ex.receive(buy(1, 100, 5))
    assert [dst for _, dst, _ in net.sent] == ["near", "far"]
    assert net.sent[0][2] is net.sent[1][2]


def test_no_subscribers_sends_nothing(net):
    ex = exchange(net, subscribers=())
    ex.receive(buy(1, 100, 5))
    assert net.sent == []
    assert len(ex.tob_history) == 1


def test_unexpected_message_type_raises(net):
    with pytest.raises(TypeError):
        exchange(net).receive("not a message")


def test_duplicate_subscribers_rejected(net):
    with pytest.raises(ValueError):
        exchange(net, subscribers=("firm", "firm"))


# ---------------------------------------------------------------- through the real network

def test_delivered_through_real_network_with_delay():
    """Orders reach the exchange; its market data reaches the firm at
    send time + link delay, via the real heap and network."""
    sim = Simulator(horizon=10.0)
    net = Network(sim)
    net.add_link(Link("A", "firm", Constant(0.5)))
    sim.add_source(iter([(1.0, "A", sell(1, 101, 5)), (2.0, "A", buy(2, 101, 5))]))
    sim.register("A", Exchange(sim, "A", ["firm"], net))
    firm = Recorder(sim)
    sim.register("firm", firm)
    sim.run()
    got = [(t, type(m).__name__) for t, m in firm.received]
    assert got == [(1.5, "TopOfBook"), (2.5, "Trade"), (2.5, "TopOfBook")]
    assert firm.received[0][1].time == 1.0   # the snapshot is from send time, not arrival


def test_synthetic_flow_two_venues_through_network():
    from hftsim.data.synthetic import load_params, CalibratedFlow
    from hftsim.data.fundamental import FundamentalPrice

    params = load_params(ROOT / "params/mine.yaml")
    rng = np.random.default_rng(7)
    r_mid, r_a, r_b = rng.spawn(3)
    fund = FundamentalPrice.from_params(params["mid"], params["start_mid_ticks"], r_mid, horizon=120.0)

    sim = Simulator(horizon=60.0)
    net = Network(sim)
    net.add_link(Link("A", "firm", Constant(0.0003)))
    net.add_link(Link("B", "firm", Constant(0.0021)))
    sim.add_source(CalibratedFlow(params, fund, r_a, "A").events(120.0))
    sim.add_source(CalibratedFlow(params, fund, r_b, "B").events(120.0))
    sim.register("A", Exchange(sim, "A", ["firm"], net))
    sim.register("B", Exchange(sim, "B", ["firm"], net))
    firm = Recorder(sim)
    sim.register("firm", firm)
    sim.run()

    for venue in ("A", "B"):
        ex = sim.endpoints[venue]
        assert ex.trades, f"no trades on {venue}"
        for tob in ex.tob_history:
            if tob.bid_price is not None and tob.ask_price is not None:
                assert tob.bid_price < tob.ask_price
    assert {m.venue for _, m in firm.received} == {"A", "B"}
    for t, m in firm.received:
        sent = m.time if isinstance(m, TopOfBook) else m.time_of_trade
        expected = 0.0003 if m.venue == "A" else 0.0021
        assert t - sent == pytest.approx(expected)

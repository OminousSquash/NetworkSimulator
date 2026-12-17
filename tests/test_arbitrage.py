import pytest

from hftsim.firm.arbitrage import FIRM_ID_START, ArbitrageFirm
from hftsim.messages import NewOrder, Trade, TopOfBook


class FakeSim:
    def __init__(self):
        self.time = 0.0


class FakeNetwork:
    """Records sends; reports a fixed one-way delay to and from each venue."""

    def __init__(self, delays):
        self.delays = delays
        self.sent = []

    def send(self, src, dst, msg):
        self.sent.append((dst, msg))

    def mean_delay(self, src, dst):
        return self.delays[dst if dst in self.delays else src]


def tob(venue, bid, bid_q, ask, ask_q, time=0.0):
    return TopOfBook(venue, time, bid, bid_q, ask, ask_q)


@pytest.fixture
def setup():
    sim = FakeSim()
    net = FakeNetwork({"A": 0.001, "B": 0.002})
    firm = ArbitrageFirm(sim, "firm", net, ["A", "B"], min_edge=1, max_qty=50, max_position=200)
    return sim, net, firm


def test_no_orders_until_both_venues_seen(setup):
    sim, net, firm = setup
    firm.receive(tob("A", 105, 10, 106, 10))
    assert net.sent == []


def test_crossed_venues_send_ioc_buy_and_sell(setup):
    sim, net, firm = setup
    firm.receive(tob("A", 100, 30, 101, 30))
    firm.receive(tob("B", 103, 20, 104, 20))   # B's bid 103 > A's ask 101
    (dst1, buy), (dst2, sell) = net.sent
    assert (dst1, buy.side, buy.price, buy.quantity, buy.ioc) == ("A", "BUY", 101, 20, True)
    assert (dst2, sell.side, sell.price, sell.quantity, sell.ioc) == ("B", "SELL", 103, 20, True)
    assert buy.order_id >= FIRM_ID_START and sell.order_id == buy.order_id + 1
    (a,) = firm.stats.attempts
    assert (a.buy_venue, a.sell_venue, a.seen_edge, a.quantity) == ("A", "B", 2, 20)


def test_mirror_direction(setup):
    sim, net, firm = setup
    firm.receive(tob("A", 110, 5, 111, 5))
    firm.receive(tob("B", 100, 5, 108, 5))     # A's bid 110 > B's ask 108
    assert [(d, m.side, m.price) for d, m in net.sent] == [("B", "BUY", 108), ("A", "SELL", 110)]


def test_edge_below_minimum_is_ignored():
    sim, net = FakeSim(), FakeNetwork({"A": 0.001, "B": 0.001})
    firm = ArbitrageFirm(sim, "firm", net, ["A", "B"], min_edge=3)
    firm.receive(tob("A", 100, 5, 101, 5))
    firm.receive(tob("B", 103, 5, 104, 5))     # edge 2 < 3
    assert net.sent == []


def test_touching_prices_are_not_an_opportunity(setup):
    sim, net, firm = setup
    firm.receive(tob("A", 100, 5, 101, 5))
    firm.receive(tob("B", 101, 5, 102, 5))     # edge 0
    assert net.sent == []


def test_quantity_capped_by_max_qty(setup):
    sim, net, firm = setup
    firm.receive(tob("A", 100, 500, 101, 500))
    firm.receive(tob("B", 103, 500, 104, 500))
    assert net.sent[0][1].quantity == 50


def test_empty_side_is_ignored(setup):
    sim, net, firm = setup
    firm.receive(tob("A", 100, 5, None, 0))
    firm.receive(tob("B", 103, 5, 104, 5))
    assert net.sent == []


def test_waits_for_quotes_that_reflect_its_own_orders(setup):
    """Legs reach A at 0.001 and B at 0.002. Quotes produced before those
    times are stale (they predate the firm's own orders) and are not acted on,
    even though they still show the opportunity."""
    sim, net, firm = setup
    firm.receive(tob("A", 100, 30, 101, 30))
    firm.receive(tob("B", 103, 20, 104, 20))
    assert len(firm.stats.attempts) == 1

    sim.time = 0.0025
    firm.receive(tob("A", 100, 30, 101, 30, time=0.0005))   # predates the leg reaching A
    firm.receive(tob("B", 103, 21, 104, 20, time=0.0015))   # predates the leg reaching B
    assert len(firm.stats.attempts) == 1

    sim.time = 0.003
    firm.receive(tob("A", 100, 30, 101, 10, time=0.001))    # A after its leg: fresh
    assert len(firm.stats.attempts) == 1                    # B still stale
    firm.receive(tob("B", 103, 5, 104, 20, time=0.002))     # B after its leg: fresh
    assert len(firm.stats.attempts) == 2
    assert firm.stats.attempts[1].quantity == 5


def test_other_venue_pair_not_blocked_by_pending_orders():
    sim, net = FakeSim(), FakeNetwork({"A": 0.001, "B": 0.001, "C": 0.001})
    firm = ArbitrageFirm(sim, "firm", net, ["A", "B", "C"])
    firm.receive(tob("C", 90, 5, 200, 5))
    firm.receive(tob("A", 100, 5, 101, 5))
    firm.receive(tob("B", 103, 5, 104, 5))                  # A -> B attempt; A and B now pending
    firm.receive(tob("C", 106, 5, 200, 5))                  # C's bid beats A's ask, but A is pending
    assert len(firm.stats.attempts) == 1


def test_fills_from_trade_feed_update_position(setup):
    sim, net, firm = setup
    firm.receive(tob("A", 100, 30, 101, 30))
    firm.receive(tob("B", 103, 20, 104, 20))
    buy_id = net.sent[0][1].order_id
    firm.receive(Trade(1, "A", buy_id, 7, 20, 101, "BUY", 0.001))
    firm.receive(Trade(2, "A", 8, 9, 5, 101, "BUY", 0.001))     # someone else's trade
    assert firm.known_position == 20
    assert len(firm.stats.fills) == 1


def test_position_limit_blocks_attempts(setup):
    sim, net, firm = setup
    firm.known_position = 190                  # +20 more could exceed 200
    firm.receive(tob("A", 100, 30, 101, 30))
    firm.receive(tob("B", 103, 20, 104, 20))
    assert net.sent == [] and firm.stats.skipped_position == 1


def test_owns_only_ids_it_issued(setup):
    sim, net, firm = setup
    assert not firm.owns(FIRM_ID_START)        # nothing issued yet
    firm.receive(tob("A", 100, 30, 101, 30))
    firm.receive(tob("B", 103, 20, 104, 20))
    assert firm.owns(FIRM_ID_START) and firm.owns(FIRM_ID_START + 1)
    assert not firm.owns(FIRM_ID_START + 2) and not firm.owns(5)


def test_invalid_parameters():
    sim, net = FakeSim(), FakeNetwork({})
    with pytest.raises(ValueError):
        ArbitrageFirm(sim, "f", net, ["A"])
    with pytest.raises(ValueError):
        ArbitrageFirm(sim, "f", net, ["A", "B"], min_edge=0)
    with pytest.raises(TypeError):
        ArbitrageFirm(sim, "f", net, ["A", "B"]).receive(NewOrder(1, "BUY", 1, 1))

import pytest

from hftsim.firm.arbitrage import FIRM_ID_START, WAKE_EPSILON, ArbitrageFirm, UnwindCheck
from hftsim.messages import NewOrder, Trade, TopOfBook


class FakeSim:
    def __init__(self):
        self.time = 0.0
        self.scheduled = []  # (time, endpoint, msg) the firm scheduled for itself

    def schedule(self, t, name, msg):
        self.scheduled.append((t, name, msg))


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


# ------------------------------------------------------------------ unwind

@pytest.fixture
def unwinder():
    sim = FakeSim()
    net = FakeNetwork({"A": 0.001, "B": 0.002})
    firm = ArbitrageFirm(sim, "firm", net, ["A", "B"], max_qty=50, unwind=True)
    return sim, net, firm


def _one_legged_attempt(sim, net, firm):
    """A -> B attempt for 20 where only the buy at A fills: firm ends up long 20."""
    firm.receive(tob("A", 100, 30, 101, 30))
    firm.receive(tob("B", 103, 20, 104, 20))
    buy_id = net.sent[0][1].order_id
    sim.time = 0.002                                  # A's report back after 2 x 0.001
    firm.receive(Trade(1, "A", buy_id, 7, 20, 101, "BUY", 0.001))
    return buy_id


def test_no_unwind_timer_when_disabled(setup):
    sim, net, firm = setup
    firm.receive(tob("A", 100, 30, 101, 30))
    firm.receive(tob("B", 103, 20, 104, 20))
    assert sim.scheduled == []


def test_wake_up_scheduled_one_round_trip_after_send(unwinder):
    sim, net, firm = unwinder
    firm.receive(tob("A", 100, 30, 101, 30))
    firm.receive(tob("B", 103, 20, 104, 20))
    # The slower venue, B, sets the round trip: 2 x 0.002.
    assert firm.pending_until == pytest.approx(0.004)
    assert sim.scheduled[-1][0] == pytest.approx(0.004 + WAKE_EPSILON)
    assert sim.scheduled[-1][1:] == ("firm", UnwindCheck())


def test_does_not_unwind_while_reports_are_in_flight(unwinder):
    sim, net, firm = unwinder
    _one_legged_attempt(sim, net, firm)
    assert firm.known_position == 20
    sim.time = 0.003                                  # B's report not due until 0.004
    firm.receive(tob("A", 100, 30, 101, 30, time=0.002))
    assert len(net.sent) == 2 and firm.stats.unwinds == []


def test_long_position_unwound_at_best_fresh_bid(unwinder):
    sim, net, firm = unwinder
    _one_legged_attempt(sim, net, firm)
    sim.time = 0.003
    firm.receive(tob("A", 99, 50, 101, 30, time=0.002))
    firm.receive(tob("B", 100, 8, 102, 30, time=0.003))
    sim.time = 0.004 + WAKE_EPSILON
    firm.receive(UnwindCheck())
    dst, order = net.sent[-1]
    # B's bid of 100 beats A's 99; only the 8 shown there are offered.
    assert (dst, order.side, order.price, order.quantity, order.ioc) == ("B", "SELL", 100, 8, True)
    (u,) = firm.stats.unwinds
    assert (u.venue, u.position_before, u.order_id) == ("B", 20, order.order_id)
    assert firm.owns(order.order_id)


def test_short_position_unwound_by_buying_at_lowest_ask(unwinder):
    sim, net, firm = unwinder
    firm.known_position = -15
    firm.view["A"] = tob("A", 90, 5, 104, 50)
    firm.receive(tob("B", 90, 5, 103, 50))
    dst, order = net.sent[-1]
    assert (dst, order.side, order.price, order.quantity) == ("B", "BUY", 103, 15)


def test_equal_prices_prefer_nearer_venue(unwinder):
    sim, net, firm = unwinder
    firm.known_position = 10
    firm.receive(tob("B", 100, 50, 110, 50))          # B alone: sells there at once
    assert net.sent[-1][0] == "B"
    net.sent.clear()
    firm2 = ArbitrageFirm(sim, "f2", net, ["A", "B"], unwind=True)
    firm2.known_position = 10
    firm2.view["B"] = tob("B", 100, 50, 110, 50)
    firm2.receive(tob("A", 100, 50, 110, 50))
    assert net.sent[-1][0] == "A"                     # same bid, A is 1 ms away vs 2 ms


def test_unwind_retries_after_a_miss(unwinder):
    sim, net, firm = unwinder
    firm.known_position = 10
    firm.receive(tob("A", 100, 50, 110, 50))          # unwind to A, back by 0.002
    assert len(firm.stats.unwinds) == 1
    sim.time = 0.002 + WAKE_EPSILON                   # missed: no fill came back
    firm.receive(UnwindCheck())
    assert len(firm.stats.unwinds) == 1               # A's quote predates the order: not fresh
    firm.receive(tob("A", 99, 50, 110, 50, time=0.0015))
    assert len(firm.stats.unwinds) == 2 and net.sent[-1][1].price == 99


def test_flat_firm_never_unwinds(unwinder):
    sim, net, firm = unwinder
    firm.receive(tob("A", 100, 50, 110, 50))
    firm.receive(UnwindCheck())
    assert firm.stats.unwinds == []


def test_no_unwind_on_a_quote_arriving_with_the_other_legs_report():
    """Equal delays: both legs' reports come back at the same instant. A's
    report and quote are processed first; the firm must not unwind the +20
    it briefly sees before B's sell report, from the same instant, arrives."""
    sim, net = FakeSim(), FakeNetwork({"A": 0.001, "B": 0.001})
    firm = ArbitrageFirm(sim, "firm", net, ["A", "B"], unwind=True)
    firm.receive(tob("A", 100, 30, 101, 30))
    firm.receive(tob("B", 103, 20, 104, 20))
    buy_id, sell_id = net.sent[0][1].order_id, net.sent[1][1].order_id
    sim.time = firm.pending_until                     # both reports due now
    firm.receive(Trade(1, "A", buy_id, 7, 20, 101, "BUY", 0.001))
    firm.receive(tob("A", 100, 30, 101, 10, time=0.001))
    assert firm.stats.unwinds == []
    firm.receive(Trade(2, "B", 8, sell_id, 20, 103, "SELL", 0.001))
    sim.time = firm.pending_until + WAKE_EPSILON
    firm.receive(UnwindCheck())
    assert firm.known_position == 0 and firm.stats.unwinds == []

"""Cross-venue arbitrage firm: the simplest reasonable strategy.

On every market-data update the firm looks at the latest top of book it has
*received* from each venue (stale by the link delay). If some venue's best
bid is above another venue's best ask by at least `min_edge` ticks, it sends
an immediate-or-cancel buy at the cheap venue's ask and an IOC sell at the
dear venue's bid, through the network, at the same moment.

Each leg arrives after its own link delay. If prices have moved by then, a
leg partly or wholly misses and the firm is left holding inventory. That
legging risk is how network delay turns into lost profit.

The firm has no private fill messages yet. It learns about its fills from
the venues' public trade feed (its order ids are in a reserved range), which
also arrives after the link delay.

After sending, the firm will not act on a venue's quote until it has a
snapshot produced at or after the moment its own order reached that venue.
Otherwise it would see its own pre-trade quote again (the post-trade update
is still in flight) and fire into liquidity it has already taken.
"""

from dataclasses import dataclass, field
from itertools import permutations

from hftsim.messages import NewOrder, Trade, TopOfBook

FIRM_ID_START = 1_000_000_000  # synthetic flow numbers its orders from 1 per venue


@dataclass
class Attempt:
    """One arbitrage: a buy leg and a sell leg sent together."""
    time: float
    buy_venue: str
    sell_venue: str
    quantity: int
    buy_price: int     # the ask the firm saw at buy_venue
    sell_price: int    # the bid the firm saw at sell_venue
    buy_id: int
    sell_id: int
    seen_edge: int     # sell_price - buy_price, in ticks, as seen when sending


@dataclass
class FirmStats:
    attempts: list[Attempt] = field(default_factory=list)
    fills: list[Trade] = field(default_factory=list)  # own fills as reported by the trade feed
    skipped_position: int = 0  # opportunities skipped because of the position limit


class ArbitrageFirm:
    def __init__(self, simulator, name: str, network, venues: list[str],
                 min_edge: int = 1, max_qty: int = 100, max_position: int = 1000,
                 id_start: int = FIRM_ID_START):
        if len(venues) < 2:
            raise ValueError(f"{name}: arbitrage needs at least two venues, got {venues}")
        if min_edge < 1:
            raise ValueError(f"{name}: min_edge must be at least 1 tick, got {min_edge}")
        if max_qty < 1 or max_position < 1:
            raise ValueError(f"{name}: max_qty and max_position must be positive")
        self.simulator = simulator
        self.name = name
        self.network = network
        self.venues = list(venues)
        self.min_edge = min_edge
        self.max_qty = max_qty
        self.max_position = max_position
        self.id_start = id_start
        self._next_id = id_start

        self.view: dict[str, TopOfBook] = {}  # latest snapshot received per venue
        self.known_position = 0               # from fills seen on the trade feed (delayed)
        # venue -> when the firm's latest order is expected to reach it. Quotes
        # produced before then do not reflect that order, so are not acted on.
        self.awaiting: dict[str, float] = {}
        self.stats = FirmStats()

    # ------------------------------------------------------------ helpers

    def owns(self, order_id: int) -> bool:
        return self.id_start <= order_id < self._next_id

    def _new_id(self) -> int:
        oid = self._next_id
        self._next_id += 1
        return oid

    def _fresh(self, venue: str) -> bool:
        """True if the latest quote from venue was produced after our last
        order to it arrived, so it already reflects that order."""
        snapshot = self.view.get(venue)
        return snapshot is not None and snapshot.time >= self.awaiting.get(venue, -1.0)

    # ------------------------------------------------------------ events

    def receive(self, msg) -> None:
        if isinstance(msg, TopOfBook):
            if msg.venue in self.venues:
                self.view[msg.venue] = msg
                self._consider()
        elif isinstance(msg, Trade):
            self._record_fill(msg)
        else:
            raise TypeError(f"{self.name}: unexpected message {msg!r}")

    def _record_fill(self, trade: Trade) -> None:
        if self.owns(trade.buyer_id):
            self.known_position += trade.quantity
            self.stats.fills.append(trade)
        if self.owns(trade.seller_id):
            self.known_position -= trade.quantity
            self.stats.fills.append(trade)

    def _consider(self) -> None:
        now = self.simulator.time
        best = None  # (edge, buy_venue, sell_venue)
        for buy_v, sell_v in permutations(self.venues, 2):
            if not (self._fresh(buy_v) and self._fresh(sell_v)):
                continue
            buy_side, sell_side = self.view[buy_v], self.view[sell_v]
            if buy_side.ask_price is None or sell_side.bid_price is None:
                continue
            edge = sell_side.bid_price - buy_side.ask_price
            if edge >= self.min_edge and (best is None or edge > best[0]):
                best = (edge, buy_v, sell_v)
        if best is None:
            return

        edge, buy_v, sell_v = best
        ask, bid = self.view[buy_v], self.view[sell_v]
        qty = min(ask.ask_quantity, bid.bid_quantity, self.max_qty)
        # Both legs are sent together; if one misses, position moves by up to qty.
        if abs(self.known_position) + qty > self.max_position:
            self.stats.skipped_position += 1
            return

        buy_id, sell_id = self._new_id(), self._new_id()
        self.network.send(self.name, buy_v, NewOrder(buy_id, "BUY", ask.ask_price, qty, ioc=True))
        self.network.send(self.name, sell_v, NewOrder(sell_id, "SELL", bid.bid_price, qty, ioc=True))
        self.stats.attempts.append(Attempt(now, buy_v, sell_v, qty, ask.ask_price, bid.bid_price,
                                           buy_id, sell_id, edge))
        for v in (buy_v, sell_v):
            self.awaiting[v] = now + self.network.mean_delay(self.name, v)

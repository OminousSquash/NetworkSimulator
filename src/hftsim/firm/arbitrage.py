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

Unwinding (optional, `unwind=True`): when a leg misses, the firm is left
holding shares it never meant to keep. Without unwinding that inventory is
carried to the end of the run and marked to the final mid, so profit depends
on where the price happens to drift. With unwinding, the firm waits until
every order it has in flight has had time to come back (one round trip
after its latest send), so its known position is complete, and if it is not
flat it sends an IOC order to close the position at the best price it can
see: sell at the highest fresh bid if long, buy at the lowest fresh ask if
short, at most the quantity shown. If that misses or only partly fills, it
tries again after the next round trip.
"""

from dataclasses import dataclass, field
from itertools import permutations

from hftsim.messages import NewOrder, Trade, TopOfBook

FIRM_ID_START = 1_000_000_000  # synthetic flow numbers its orders from 1 per venue

# A self-addressed wake-up is scheduled this long after the last in-flight
# report is due, so that report (which arrives at the same instant, up to
# float rounding) is processed first. 1 ns is far below any link delay.
WAKE_EPSILON = 1e-9


@dataclass(frozen=True)
class UnwindCheck:
    """Timer message the firm schedules to itself: "your orders should all be
    back by now; check whether you need to unwind"."""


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
class Unwind:
    """One order sent to close inventory left by missed legs."""
    time: float
    venue: str
    side: str
    quantity: int
    price: int
    order_id: int
    position_before: int  # known position when it was sent


@dataclass
class FirmStats:
    attempts: list[Attempt] = field(default_factory=list)
    unwinds: list[Unwind] = field(default_factory=list)
    fills: list[Trade] = field(default_factory=list)  # own fills as reported by the trade feed
    skipped_position: int = 0  # opportunities skipped because of the position limit


class ArbitrageFirm:
    def __init__(self, simulator, name: str, network, venues: list[str],
                 min_edge: int = 1, max_qty: int = 100, max_position: int = 1000,
                 unwind: bool = False, id_start: int = FIRM_ID_START):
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
        self.unwind = unwind
        self.id_start = id_start
        self._next_id = id_start

        self.view: dict[str, TopOfBook] = {}  # latest snapshot received per venue
        self.known_position = 0               # from fills seen on the trade feed (delayed)
        # venue -> when the firm's latest order is expected to reach it. Quotes
        # produced before then do not reflect that order, so are not acted on.
        self.awaiting: dict[str, float] = {}
        # When the reports for every order sent so far will have come back.
        self.pending_until = float("-inf")  # nothing sent yet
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
                self._maybe_unwind()  # a new quote may be what an unwind was waiting for
        elif isinstance(msg, Trade):
            self._record_fill(msg)
        elif isinstance(msg, UnwindCheck):
            self._maybe_unwind()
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
        self._sent_to(buy_v, sell_v)

    def _sent_to(self, *venues: str) -> None:
        """Book-keeping after sending orders to these venues."""
        now = self.simulator.time
        for v in venues:
            self.awaiting[v] = now + self.network.mean_delay(self.name, v)
            back = now + self.network.mean_delay(self.name, v) + self.network.mean_delay(v, self.name)
            if back > self.pending_until:
                self.pending_until = back
                if self.unwind:
                    self.simulator.schedule(back + WAKE_EPSILON, self.name, UnwindCheck())

    def _maybe_unwind(self) -> None:
        """If nothing is in flight and the firm is not flat, send one IOC order
        towards flat at the best fresh price. If no venue has a usable quote,
        do nothing: the next quote that arrives calls this again."""
        if not self.unwind or self.known_position == 0:
            return
        # Reports due exactly at pending_until may not all have been processed
        # yet (two venues with equal delays report at the same instant), so the
        # firm counts as busy until its wake-up at pending_until + WAKE_EPSILON.
        if self.simulator.time < self.pending_until + WAKE_EPSILON:
            return  # some report may still be on its way; a wake-up is scheduled
        long = self.known_position > 0
        best = None  # (key, venue, price, shown quantity)
        for v in self.venues:
            if not self._fresh(v):
                continue
            q = self.view[v]
            price, shown = (q.bid_price, q.bid_quantity) if long else (q.ask_price, q.ask_quantity)
            if price is None:
                continue
            # Best price first (highest bid / lowest ask), then the nearest venue.
            key = (-price if long else price, self.network.mean_delay(self.name, v))
            if best is None or key < best[0]:
                best = (key, v, price, shown)
        if best is None:
            return
        _, venue, price, shown = best
        qty = min(abs(self.known_position), shown)
        side = "SELL" if long else "BUY"
        oid = self._new_id()
        self.network.send(self.name, venue, NewOrder(oid, side, price, qty, ioc=True))
        self.stats.unwinds.append(Unwind(self.simulator.time, venue, side, qty, price, oid,
                                         self.known_position))
        self._sent_to(venue)

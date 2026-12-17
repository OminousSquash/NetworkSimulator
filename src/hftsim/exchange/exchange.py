from hftsim.simulator_engine.simulator import Simulator
from hftsim.exchange.orderbook import OrderBook
from hftsim.messages import NewOrder, CancelOrder, Trade, TopOfBook


class Exchange:
    """One venue: an order book wired into the simulator.

    Inbound messages arrive through receive(), called by the simulator.
    Everything outbound (trades, top-of-book updates) is handed to the
    network, which decides when each subscriber receives it. The exchange
    never calls another component directly and knows nothing about delays.
    """

    def __init__(self, simulator: Simulator, exchange_name: str, subscribers: list[str], network):
        if len(set(subscribers)) != len(subscribers):
            raise ValueError(f"{exchange_name}: duplicate subscribers {subscribers}")
        self.simulator = simulator
        self.exchange_name = exchange_name
        self.subscribers = list(subscribers)  # endpoint names that receive market data
        self.network = network
        self.book = OrderBook(exchange_name)

        # Local record of what happened, for metrics and validation later.
        self.trades: list[Trade] = []
        self.tob_history: list[TopOfBook] = []
        self.cancel_misses = 0  # cancels for orders no longer resting (filled or unknown)

    def receive(self, msg: NewOrder | CancelOrder) -> None:
        now = self.simulator.time
        top_of_book_before = self.book.top_of_book(now)

        # Only how the book changes depends on the message type.
        trades: list[Trade] = []
        if isinstance(msg, NewOrder):
            trades = self.book.add(msg, now)
        elif isinstance(msg, CancelOrder):
            if not self.book.cancel(msg.order_id):
                self.cancel_misses += 1
        else:
            raise TypeError(f"{self.exchange_name}: unexpected message {msg!r}")

        top_of_book_after = self.book.top_of_book(now)

        # Trades first, then the book state they left behind.
        for trade in trades:
            self.trades.append(trade)
            self._publish(trade)

        if self._tob_changed(top_of_book_before, top_of_book_after):
            self.tob_history.append(top_of_book_after)
            self._publish(top_of_book_after)

    def _publish(self, msg: Trade | TopOfBook) -> None:
        """Send msg to every subscriber; the network applies the delays."""
        for name in self.subscribers:
            self.network.send(self.exchange_name, name, msg)

    @staticmethod
    def _tob_changed(before: TopOfBook, after: TopOfBook) -> bool:
        """Compare prices and quantities only, never the time field."""
        return (
            before.bid_price != after.bid_price
            or before.bid_quantity != after.bid_quantity
            or before.ask_price != after.ask_price
            or before.ask_quantity != after.ask_quantity
        )

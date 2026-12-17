from hftsim.messages import NewOrder, CancelOrder, Trade, TopOfBook
from collections import OrderedDict
from dataclasses import dataclass
from sortedcontainers import SortedDict


@dataclass
class RestingOrder:
    """An order sitting in the book. Separate from NewOrder because its
    quantity shrinks as it is partially filled, and messages should not be
    mutated after they are sent."""
    order_id: int
    side: str       # "BUY" or "SELL"
    price: int      # integer ticks
    quantity: int   # quantity still unfilled


class OrderBook:
    def __init__(self, venue: str):
        self.venue = venue  # stamped on every Trade this book produces

        # Price priority: price (int ticks) -> level.
        # Best bid is self.bids.peekitem(-1), best ask is self.asks.peekitem(0).
        # Each level is an OrderedDict[order_id -> resting order], which keeps
        # time priority (oldest first) and allows O(1) cancel from anywhere.
        self.bids: SortedDict = SortedDict()
        self.asks: SortedDict = SortedDict()

        # order_id -> (side, price), so cancel() can find the right level
        # directly instead of searching every level.
        self.order_index: dict[int, tuple[str, int]] = {}

        # Counter for Trade.trade_id, unique within this book.
        self.next_trade_id = 1

    def _handle_buy_order(self, order: NewOrder, time:float) -> list[Trade]:
        trades: list[Trade] = []
        remaining = order.quantity

        # 1. Match against the asks, best (lowest) price first.
        while remaining > 0 and self.asks:
            best_ask, level = self.asks.peekitem(0)
            if not order.market and best_ask > order.price:
                break  # no longer crosses: the rest of the order can't trade

            # Within the level, fill the oldest orders first (time priority).
            while remaining > 0 and level:
                resting = next(iter(level.values()))
                qty = min(remaining, resting.quantity)
                trades.append(Trade(
                    trade_id=self.next_trade_id,
                    venue=self.venue,
                    buyer_id=order.order_id,
                    seller_id=resting.order_id,
                    quantity=qty,
                    price=best_ask,  # trade at the resting order's price
                    aggressor="BUY",
                    time_of_trade=time,
                ))
                self.next_trade_id += 1
                remaining -= qty
                resting.quantity -= qty
                if resting.quantity == 0:
                    level.popitem(last=False)  # remove the oldest order
                    del self.order_index[resting.order_id]

            if not level:
                del self.asks[best_ask]  # never leave empty levels behind

        # 2. Rest any remainder on the bid side. Market and IOC orders never rest.
        if remaining > 0 and not order.market and not order.ioc:
            if order.price not in self.bids:
                self.bids[order.price] = OrderedDict()
            self.bids[order.price][order.order_id] = RestingOrder(
                order.order_id, "BUY", order.price, remaining)
            self.order_index[order.order_id] = ("BUY", order.price)

        return trades

    def _handle_sell_order(self, order: NewOrder, time:float) -> list[Trade]:
        trades: list[Trade] = []
        remaining = order.quantity

        while remaining > 0 and self.bids:
            # crosses while best bid >= sell price; market orders always cross
            best_bid_price, level = self.bids.peekitem(-1)
            if not order.market and best_bid_price < order.price:
                break

            while remaining > 0 and level:
                top_order = next(iter(level.values()))
                qty_matched = min(remaining, top_order.quantity)
                trades.append(Trade(
                    trade_id=self.next_trade_id,
                    venue=self.venue,
                    buyer_id=top_order.order_id,   # resting order is the buyer
                    seller_id=order.order_id,      # incoming order is the seller
                    quantity=qty_matched,
                    price=best_bid_price,  # trade at the resting order's price
                    aggressor="SELL",
                    time_of_trade=time,
                ))
                self.next_trade_id += 1
                remaining -= qty_matched
                top_order.quantity -= qty_matched
                if top_order.quantity == 0:
                    level.popitem(last=False)
                    del self.order_index[top_order.order_id]

            if not level:
                del self.bids[best_bid_price]  # never leave empty levels behind

        # build resting order (market and IOC orders never rest)
        if remaining > 0 and not order.market and not order.ioc:
            new_resting_sell_order = RestingOrder(
                order_id=order.order_id,
                side=order.side,
                price=order.price,
                quantity=remaining
            )
            self.order_index[new_resting_sell_order.order_id] = ("SELL", new_resting_sell_order.price)

            if new_resting_sell_order.price not in self.asks:
                self.asks[new_resting_sell_order.price] = OrderedDict()
            self.asks[new_resting_sell_order.price][new_resting_sell_order.order_id] = new_resting_sell_order
            
        return trades

    def add(self, order: NewOrder, time: float) -> list[Trade]:
        """Match an incoming order, rest any limit remainder, and return the
        trades it caused (oldest first). Malformed orders raise ValueError,
        because they mean a bug upstream rather than normal market activity."""
        self._validate(order)
        if order.side == "BUY":
            return self._handle_buy_order(order, time)
        return self._handle_sell_order(order, time)

    def _validate(self, order: NewOrder) -> None:
        if order.side not in ("BUY", "SELL"):
            raise ValueError(f"order {order.order_id}: side must be 'BUY' or 'SELL', got {order.side!r}")
        if order.quantity <= 0:
            raise ValueError(f"order {order.order_id}: quantity must be positive, got {order.quantity}")
        if not order.market and order.price is None:
            raise ValueError(f"order {order.order_id}: limit order needs a price")
        if order.order_id in self.order_index:
            raise ValueError(f"order {order.order_id}: id is already resting in the book")

    @staticmethod
    def _level_quantity(level: OrderedDict) -> int:
        return sum(o.quantity for o in level.values())

    def best_bid(self) -> tuple[int, int] | None:
        """(price, total quantity at that price) for the highest bid, or None."""
        if not self.bids:
            return None
        price, level = self.bids.peekitem(-1)
        return price, self._level_quantity(level)

    def best_ask(self) -> tuple[int, int] | None:
        """(price, total quantity at that price) for the lowest ask, or None."""
        if not self.asks:
            return None
        price, level = self.asks.peekitem(0)
        return price, self._level_quantity(level)

    def top_of_book(self, time: float) -> TopOfBook:
        """Snapshot of the best bid and ask, for publishing as market data."""
        bid = self.best_bid()
        ask = self.best_ask()
        return TopOfBook(
            venue=self.venue,
            time=time,
            bid_price=bid[0] if bid else None,
            bid_quantity=bid[1] if bid else 0,
            ask_price=ask[0] if ask else None,
            ask_quantity=ask[1] if ask else 0,
        )

    def cancel(self, order_id: int) -> bool:
        """Remove a resting order. Returns False if the order is not resting
        (already filled, already cancelled, or never existed). Never raises,
        because the synthetic flow cancels orders it cannot see were filled."""
        entry = self.order_index.pop(order_id, None)
        if entry is None:
            return False

        side, price = entry
        book_side = self.bids if side == "BUY" else self.asks
        level = book_side[price]
        del level[order_id]     # O(1), from anywhere in the queue
        if not level:
            del book_side[price]  # never leave empty levels behind
        return True


from dataclasses import dataclass
from typing import Optional


@dataclass
class NewOrder:
    order_id: int
    side: str                 # "BUY" or "SELL"
    price: Optional[int]      # integer ticks; None for market orders
    quantity: int
    market: bool = False
    ioc: bool = False         # immediate-or-cancel: trade what crosses now, drop the rest


@dataclass
class CancelOrder:
    order_id: int


@dataclass
class Trade:
    trade_id: int
    venue: str                # which exchange the trade happened on
    buyer_id: int             # order_id of the buy order
    seller_id: int            # order_id of the sell order
    quantity: int
    price: int                # integer ticks (the resting order's price)
    aggressor: str            # "BUY" or "SELL": side of the incoming order
    time_of_trade: float


@dataclass
class TopOfBook:
    venue: str
    time: float
    bid_price: Optional[int]  # None if there are no bids
    bid_quantity: int             # total size resting at bid_price (0 if none)
    ask_price: Optional[int]  # None if there are no asks
    ask_quantity: int

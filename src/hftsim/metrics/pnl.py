"""Profit and loss for a firm, computed after a run from the venues' trades.

The ground truth is what actually traded at the exchanges, not what the firm
believes (its own view is delayed). For each of the firm's fills:
    buy:  cash -= price * qty, position += qty
    sell: cash += price * qty, position -= qty
Whatever position is left at the end is marked to the fundamental mid:
    total = cash + position * final_mid

The total splits into two parts that explain *why* it is what it is:
    matched   = for each attempt, the quantity filled on both legs, times
                (average sell price - average buy price): locked-in arbitrage
    inventory = total - matched: gains or losses from one-legged fills,
                i.e. legging risk, which is what delay makes worse. If the
                firm unwinds, its unwind fills land here too: the cost of
                closing a stray position at the market instead of holding it.

All money is in ticks (1 tick = $0.01 at the assumed tick size).
"""

from collections import defaultdict
from dataclasses import dataclass

from hftsim.messages import Trade


@dataclass
class PnL:
    firm: str
    cash: float               # ticks
    position: int             # shares held at the end (negative = short)
    final_mid: float          # ticks
    total: float              # ticks, cash + position * final_mid
    matched: float            # ticks locked in by attempts filled on both legs
    inventory: float          # ticks, total - matched
    fills: int                # the firm's trades
    volume: int               # shares traded
    attempts: int
    both_legs: int            # attempts where both legs filled at least partly
    one_leg: int              # attempts where exactly one leg filled
    no_legs: int              # attempts where neither leg filled
    fully_matched: int        # attempts where both legs filled the full quantity
    unwinds: int = 0          # unwind orders sent
    unwind_volume: int = 0    # shares traded by unwind orders

    def dollars(self, ticks: float, tick_size: float = 0.01) -> float:
        return ticks * tick_size


def firm_pnl(firm, trades: list[Trade], final_mid: float) -> PnL:
    """`firm` must provide name, owns(order_id) and stats.attempts.
    `trades` is every trade from every venue (order does not matter)."""
    cash = 0.0
    position = 0
    fills = 0
    volume = 0
    filled_qty = defaultdict(int)       # order id -> quantity filled
    filled_value = defaultdict(float)   # order id -> sum of price * quantity

    for t in trades:
        for order_id, sign in ((t.buyer_id, +1), (t.seller_id, -1)):
            if firm.owns(order_id):
                cash -= sign * t.price * t.quantity
                position += sign * t.quantity
                fills += 1
                volume += t.quantity
                filled_qty[order_id] += t.quantity
                filled_value[order_id] += t.price * t.quantity

    matched = 0.0
    both = one = none = full = 0
    for a in firm.stats.attempts:
        qb, qs = filled_qty[a.buy_id], filled_qty[a.sell_id]
        if qb and qs:
            both += 1
            q = min(qb, qs)
            matched += q * (filled_value[a.sell_id] / qs - filled_value[a.buy_id] / qb)
            if qb == qs == a.quantity:
                full += 1
        elif qb or qs:
            one += 1
        else:
            none += 1

    unwinds = getattr(firm.stats, "unwinds", [])
    unwind_volume = sum(filled_qty[u.order_id] for u in unwinds)

    total = cash + position * final_mid
    return PnL(firm=firm.name, cash=cash, position=position, final_mid=final_mid,
               total=total, matched=matched, inventory=total - matched,
               fills=fills, volume=volume, attempts=len(firm.stats.attempts),
               both_legs=both, one_leg=one, no_legs=none, fully_matched=full,
               unwinds=len(unwinds), unwind_volume=unwind_volume)


def all_firm_pnl(sim) -> list[PnL]:
    """P&L for every trading firm in a finished run built by hftsim.runner."""
    trades = [t for ep in sim.endpoints.values() for t in getattr(ep, "trades", [])]
    final_mid = sim.fundamental.mid_at(sim.horizon)
    return [firm_pnl(ep, trades, final_mid)
            for ep in sim.endpoints.values() if hasattr(ep, "owns")]

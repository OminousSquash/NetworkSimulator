import math

from hftsim.network.delay import DelayModel


class Link:
    """One direction of one connection, e.g. venue A -> firm.

    Messages leave in the order they entered (FIFO), like a TCP connection:
    with a random delay model a later message could otherwise overtake an
    earlier one. So the arrival time is never earlier than the previous
    message's arrival on this link.
    """

    def __init__(self, src: str, dst: str, model: DelayModel):
        if src == dst:
            raise ValueError(f"link from {src!r} to itself")
        self.src = src
        self.dst = dst
        self.model = model
        self.last_arrival = -math.inf
        self.messages = 0  # how many messages have crossed, for reporting

    def transit(self, enter_time: float) -> float:
        """A message enters the link at enter_time; return when it arrives.
        Must be called in non-decreasing enter_time order, which holds because
        the simulator processes events in time order."""
        arrival = max(enter_time + self.model.sample(), self.last_arrival)
        self.last_arrival = arrival
        self.messages += 1
        return arrival

    def __repr__(self) -> str:
        return f"Link({self.src!r} -> {self.dst!r}, {self.model!r})"

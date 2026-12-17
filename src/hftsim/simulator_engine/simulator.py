from typing import Iterator, Union
from hftsim.messages import NewOrder, CancelOrder, TopOfBook, Trade
import heapq

Msg = Union[NewOrder, CancelOrder, Trade, TopOfBook]
Event = tuple[float, str, Msg]


class Simulator:
    """Discrete-event loop. Created empty; endpoints (exchanges, firms) and
    order-flow sources are added with register() and add_source() before
    run(). It knows nothing about configuration files: see hftsim.runner."""

    def __init__(self, horizon: float):
        if horizon <= 0:
            raise ValueError(f"horizon must be positive, got {horizon}")
        self.horizon = horizon
        self.endpoints: dict[str, object] = {}  # name -> object with receive(msg)
        self.sources: list[Iterator[Event]] = []
        self.event_heap = []
        self.seq = 0
        self.time = 0.0
        self._started = False

    def register(self, name: str, endpoint) -> None:
        """Add a component that can be sent messages under this name."""
        if self._started:
            raise RuntimeError("cannot register endpoints after run() has started")
        if name in self.endpoints:
            raise ValueError(f"endpoint {name!r} registered twice")
        if not callable(getattr(endpoint, "receive", None)):
            raise TypeError(f"endpoint {name!r} has no receive(msg) method")
        self.endpoints[name] = endpoint

    def add_source(self, source: Iterator[Event]) -> None:
        """Add an iterator of (time, endpoint name, msg) events, in time order."""
        if self._started:
            raise RuntimeError("cannot add sources after run() has started")
        self.sources.append(source)

    def schedule(self, t: float, venue: str, msg: Msg) -> None:
        if t < self.time:
            raise ValueError(f"cannot schedule in the past: {t} < {self.time}")
        self._push(t, None, venue, msg)

    def _push(self, t: float, source_index, venue: str, msg) -> None:
        heapq.heappush(self.event_heap, (t, self.seq, source_index, venue, msg))
        self.seq += 1

    def _refill(self, i: int) -> None:
        """Pull the next event from source i and put it on the heap."""
        try:
            t, venue, msg = next(self.sources[i])
        except StopIteration:
            return  # this source has no more events
        self._push(t, i, venue, msg)

    def run(self) -> None:
        if self._started:
            raise RuntimeError("run() can only be called once; build a new Simulator to rerun")
        self._started = True

        # Prime the heap with the first event from each source
        for i in range(len(self.sources)):
            self._refill(i)

        while self.event_heap:
            t, _, i, venue, msg = heapq.heappop(self.event_heap)
            if t > self.horizon:
                break  # heap is ordered, so everything left is later too

            self.time = t
            try:
                endpoint = self.endpoints[venue]
            except KeyError:
                raise KeyError(f"event at t={t} addressed to unknown endpoint {venue!r}") from None
            endpoint.receive(msg)

            if i is not None:  # events from sources are refilled; scheduled events are not
                self._refill(i)

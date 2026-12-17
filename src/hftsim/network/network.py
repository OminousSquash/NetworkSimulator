import heapq
from dataclasses import dataclass

from hftsim.network.link import Link


class NoRouteError(ValueError):
    pass


@dataclass(frozen=True)
class Envelope:
    """A message in transit, delivered to a router on the way to its target."""
    path: tuple[str, ...]  # every node from sender to receiver
    hop: int               # index in path of the router this envelope is at
    msg: object


class Router:
    """A forwarding-only node. It is registered with the simulator like any
    endpoint, so arrivals at it are ordinary events."""

    def __init__(self, network: "Network", name: str):
        self.network = network
        self.name = name

    def receive(self, envelope) -> None:
        if not isinstance(envelope, Envelope):
            raise TypeError(f"router {self.name!r} cannot be a final destination; got {envelope!r}")
        self.network._forward(envelope.path, envelope.hop, envelope.msg)


class Network:
    def __init__(self, simulator):
        self.simulator = simulator
        self.links: dict[tuple[str, str], Link] = {}
        self.routers: set[str] = set()
        self._routes: dict[tuple[str, str], tuple[str, ...]] = {}


    def add_router(self, name: str) -> None:
        self.simulator.register(name, Router(self, name))
        self.routers.add(name)
        self._routes.clear()

    def add_link(self, link: Link) -> None:
        key = (link.src, link.dst)
        if key in self.links:
            raise ValueError(f"duplicate link {link.src} -> {link.dst}")
        self.links[key] = link
        self._routes.clear()


    def route(self, src: str, dst: str) -> tuple[str, ...]:
        """Lowest mean-delay path from src to dst, as a tuple of node names.
        Ties are broken by comparing paths, so the choice is deterministic."""
        key = (src, dst)
        if key not in self._routes:
            self._routes[key] = self._shortest_path(src, dst)
        return self._routes[key]

    def _shortest_path(self, src: str, dst: str) -> tuple[str, ...]:
        if src == dst:
            raise NoRouteError(f"{src!r} cannot send to itself")
        if dst in self.routers:
            raise NoRouteError(f"{dst!r} is a router and cannot be a destination")

        # Dijkstra over mean link delays. Heap entries are (cost, path).
        heap = [(0.0, (src,))]
        settled = set()
        while heap:
            cost, path = heapq.heappop(heap)
            node = path[-1]
            if node == dst:
                return path
            if node in settled:
                continue
            settled.add(node)
            if node != src and node not in self.routers:
                continue  # only routers forward
            for (a, b), link in self.links.items():
                if a == node and b not in settled:
                    heapq.heappush(heap, (cost + link.model.mean, path + (b,)))
        raise NoRouteError(f"no route from {src!r} to {dst!r}")

    def mean_delay(self, src: str, dst: str) -> float:
        path = self.route(src, dst)
        return sum(self.links[(a, b)].model.mean for a, b in zip(path, path[1:]))


    def send(self, src: str, dst: str, msg) -> None:
        """Send msg from src to dst. It arrives after the path's delay."""
        self._forward(self.route(src, dst), 0, msg)

    def _forward(self, path: tuple[str, ...], hop: int, msg) -> None:
        """The message is at path[hop] now; put it on the next link."""
        link = self.links[(path[hop], path[hop + 1])]
        arrival = link.transit(self.simulator.time)
        if hop + 1 == len(path) - 1:
            self.simulator.schedule(arrival, path[-1], msg)  # final hop: deliver the bare message
        else:
            self.simulator.schedule(arrival, path[hop + 1], Envelope(path, hop + 1, msg))

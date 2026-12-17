import numpy as np
import pytest

from hftsim.network import (Constant, Envelope, Jitter, Link, Network, NoRouteError,
                            delay_from_config)
from hftsim.simulator_engine.simulator import Simulator


class Recorder:
    def __init__(self, sim):
        self.sim, self.got = sim, []

    def receive(self, msg):
        self.got.append((self.sim.time, msg))


class Sender:
    """Endpoint that, when poked with ("send", dst, payload), sends payload."""

    def __init__(self, name, network):
        self.name, self.network = name, network

    def receive(self, msg):
        _, dst, payload = msg
        self.network.send(self.name, dst, payload)


def make(horizon=100.0):
    sim = Simulator(horizon)
    net = Network(sim)
    return sim, net


def poke(sim, times_and_msgs, sender="S"):
    """A source that tells endpoint `sender` to send at the given times."""
    sim.add_source(iter([(t, sender, ("send", dst, payload)) for t, dst, payload in times_and_msgs]))


# ---------------------------------------------------------------- delay models

def test_constant_delay():
    d = Constant(0.002)
    assert d.sample() == 0.002 and d.mean == 0.002
    with pytest.raises(ValueError):
        Constant(-1)


def test_jitter_is_never_below_base_and_has_right_mean():
    j = Jitter(0.001, 0.0002, np.random.default_rng(0))
    samples = np.array([j.sample() for _ in range(20000)])
    assert samples.min() >= 0.001
    assert samples.mean() == pytest.approx(0.0012, rel=0.02)
    assert j.mean == pytest.approx(0.0012)


def test_jitter_reproducible_with_same_seed():
    a = Jitter(0.001, 0.0002, np.random.default_rng(5))
    b = Jitter(0.001, 0.0002, np.random.default_rng(5))
    assert [a.sample() for _ in range(10)] == [b.sample() for _ in range(10)]


@pytest.mark.parametrize("spec, cls", [
    (0.001, Constant),
    (0, Constant),
    ({"model": "constant", "delay": 0.001}, Constant),
    ({"model": "jitter", "base": 0.001, "jitter": 0.0001}, Jitter),
])
def test_delay_from_config(spec, cls):
    assert isinstance(delay_from_config(spec, np.random.default_rng(0)), cls)


@pytest.mark.parametrize("spec", [
    -0.001, "fast", True,
    {"model": "warp"},
    {"model": "constant"},
    {"model": "jitter", "base": 0.001},
    {"model": "jitter", "base": 0.001, "jitter": 0.0001, "extra": 1},
    {"model": "jitter", "base": -1, "jitter": 0.0001},
])
def test_bad_delay_specs_rejected(spec):
    with pytest.raises(ValueError):
        delay_from_config(spec, np.random.default_rng(0))


# ---------------------------------------------------------------- links

def test_link_fifo_never_lets_a_later_message_overtake():
    class Scripted:
        mean = 0.0

        def __init__(self, delays):
            self.delays = iter(delays)

        def sample(self):
            return next(self.delays)

    link = Link("A", "B", Scripted([5.0, 1.0, 0.5]))
    assert link.transit(0.0) == 5.0
    assert link.transit(1.0) == 5.0   # would be 2.0, but must not overtake the first
    assert link.transit(10.0) == 10.5
    assert link.messages == 3


def test_link_to_itself_rejected():
    with pytest.raises(ValueError):
        Link("A", "A", Constant(0))


# ---------------------------------------------------------------- routing

def test_direct_route_and_mean_delay():
    sim, net = make()
    net.add_link(Link("A", "F", Constant(0.003)))
    assert net.route("A", "F") == ("A", "F")
    assert net.mean_delay("A", "F") == pytest.approx(0.003)


def test_route_prefers_lower_total_delay_via_router():
    sim, net = make()
    net.add_router("R")
    net.add_link(Link("A", "F", Constant(0.010)))
    net.add_link(Link("A", "R", Constant(0.002)))
    net.add_link(Link("R", "F", Constant(0.003)))
    assert net.route("A", "F") == ("A", "R", "F")
    assert net.mean_delay("A", "F") == pytest.approx(0.005)


def test_only_routers_forward():
    sim, net = make()
    net.add_link(Link("A", "B", Constant(0.001)))   # B is not a router
    net.add_link(Link("B", "F", Constant(0.001)))
    with pytest.raises(NoRouteError):
        net.route("A", "F")


def test_no_route_and_router_destination_errors():
    sim, net = make()
    net.add_router("R")
    net.add_link(Link("A", "R", Constant(0.001)))
    with pytest.raises(NoRouteError):
        net.route("A", "F")
    with pytest.raises(NoRouteError):
        net.route("A", "R")
    with pytest.raises(NoRouteError):
        net.route("A", "A")


def test_routes_are_one_way():
    sim, net = make()
    net.add_link(Link("A", "F", Constant(0.001)))
    with pytest.raises(NoRouteError):
        net.route("F", "A")


def test_duplicate_link_rejected():
    sim, net = make()
    net.add_link(Link("A", "F", Constant(0.001)))
    with pytest.raises(ValueError):
        net.add_link(Link("A", "F", Constant(0.002)))


def test_adding_link_invalidates_cached_route():
    sim, net = make()
    net.add_router("R")
    net.add_link(Link("A", "F", Constant(0.010)))
    assert net.route("A", "F") == ("A", "F")
    net.add_link(Link("A", "R", Constant(0.001)))
    net.add_link(Link("R", "F", Constant(0.001)))
    assert net.route("A", "F") == ("A", "R", "F")


# ---------------------------------------------------------------- sending

def test_send_direct_arrives_after_delay():
    sim, net = make()
    sim.register("S", Sender("S", net))
    sim.register("F", f := Recorder(sim))
    net.add_link(Link("S", "F", Constant(0.25)))
    poke(sim, [(1.0, "F", "hello")])
    sim.run()
    assert f.got == [(1.25, "hello")]


def test_send_via_router_delivers_bare_message_after_summed_delay():
    sim, net = make()
    sim.register("S", Sender("S", net))
    sim.register("F", f := Recorder(sim))
    net.add_router("R")
    net.add_link(Link("S", "R", Constant(0.5)))
    net.add_link(Link("R", "F", Constant(0.25)))
    poke(sim, [(1.0, "F", "hello")])
    sim.run()
    assert f.got == [(1.75, "hello")]           # not an Envelope
    assert net.links[("S", "R")].messages == 1 and net.links[("R", "F")].messages == 1


def test_router_rejects_bare_message():
    sim, net = make()
    net.add_router("R")
    with pytest.raises(TypeError):
        sim.endpoints["R"].receive("not an envelope")


def test_shared_link_fifo_is_by_entry_time_across_routes():
    """Two senders share the R->F link. S1's message enters R->F later than
    S2's, so must arrive later, even though S1 sent first. Hop-by-hop events
    make this exact."""
    sim, net = make()
    for name in ("S1", "S2"):
        sim.register(name, Sender(name, net))
    sim.register("F", f := Recorder(sim))
    net.add_router("R")
    net.add_link(Link("S1", "R", Constant(5.0)))   # slow first hop
    net.add_link(Link("S2", "R", Constant(0.5)))   # fast first hop
    net.add_link(Link("R", "F", Constant(1.0)))
    sim.add_source(iter([(0.0, "S1", ("send", "F", "from S1"))]))
    sim.add_source(iter([(1.0, "S2", ("send", "F", "from S2"))]))
    sim.run()
    assert f.got == [(2.5, "from S2"), (6.0, "from S1")]


def test_jitter_link_preserves_send_order():
    sim, net = make(horizon=1000.0)
    sim.register("S", Sender("S", net))
    sim.register("F", f := Recorder(sim))
    net.add_link(Link("S", "F", Jitter(0.001, 0.01, np.random.default_rng(3))))
    poke(sim, [(i * 0.001, "F", i) for i in range(2000)])  # sends closer together than the jitter
    sim.run()
    payloads = [m for _, m in f.got]
    times = [t for t, _ in f.got]
    assert payloads == list(range(2000))
    assert times == sorted(times)
    assert all(t - i * 0.001 >= 0.001 - 1e-12 for (t, i) in f.got)

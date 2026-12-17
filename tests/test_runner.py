import copy
from pathlib import Path

import pytest
import yaml

from hftsim.exchange.exchange import Exchange
from hftsim.firm.recorder import RecordingFirm
from hftsim.messages import TopOfBook
from hftsim.network import Constant, Jitter
from hftsim.runner import ConfigError, build, expand_links, load_config, validate_config

ROOT = Path(__file__).resolve().parent.parent
PARAMS = str(ROOT / "params/mine.yaml")

BASE = {
    "seed": 1,
    "horizon": 20.0,
    "params": PARAMS,
    "venues": [{"name": "A", "flow": "synthetic"}, {"name": "B", "flow": "synthetic"}],
    "firms": [{"name": "firm", "strategy": "recorder"}],
    "links": [
        {"from": "A", "to": "firm", "delay": 0.0003, "both_ways": True},
        {"from": "B", "to": "firm", "delay": 0.0021, "both_ways": True},
    ],
}

STAR = {
    **BASE,
    "routers": [{"name": "hub"}],
    "links": [
        {"from": "A", "to": "hub", "delay": 0.001, "both_ways": True},
        {"from": "B", "to": "hub", "delay": 0.0025, "both_ways": True},
        {"from": "hub", "to": "firm", "delay": 0.00001, "both_ways": True},
    ],
}


def cfg(base=BASE, **overrides):
    c = copy.deepcopy(base)
    c.update(overrides)
    return c


def write_yaml(tmp_path, data, name="config.yaml"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data))
    return path


def run(c):
    sim = build(c)
    sim.run()
    return sim


# ---------------------------------------------------------------- building

def test_build_registers_expected_endpoints_and_links():
    sim = build(cfg())
    assert set(sim.endpoints) == {"A", "B", "firm"}
    assert isinstance(sim.endpoints["A"], Exchange)
    assert isinstance(sim.endpoints["firm"], RecordingFirm)
    assert sim.endpoints["A"].subscribers == ["firm"]
    assert sim.endpoints["firm"].venues == ["A", "B"]
    assert set(sim.network.links) == {("A", "firm"), ("firm", "A"), ("B", "firm"), ("firm", "B")}
    assert sim.network.mean_delay("B", "firm") == pytest.approx(0.0021)
    assert len(sim.sources) == 2


def test_both_ways_expands_to_two_links_in_order():
    links = expand_links(cfg())
    assert [(l["from"], l["to"]) for l in links] == [("A", "firm"), ("firm", "A"), ("B", "firm"), ("firm", "B")]


def test_build_from_yaml_file_and_run(tmp_path):
    sim = run(write_yaml(tmp_path, cfg()))
    firm = sim.endpoints["firm"]
    assert sim.endpoints["A"].trades and sim.endpoints["B"].trades
    assert {m.venue for _, m in firm.received} == {"A", "B"}


def test_firm_receives_market_data_after_link_delay():
    sim = run(cfg())
    for t, m in sim.endpoints["firm"].received:
        if isinstance(m, TopOfBook):
            assert t - m.time == pytest.approx(0.0003 if m.venue == "A" else 0.0021)


def test_subscribe_limits_market_data():
    sim = run(cfg(firms=[{"name": "firm", "subscribe": ["A"]}]))
    assert sim.endpoints["B"].subscribers == []
    assert {m.venue for _, m in sim.endpoints["firm"].received} == {"A"}


def test_venues_without_firms_publish_nothing():
    sim = run(cfg(firms=[], links=[]))
    assert sim.endpoints["A"].subscribers == []


def test_star_topology_routes_through_hub():
    sim = run(cfg(STAR))
    net = sim.network
    assert net.route("B", "firm") == ("B", "hub", "firm")
    assert net.mean_delay("B", "firm") == pytest.approx(0.00251)
    for t, m in sim.endpoints["firm"].received:
        if isinstance(m, TopOfBook):
            assert t - m.time == pytest.approx(0.00101 if m.venue == "A" else 0.00251)
    assert net.links[("hub", "firm")].messages == len(sim.endpoints["firm"].received)


def test_jitter_link_is_built_and_reproducible():
    jitter = {"model": "jitter", "base": 0.002, "jitter": 0.0005}
    c = cfg(links=[
        {"from": "A", "to": "firm", "delay": 0.0003, "both_ways": True},
        {"from": "B", "to": "firm", "delay": jitter},
        {"from": "firm", "to": "B", "delay": 0.002},
    ])
    sim = build(c)
    assert isinstance(sim.network.links[("B", "firm")].model, Jitter)
    assert isinstance(sim.network.links[("firm", "B")].model, Constant)

    def arrivals(c):
        return [(t, m.venue) for t, m in run(c).endpoints["firm"].received]

    first = arrivals(c)
    assert first == arrivals(c)
    lags = [t - m.time for t, m in run(c).endpoints["firm"].received
            if isinstance(m, TopOfBook) and m.venue == "B"]
    assert min(lags) >= 0.002 - 1e-12 and max(lags) > 0.002


def test_changing_network_does_not_change_order_flow():
    """Links get their random streams after the venues, so editing the
    network leaves the venues' order flow (and so their trades) unchanged."""
    def trades(c):
        sim = run(c)
        return [(t.venue, t.price, t.quantity, t.time_of_trade)
                for name in ("A", "B") for t in sim.endpoints[name].trades]

    slow = cfg(links=[
        {"from": "A", "to": "firm", "delay": {"model": "jitter", "base": 0.01, "jitter": 0.001}, "both_ways": True},
        {"from": "B", "to": "firm", "delay": 0.05, "both_ways": True},
    ])
    assert trades(cfg()) == trades(slow)


def test_same_config_same_seed_is_identical():
    def trades(c):
        sim = run(c)
        return [(t.venue, t.trade_id, t.price, t.quantity, t.time_of_trade)
                for name in ("A", "B") for t in sim.endpoints[name].trades]

    assert trades(cfg()) == trades(cfg())
    assert trades(cfg()) != trades(cfg(seed=2))


@pytest.mark.parametrize("name", ["two_venue.yaml", "star.yaml", "arbitrage.yaml"])
def test_shipped_configs_are_valid(name):
    build(load_config(ROOT / "configs" / name))


# ---------------------------------------------------------------- validation

@pytest.mark.parametrize("bad, message", [
    (cfg(horzion=10), "unknown top-level"),
    ({k: v for k, v in BASE.items() if k != "seed"}, "missing required"),
    (cfg(seed="42"), "seed"),
    (cfg(horizon=0), "horizon"),
    (cfg(venues=[]), "at least one"),
    (cfg(venues=[{"flow": "synthetic"}]), "name"),
    (cfg(venues=[{"name": "A", "flow": "lobster"}]), "unknown flow"),
    (cfg(firms=[{"name": "firm", "strategy": "magic"}]), "unknown strategy"),
    (cfg(firms=[{"name": "A"}]), "unique"),
    (cfg(routers=[{"name": "firm"}]), "unique"),
    (cfg(firms=[{"name": "firm", "subscribe": ["C"]}]), "unknown venue 'C'"),
    (cfg(firms=[{"name": "firm", "subscribe": []}]), "non-empty"),
    (cfg(firms=[{"name": "firm", "subscribe": ["A", "A"]}]), "twice"),
    (cfg(links=[{"from": "A", "to": "frim", "delay": 0.001}]), "unknown endpoint 'frim'"),
    (cfg(links=[{"from": "A", "to": "firm"}]), "missing 'delay'"),
    (cfg(links=[{"from": "A", "to": "firm", "delay": -1}]), "delay"),
    (cfg(links=[{"from": "A", "to": "firm", "delay": {"model": "warp"}}]), "unknown delay model"),
    (cfg(links=[{"from": "A", "to": "firm", "delay": {"model": "jitter", "base": 0.001}}]), "missing"),
    (cfg(links=[{"from": "A", "to": "firm", "delay": 0, "speed": 1}]), "unknown key"),
    (cfg(links=[{"from": "A", "to": "firm", "delay": 0, "both_ways": "yes"}]), "both_ways"),
    (cfg(links=[{"from": "A", "to": "A", "delay": 0}]), "itself"),
    (cfg(links=[{"from": "A", "to": "firm", "delay": 0, "both_ways": True},
                {"from": "firm", "to": "A", "delay": 1}]), "duplicate"),
])
def test_invalid_configs_rejected(bad, message):
    with pytest.raises(ConfigError, match=message):
        validate_config(bad)


def test_missing_route_rejected_at_build():
    # A can reach the firm but the firm has no way back to A to send orders.
    c = cfg(links=[{"from": "A", "to": "firm", "delay": 0.001},
                   {"from": "B", "to": "firm", "delay": 0.001, "both_ways": True}])
    with pytest.raises(ConfigError, match="no route from 'firm' to 'A'"):
        build(c)


def test_bad_file_rejected_before_anything_runs(tmp_path):
    path = write_yaml(tmp_path, cfg(links=[{"from": "A", "to": "frim", "delay": 0.001}]))
    with pytest.raises(ConfigError, match="frim"):
        build(path)


def test_non_mapping_yaml_rejected(tmp_path):
    path = tmp_path / "list.yaml"
    path.write_text("- just\n- a list\n")
    with pytest.raises(ConfigError):
        load_config(path)


# ---------------------------------------------------------------- arbitrage firm

ARB = {**BASE, "firms": [{"name": "firm", "strategy": "arbitrage", "max_qty": 50}]}


def test_arbitrage_firm_trades_and_pnl_is_consistent():
    from hftsim.firm.arbitrage import ArbitrageFirm
    from hftsim.metrics import all_firm_pnl

    sim = run(cfg(ARB))
    firm = sim.endpoints["firm"]
    assert isinstance(firm, ArbitrageFirm) and firm.max_qty == 50
    (p,) = all_firm_pnl(sim)
    assert p.attempts > 0 and p.fills > 0
    assert p.both_legs + p.one_leg + p.no_legs == p.attempts
    assert p.total == pytest.approx(p.cash + p.position * p.final_mid)
    assert p.total == pytest.approx(p.matched + p.inventory)
    # Every attempt sends exactly one leg to each venue.
    assert sim.network.links[("firm", "A")].messages == p.attempts
    assert sim.network.links[("firm", "B")].messages == p.attempts


def test_arbitrage_run_is_reproducible():
    from hftsim.metrics import all_firm_pnl

    first = all_firm_pnl(run(cfg(ARB)))
    assert first == all_firm_pnl(run(cfg(ARB)))


def test_two_arbitrage_firms_get_separate_id_blocks():
    two = cfg(ARB, firms=[{"name": "f1", "strategy": "arbitrage"}, {"name": "f2", "strategy": "arbitrage"}],
              links=[{"from": v, "to": f, "delay": 0.001, "both_ways": True}
                     for v in ("A", "B") for f in ("f1", "f2")])
    sim = build(two)
    f1, f2 = sim.endpoints["f1"], sim.endpoints["f2"]
    assert f2.id_start - f1.id_start >= 100_000_000


def test_unwinding_firm_ends_flatter_and_pnl_stays_consistent():
    from hftsim.metrics import all_firm_pnl

    slow = [dict(l, delay=0.3) if "B" in (l["from"], l["to"]) else l for l in ARB["links"]]
    hold = cfg(ARB, links=slow, horizon=600.0)
    unwind = cfg(hold, firms=[dict(ARB["firms"][0], unwind=True)])
    (h,) = all_firm_pnl(run(hold))
    sim = run(unwind)
    (u,) = all_firm_pnl(sim)
    assert h.unwinds == 0 and u.unwinds > 0 and u.unwind_volume > 0
    assert u.total == pytest.approx(u.cash + u.position * u.final_mid)
    assert u.total == pytest.approx(u.matched + u.inventory)
    firm = sim.endpoints["firm"]
    assert len(firm.stats.unwinds) == u.unwinds
    assert abs(u.position) <= abs(h.position) or abs(u.position) <= firm.max_qty


@pytest.mark.parametrize("firm, message", [
    ({"name": "firm", "strategy": "arbitrage", "unwind": 1}, "true or false"),
    ({"name": "firm", "strategy": "arbitrage", "unwind": "yes"}, "true or false"),
    ({"name": "firm", "strategy": "arbitrage", "min_edge": 0}, "positive integer"),
    ({"name": "firm", "strategy": "arbitrage", "max_qty": 2.5}, "positive integer"),
    ({"name": "firm", "strategy": "arbitrage", "speed": 1}, "unknown key"),
    ({"name": "firm", "strategy": "recorder", "max_qty": 5}, "unknown key"),
    ({"name": "firm", "strategy": "arbitrage", "subscribe": ["A"]}, "at least two venues"),
])
def test_invalid_firm_settings_rejected(firm, message):
    with pytest.raises(ConfigError, match=message):
        validate_config(cfg(firms=[firm]))

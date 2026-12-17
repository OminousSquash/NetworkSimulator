"""Build a ready-to-run Simulator from a YAML config file.

The Simulator itself never reads configuration. This module translates the
config (plain data) into objects, in three steps:

    cfg = load_config(path)   # read and validate; nothing is built yet
    sim = build(cfg)          # create every object, register it, check routes
    sim.run()                 # only now does the clock start

Relative paths in the config (e.g. `params`) are resolved against the current
working directory, so run from the project root as with the other scripts.

Who receives what is separate from how it gets there:
  - `firms[].subscribe` says which venues' market data a firm receives
    (default: every venue). Those are also the venues it can send orders to.
  - `routers` and `links` describe the network. Messages take the
    lowest-delay path, which may pass through routers.
"""

from pathlib import Path

import numpy as np
import yaml

from hftsim.data.fundamental import FundamentalPrice
from hftsim.data.synthetic import CalibratedFlow, load_params
from hftsim.exchange.exchange import Exchange
from hftsim.firm.arbitrage import FIRM_ID_START, ArbitrageFirm
from hftsim.firm.recorder import RecordingFirm
from hftsim.network import Link, Network, NoRouteError, delay_from_config
from hftsim.simulator_engine.simulator import Simulator

TOP_LEVEL_KEYS = {"seed", "horizon", "params", "venues", "firms", "routers", "links"}
REQUIRED_KEYS = {"seed", "horizon", "params", "venues"}
FLOW_TYPES = {"synthetic"}       # "lobster" (replay) to come
FIRM_KEYS = {"name", "strategy", "subscribe"}
# Each strategy's optional parameters and defaults. The default's type says
# what a value must be: a bool default means true/false, an int default a
# positive integer.
FIRM_STRATEGIES = {
    "recorder": {},
    "arbitrage": {"min_edge": 1, "max_qty": 100, "max_position": 1000, "unwind": False},
}
FIRM_ID_BLOCK = 100_000_000  # each firm gets its own block of order ids
LINK_KEYS = {"from", "to", "delay", "both_ways"}


class ConfigError(ValueError):
    """The config file is malformed. The message says where."""


# ---------------------------------------------------------------- loading

def load_config(path) -> dict:
    """Read a YAML config and validate it. Raises ConfigError on any problem,
    before anything is built."""
    with open(path) as f:
        cfg = yaml.safe_load(f)  # safe_load: plain dicts/lists only, never arbitrary objects
    validate_config(cfg)
    return cfg


def validate_config(cfg) -> None:
    if not isinstance(cfg, dict):
        raise ConfigError("config must be a mapping at the top level")

    unknown = set(cfg) - TOP_LEVEL_KEYS
    if unknown:
        raise ConfigError(f"unknown top-level key(s): {sorted(unknown)} (typo?)")
    missing = REQUIRED_KEYS - set(cfg)
    if missing:
        raise ConfigError(f"missing required key(s): {sorted(missing)}")

    if not isinstance(cfg["seed"], int) or isinstance(cfg["seed"], bool):
        raise ConfigError(f"seed must be an integer, got {cfg['seed']!r}")
    if not isinstance(cfg["horizon"], (int, float)) or cfg["horizon"] <= 0:
        raise ConfigError(f"horizon must be a positive number of seconds, got {cfg['horizon']!r}")

    venues = _list_of_mappings(cfg, "venues", required=True)
    firms = _list_of_mappings(cfg, "firms", required=False)
    routers = _list_of_mappings(cfg, "routers", required=False)
    _list_of_mappings(cfg, "links", required=False)

    names: list[str] = []
    for i, v in enumerate(venues):
        _require_name(v, f"venues[{i}]")
        flow = v.get("flow", "synthetic")
        if flow not in FLOW_TYPES:
            raise ConfigError(f"venues[{i}] ({v['name']}): unknown flow {flow!r}; expected one of {sorted(FLOW_TYPES)}")
        names.append(v["name"])
    venue_names = set(names)

    for i, fm in enumerate(firms):
        _require_name(fm, f"firms[{i}]")
        strategy = fm.get("strategy", "recorder")
        if strategy not in FIRM_STRATEGIES:
            raise ConfigError(f"firms[{i}] ({fm['name']}): unknown strategy {strategy!r}; expected one of {sorted(FIRM_STRATEGIES)}")
        allowed = FIRM_KEYS | set(FIRM_STRATEGIES[strategy])
        extra = set(fm) - allowed
        if extra:
            raise ConfigError(f"firms[{i}] ({fm['name']}): unknown key(s) {sorted(extra)} for strategy {strategy!r}")
        for key, default in FIRM_STRATEGIES[strategy].items():
            if key not in fm:
                continue
            value = fm[key]
            if isinstance(default, bool):
                if not isinstance(value, bool):
                    raise ConfigError(f"firms[{i}] ({fm['name']}): {key} must be true or false, got {value!r}")
            elif isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ConfigError(f"firms[{i}] ({fm['name']}): {key} must be a positive integer, got {value!r}")
        subscribe = fm.get("subscribe")
        n_venues = len(subscribe) if isinstance(subscribe, list) else len(venues)
        if strategy == "arbitrage" and n_venues < 2:
            raise ConfigError(f"firms[{i}] ({fm['name']}): arbitrage needs at least two venues")
        if subscribe is not None:
            if not isinstance(subscribe, list) or not subscribe:
                raise ConfigError(f"firms[{i}] ({fm['name']}): subscribe must be a non-empty list of venue names")
            for v in subscribe:
                if v not in venue_names:
                    raise ConfigError(f"firms[{i}] ({fm['name']}): subscribes to unknown venue {v!r}")
            if len(set(subscribe)) != len(subscribe):
                raise ConfigError(f"firms[{i}] ({fm['name']}): subscribe lists a venue twice")
        names.append(fm["name"])

    for i, r in enumerate(routers):
        _require_name(r, f"routers[{i}]")
        names.append(r["name"])

    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ConfigError(f"names must be unique across venues, firms and routers; duplicated: {duplicates}")

    # Expanding checks every link: endpoints known, delay well-formed, no duplicates.
    expand_links(cfg, set(names))


def expand_links(cfg, known: set[str] | None = None) -> list[dict]:
    """Return one {from, to, delay} entry per direction, in config order.
    `both_ways: true` becomes two entries: from->to, then to->from."""
    out: list[dict] = []
    seen = set()
    for i, link in enumerate(cfg.get("links") or []):
        extra = set(link) - LINK_KEYS
        if extra:
            raise ConfigError(f"links[{i}]: unknown key(s) {sorted(extra)}")
        for key in ("from", "to", "delay"):
            if key not in link:
                raise ConfigError(f"links[{i}]: missing {key!r}")
        if known is not None:
            for key in ("from", "to"):
                if link[key] not in known:
                    raise ConfigError(f"links[{i}]: unknown endpoint {link[key]!r} in {key!r}; known: {sorted(known)}")
        if link["from"] == link["to"]:
            raise ConfigError(f"links[{i}]: link from {link['from']!r} to itself")
        both = link.get("both_ways", False)
        if not isinstance(both, bool):
            raise ConfigError(f"links[{i}]: both_ways must be true or false")
        try:
            delay_from_config(link["delay"], np.random.default_rng(0))  # validate the shape only
        except ValueError as e:
            raise ConfigError(f"links[{i}]: {e}") from None

        directions = [(link["from"], link["to"])]
        if both:
            directions.append((link["to"], link["from"]))
        for a, b in directions:
            if (a, b) in seen:
                raise ConfigError(f"links[{i}]: duplicate link {a} -> {b}")
            seen.add((a, b))
            out.append({"from": a, "to": b, "delay": link["delay"]})
    return out


def _list_of_mappings(cfg, key, required):
    value = cfg.get(key)
    if value is None:
        if required:
            raise ConfigError(f"{key!r} must list at least one entry")
        return []
    if not isinstance(value, list) or not all(isinstance(x, dict) for x in value):
        raise ConfigError(f"{key!r} must be a list of mappings")
    if required and not value:
        raise ConfigError(f"{key!r} must list at least one entry")
    return value


def _require_name(entry, where):
    if not isinstance(entry.get("name"), str) or not entry["name"]:
        raise ConfigError(f"{where}: needs a non-empty string 'name'")


# ---------------------------------------------------------------- building

def build(cfg) -> Simulator:
    """Create and register every component described by a config.
    Accepts a config dict or a path to a YAML file."""
    if not isinstance(cfg, dict):
        cfg = load_config(cfg)
    else:
        validate_config(cfg)

    horizon = float(cfg["horizon"])
    venues = cfg["venues"]
    firms = cfg.get("firms") or []
    links = expand_links(cfg)
    params = load_params(Path(cfg["params"]))

    # Random streams are spawned in a fixed order: mid, then venues, then
    # links (all in config order). Links come last so that editing the
    # network never changes the order flow, and every link gets a stream
    # even if constant, so switching one link to jitter leaves the others alone.
    root = np.random.default_rng(cfg["seed"])
    rng_mid, *rest = root.spawn(1 + len(venues) + len(links))
    rng_venues, rng_links = rest[:len(venues)], rest[len(venues):]
    fundamental = FundamentalPrice.from_params(params["mid"], params["start_mid_ticks"], rng_mid, horizon)

    sim = Simulator(horizon)
    network = Network(sim)
    sim.network = network          # so run.py and tests can reach it
    sim.fundamental = fundamental  # P&L marks inventory to the final mid

    for r in cfg.get("routers") or []:
        network.add_router(r["name"])
    for link, rng in zip(links, rng_links):
        network.add_link(Link(link["from"], link["to"], delay_from_config(link["delay"], rng)))

    all_venues = [v["name"] for v in venues]
    subscriptions = {fm["name"]: fm.get("subscribe") or all_venues for fm in firms}

    for venue, venue_rng in zip(venues, rng_venues):
        name = venue["name"]
        subscribers = [f for f in subscriptions if name in subscriptions[f]]
        sim.register(name, Exchange(sim, name, subscribers, network))
        sim.add_source(CalibratedFlow(params, fundamental, venue_rng, name).events(horizon))

    for i, fm in enumerate(firms):
        sim.register(fm["name"], _make_firm(fm, i, sim, network, subscriptions[fm["name"]]))

    _check_routes(network, subscriptions)
    return sim


def _make_firm(fm: dict, index: int, sim, network, venues: list[str]):
    strategy = fm.get("strategy", "recorder")
    if strategy == "recorder":
        return RecordingFirm(sim, fm["name"], network, venues)
    kwargs = {k: fm.get(k, default) for k, default in FIRM_STRATEGIES["arbitrage"].items()}
    return ArbitrageFirm(sim, fm["name"], network, venues,
                         id_start=FIRM_ID_START + index * FIRM_ID_BLOCK, **kwargs)


def _check_routes(network: Network, subscriptions: dict[str, list[str]]) -> None:
    """Each subscribed venue must reach its firm (market data) and the firm
    must reach the venue (orders). Fails at build time, not mid-run."""
    for firm, venues in subscriptions.items():
        for venue in venues:
            for src, dst in ((venue, firm), (firm, venue)):
                try:
                    network.route(src, dst)
                except NoRouteError as e:
                    raise ConfigError(f"{e} (needed because {firm!r} subscribes to {venue!r})") from None

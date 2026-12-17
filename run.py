"""Run one simulation from a YAML config and print a summary.

    PYTHONPATH=src python3 run.py configs/two_venue.yaml
    PYTHONPATH=src python3 run.py configs/two_venue.yaml --out results/two_venue

With --out, the config is copied next to the outputs (trades.csv,
top_of_book.csv) so every result records the setup that produced it.
"""

import argparse
import csv
import shutil
import time
from dataclasses import asdict, fields
from pathlib import Path

from hftsim.exchange.exchange import Exchange
from hftsim.firm.arbitrage import Attempt
from hftsim.messages import Trade, TopOfBook
from hftsim.metrics import PnL, all_firm_pnl
from hftsim.runner import build, load_config


def write_csv(path: Path, cls, rows) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[fld.name for fld in fields(cls)])
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, help="directory to write the config copy and CSV outputs to")
    args = parser.parse_args()

    cfg = load_config(args.config)
    sim = build(cfg)

    started = time.perf_counter()
    sim.run()
    elapsed = time.perf_counter() - started

    print(f"simulated {cfg['horizon']:g}s (seed {cfg['seed']}) in {elapsed:.2f}s wall-clock")
    exchanges = {n: e for n, e in sim.endpoints.items() if isinstance(e, Exchange)}
    for name, ex in exchanges.items():
        print(f"  venue {name}: {len(ex.trades)} trades, {len(ex.tob_history)} top-of-book updates, "
              f"{ex.cancel_misses} cancel misses, {len(ex.book.order_index)} orders resting at end")
    for name, ep in sim.endpoints.items():
        if hasattr(ep, "received"):
            print(f"  firm {name}: received {len(ep.received)} messages")
    for link in sim.network.links.values():
        print(f"  link {link.src} -> {link.dst} ({link.model!r}): {link.messages} messages")

    results = all_firm_pnl(sim)
    for p in results:
        print(f"\nP&L for {p.firm} (ticks; $ at 0.01/tick):")
        print(f"  total      {p.total:>12,.1f}   (${p.dollars(p.total):,.2f})")
        print(f"  matched    {p.matched:>12,.1f}   both legs filled: locked-in arbitrage")
        print(f"  inventory  {p.inventory:>12,.1f}   one-legged fills marked to final mid {p.final_mid:g}")
        print(f"  attempts {p.attempts}: both legs {p.both_legs} ({p.fully_matched} in full), "
              f"one leg {p.one_leg}, neither {p.no_legs}")
        print(f"  fills {p.fills}, volume {p.volume}, final position {p.position}")

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        shutil.copy(args.config, args.out / "config.yaml")
        write_csv(args.out / "trades.csv", Trade, [t for ex in exchanges.values() for t in ex.trades])
        write_csv(args.out / "top_of_book.csv", TopOfBook, [b for ex in exchanges.values() for b in ex.tob_history])
        if results:
            write_csv(args.out / "pnl.csv", PnL, results)
            firms = [ep for ep in sim.endpoints.values() if hasattr(ep, "stats")]
            write_csv(args.out / "attempts.csv", Attempt, [a for f in firms for a in f.stats.attempts])
        print(f"wrote outputs to {args.out}/")


if __name__ == "__main__":
    main()

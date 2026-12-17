"""Profit against network delay, over many seeds.

Two experiments, both starting from configs/arbitrage.yaml:
  asymmetric: A <-> firm fixed at 0.3 ms, B <-> firm varied
  symmetric:  both links set to the same delay, varied

Every (experiment, delay, seed) is an independent run, so they run in
parallel processes. One row per run is written to <out>/runs.csv.

    PYTHONPATH=src python3 experiments/profit_sweep.py --out results/profit_sweep
"""

import argparse
import copy
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from hftsim.metrics import all_firm_pnl
from hftsim.runner import build, load_config

DELAYS = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]  # seconds, one-way


def configure(base: dict, experiment: str, delay: float, seed: int, horizon: float) -> dict:
    cfg = copy.deepcopy(base)
    cfg["seed"] = seed
    cfg["horizon"] = horizon
    links = {(l["from"], l["to"]): l for l in cfg["links"]}
    links[("B", "firm")]["delay"] = delay
    if experiment == "symmetric":
        links[("A", "firm")]["delay"] = delay
    elif experiment != "asymmetric":
        raise ValueError(experiment)
    return cfg


def run_one(job) -> dict:
    base, experiment, delay, seed, horizon = job
    sim = build(configure(base, experiment, delay, seed, horizon))
    sim.run()
    (p,) = all_firm_pnl(sim)
    row = {"experiment": experiment, "delay_s": delay, "seed": seed, "horizon_s": horizon}
    row.update(asdict(p))
    row["start_mid"] = sim.fundamental.mid_at(0.0)
    row["mid_change"] = p.final_mid - row["start_mid"]
    row["max_abs_position"] = max((abs(x) for x in _positions(sim)), default=0)
    return row


def _positions(sim):
    """Firm position after each of its fills, in time order (from the exchanges' truth)."""
    firm = next(ep for ep in sim.endpoints.values() if hasattr(ep, "owns"))
    trades = sorted((t for ep in sim.endpoints.values() for t in getattr(ep, "trades", [])),
                    key=lambda t: t.time_of_trade)
    pos = 0
    for t in trades:
        if firm.owns(t.buyer_id):
            pos += t.quantity
            yield pos
        if firm.owns(t.seller_id):
            pos -= t.quantity
            yield pos


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("configs/arbitrage.yaml"))
    ap.add_argument("--out", type=Path, default=Path("results/profit_sweep"))
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--horizon", type=float, default=3600.0)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    base = load_config(args.config)
    jobs = [(base, exp, d, seed, args.horizon)
            for exp in ("asymmetric", "symmetric") for d in DELAYS for seed in range(args.seeds)]

    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run_one, jobs, chunksize=2))
    print(f"{len(rows)} runs in {time.perf_counter() - started:.0f}s")

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "runs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.out / 'runs.csv'}")


if __name__ == "__main__":
    main()

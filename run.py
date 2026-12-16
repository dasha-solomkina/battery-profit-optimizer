"""CLI entrypoint for running single-market battery profit optimizations."""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

from battery_profit_optimizer.io import (
    load_battery_specs,
    load_market_prices,
    save_executive_summary,
    save_schedule_csv,
)
from battery_profit_optimizer.models import BatterySpecs
from battery_profit_optimizer.solver import (
    solve_single_market,
    summarize_schedule,
    validate_schedule,
)
from battery_profit_optimizer.visualize import plot_dispatch_schedule

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
UNITS_PATH = DATA_DIR / "units.csv"
INITIAL_SOC_MWH = 0.0


@dataclass(frozen=True)
class MarketConfig:
    """Configuration for a standalone single-market dispatch run."""

    key: str
    name: str
    resolution_label: str
    csv_path: Path
    interval_minutes: int
    output_dir: Path


MARKETS: dict[str, MarketConfig] = {
    "1": MarketConfig(
        key="market_1",
        name="Market 1",
        resolution_label="Half-Hourly",
        csv_path=DATA_DIR / "market_1_half_h.csv",
        interval_minutes=30,
        output_dir=OUTPUTS_DIR / "market_1",
    ),
    "2": MarketConfig(
        key="market_2",
        name="Market 2",
        resolution_label="Hourly",
        csv_path=DATA_DIR / "market_2_h.csv",
        interval_minutes=60,
        output_dir=OUTPUTS_DIR / "market_2",
    ),
}


def run_single_market_pipeline(config: MarketConfig, specs: BatterySpecs) -> None:
    """Load prices, solve dispatch, validate physics, and export all outputs."""
    interval_hours = config.interval_minutes / 60.0
    prices = load_market_prices(
        config.csv_path,
        expected_interval_minutes=config.interval_minutes,
        normalize_dst_duplicates=True,
    )

    schedule = solve_single_market(
        market_prices=prices,
        specs=specs,
        interval_hours=interval_hours,
        initial_soc_mwh=INITIAL_SOC_MWH,
    )
    validate_schedule(
        schedule=schedule,
        specs=specs,
        interval_hours=interval_hours,
        initial_soc_mwh=INITIAL_SOC_MWH,
    )
    summary = summarize_schedule(
        schedule=schedule,
        specs=specs,
        interval_hours=interval_hours,
    )

    csv_path = save_schedule_csv(
        schedule,
        config.output_dir / f"{config.key}_schedule.csv",
    )
    chart_path = plot_dispatch_schedule(
        schedule=schedule,
        output_path=config.output_dir / f"{config.key}_dispatch.png",
        title=(
            f"Battery Dispatch & Cumulative Profit — "
            f"{config.name} ({config.resolution_label})"
        ),
        market_name=config.name,
    )
    summary_path = save_executive_summary(
        summary=summary,
        specs=specs,
        schedule=schedule,
        output_path=config.output_dir / f"{config.key}_summary.md",
        market_label=f"V1 — {config.name} ({config.resolution_label})",
    )

    print(
        f"\n=== Battery Profit Optimizer — "
        f"{config.name} ({config.resolution_label}) ==="
    )
    print(
        f"Period:                     "
        f"{schedule['timestamp'].iloc[0]} -> {schedule['timestamp'].iloc[-1]}"
    )
    print(f"Intervals solved:           {summary.total_intervals:,}")
    print(f"Total profit:               £{summary.total_profit_gbp:,.2f}")
    print(
        f"Grid energy imported:       "
        f"{summary.total_grid_energy_imported_mwh:,.2f} MWh"
    )
    print(
        f"Battery energy discharged:  "
        f"{summary.total_battery_energy_discharged_mwh:,.2f} MWh"
    )
    print(
        f"Grid energy exported:       "
        f"{summary.total_grid_energy_exported_mwh:,.2f} MWh"
    )
    print(f"Equivalent full cycles:     {summary.equivalent_full_cycles:,.2f}")
    print(
        f"Active intervals (chg/dis): "
        f"{summary.active_charge_intervals:,} / {summary.active_discharge_intervals:,}"
    )
    print(f"\nSaved schedule CSV:         {csv_path}")
    print(f"Saved dispatch chart PNG:   {chart_path}")
    print(f"Saved executive summary MD: {summary_path}")


def main() -> None:
    """Parse CLI arguments and run the requested standalone market optimization(s)."""
    parser = argparse.ArgumentParser(
        description="Run standalone V1 battery dispatch optimization."
    )
    parser.add_argument(
        "--market",
        choices=["1", "2", "all"],
        default="1",
        help="Which standalone market to optimize: 1, 2, or all (default: 1).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    specs = load_battery_specs(UNITS_PATH)
    selected = ["1", "2"] if args.market == "all" else [args.market]
    for market_id in selected:
        run_single_market_pipeline(MARKETS[market_id], specs)


if __name__ == "__main__":
    main()

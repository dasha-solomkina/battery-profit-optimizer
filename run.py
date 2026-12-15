"""CLI entrypoint for running the V1 Market 1 battery profit optimization."""

from __future__ import annotations

import logging
from pathlib import Path

from battery_profit_optimizer.io import (
    load_battery_specs,
    load_market_prices,
    save_executive_summary,
    save_schedule_csv,
)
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
MARKET_1_PATH = DATA_DIR / "market_1_half_h.csv"
SCHEDULE_OUTPUT_PATH = OUTPUTS_DIR / "market_1_schedule.csv"
CHART_OUTPUT_PATH = OUTPUTS_DIR / "market_1_dispatch.png"
SUMMARY_OUTPUT_PATH = OUTPUTS_DIR / "market_1_summary.md"

MARKET_1_INTERVAL_MINUTES = 30
MARKET_1_INTERVAL_HOURS = MARKET_1_INTERVAL_MINUTES / 60.0
INITIAL_SOC_MWH = 0.0


def main() -> None:
    """Load inputs, solve Market 1 dispatch, validate physics, and save outputs."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    specs = load_battery_specs(UNITS_PATH)
    market_1_prices = load_market_prices(
        MARKET_1_PATH,
        expected_interval_minutes=MARKET_1_INTERVAL_MINUTES,
        normalize_dst_duplicates=True,
    )

    schedule = solve_single_market(
        market_prices=market_1_prices,
        specs=specs,
        interval_hours=MARKET_1_INTERVAL_HOURS,
        initial_soc_mwh=INITIAL_SOC_MWH,
    )
    validate_schedule(
        schedule=schedule,
        specs=specs,
        interval_hours=MARKET_1_INTERVAL_HOURS,
        initial_soc_mwh=INITIAL_SOC_MWH,
    )
    summary = summarize_schedule(
        schedule=schedule,
        specs=specs,
        interval_hours=MARKET_1_INTERVAL_HOURS,
    )

    csv_path = save_schedule_csv(schedule, SCHEDULE_OUTPUT_PATH)
    chart_path = plot_dispatch_schedule(schedule, CHART_OUTPUT_PATH)
    summary_path = save_executive_summary(
        summary=summary,
        specs=specs,
        schedule=schedule,
        output_path=SUMMARY_OUTPUT_PATH,
    )

    print("\n=== Battery Profit Optimizer — V1 (Market 1 Half-Hourly) ===")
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


if __name__ == "__main__":
    main()

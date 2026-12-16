"""CLI entrypoint for V1 standalone and V2 multi-market battery optimization."""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from battery_profit_optimizer.financials import summarize_multi_market
from battery_profit_optimizer.io import (
    load_battery_specs,
    load_market_prices,
    save_executive_summary,
    save_schedule_csv,
    save_v2_executive_summary,
)
from battery_profit_optimizer.models import BatterySpecs, DispatchSummary
from battery_profit_optimizer.multi_market import (
    solve_multi_market,
    validate_multi_market_schedule,
)
from battery_profit_optimizer.solver import (
    solve_single_market,
    summarize_schedule,
    validate_schedule,
)
from battery_profit_optimizer.visualize import (
    plot_dispatch_schedule,
    plot_multi_market_dispatch,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
V1_OUTPUTS_DIR = OUTPUTS_DIR / "v1_single_market"
V2_OUTPUTS_DIR = OUTPUTS_DIR / "v2_multi_market"
UNITS_PATH = DATA_DIR / "units.csv"
INITIAL_SOC_MWH = 0.0
HORIZON_YEARS = 3.0


@dataclass(frozen=True)
class MarketConfig:
    """Configuration for a standalone V1 single-market dispatch run."""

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
        output_dir=V1_OUTPUTS_DIR / "market_1",
    ),
    "2": MarketConfig(
        key="market_2",
        name="Market 2",
        resolution_label="Hourly",
        csv_path=DATA_DIR / "market_2_h.csv",
        interval_minutes=60,
        output_dir=V1_OUTPUTS_DIR / "market_2",
    ),
}


def run_single_market_pipeline(
    config: MarketConfig,
    specs: BatterySpecs,
) -> DispatchSummary:
    """Load prices, solve V1 dispatch, validate physics, and export outputs."""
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
        f"\n=== V1 Standalone — {config.name} ({config.resolution_label}) ==="
    )
    print(
        f"Period:                     "
        f"{schedule['timestamp'].iloc[0]} -> {schedule['timestamp'].iloc[-1]}"
    )
    print(f"Intervals solved:           {summary.total_intervals:,}")
    print(f"Total profit (gross):       £{summary.total_profit_gbp:,.2f}")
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
    print(f"Saved outputs to:           {config.output_dir}")
    print(f"  - {csv_path.name}, {chart_path.name}, {summary_path.name}")
    return summary


def _read_existing_v1_profit(csv_path: Path) -> float | None:
    """Read cumulative gross profit from an existing V1 schedule CSV if available."""
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path, usecols=["cumulative_profit_gbp"])
    if df.empty:
        return None
    return float(df["cumulative_profit_gbp"].iloc[-1])


def run_v2_multi_market_pipeline(
    specs: BatterySpecs,
    v1_m1_profit: float | None = None,
    v1_m2_profit: float | None = None,
) -> None:
    """Run V2 co-optimized Market 1 + Market 2 MILP with degradation & financials."""
    m1_prices = load_market_prices(
        MARKETS["1"].csv_path,
        expected_interval_minutes=30,
        normalize_dst_duplicates=True,
    )
    m2_prices = load_market_prices(
        MARKETS["2"].csv_path,
        expected_interval_minutes=60,
        normalize_dst_duplicates=True,
    )

    schedule = solve_multi_market(
        market_1_prices=m1_prices,
        market_2_prices=m2_prices,
        specs=specs,
        initial_soc_mwh=INITIAL_SOC_MWH,
        window_days=3,
        overlap_days=1,
        apply_degradation=True,
    )
    validate_multi_market_schedule(
        schedule=schedule,
        specs=specs,
        initial_soc_mwh=INITIAL_SOC_MWH,
    )
    summary = summarize_multi_market(
        schedule=schedule,
        specs=specs,
        horizon_years=HORIZON_YEARS,
    )

    if v1_m1_profit is None:
        v1_m1_profit = _read_existing_v1_profit(
            MARKETS["1"].output_dir / "market_1_schedule.csv"
        )
    if v1_m2_profit is None:
        v1_m2_profit = _read_existing_v1_profit(
            MARKETS["2"].output_dir / "market_2_schedule.csv"
        )

    csv_path = save_schedule_csv(schedule, V2_OUTPUTS_DIR / "v2_schedule.csv")
    chart_path = plot_multi_market_dispatch(
        schedule=schedule,
        output_path=V2_OUTPUTS_DIR / "v2_dispatch.png",
    )
    summary_path = save_v2_executive_summary(
        summary=summary,
        specs=specs,
        schedule=schedule,
        output_path=V2_OUTPUTS_DIR / "v2_summary.md",
        v1_market_1_profit_gbp=v1_m1_profit,
        v1_market_2_profit_gbp=v1_m2_profit,
    )

    fin = summary.financials
    print("\n=== V2 Co-Optimized — Market 1 + Market 2 (With Degradation & OPEX) ===")
    print(
        f"Period:                     "
        f"{schedule['timestamp'].iloc[0]} -> {schedule['timestamp'].iloc[-1]}"
    )
    print(f"Intervals solved:           {summary.total_intervals:,}")
    print(
        f"Gross trading profit:       £{fin.gross_trading_profit_gbp:,.2f} "
        f"(M1: £{fin.market_1_profit_gbp:,.2f} | M2: £{fin.market_2_profit_gbp:,.2f})"
    )
    print(
        f"Fixed OPEX ({fin.horizon_years:g} yrs):        -£{fin.fixed_opex_gbp:,.2f}"
    )
    print(
        f"Replacement CAPEX:          -£{fin.replacement_capex_gbp:,.2f} "
        f"(triggered={fin.replacement_capex_triggered})"
    )
    print(f"Net profit:                 £{fin.net_profit_gbp:,.2f}")
    print(
        f"Equivalent full cycles:     {summary.equivalent_full_cycles:,.2f} / "
        f"{specs.lifetime_cycles:,}"
    )
    print(
        f"Usable capacity:            {summary.starting_capacity_mwh:.3f} -> "
        f"{summary.ending_capacity_mwh:.3f} MWh (-{summary.capacity_degraded_pct:.2f}%)"
    )
    print(f"Saved outputs to:           {V2_OUTPUTS_DIR}")
    print(f"  - {csv_path.name}, {chart_path.name}, {summary_path.name}")


def main() -> None:
    """Parse CLI arguments and run V1, V2, or all pipelines."""
    parser = argparse.ArgumentParser(
        description="Run V1 standalone or V2 multi-market battery optimization."
    )
    parser.add_argument(
        "--mode",
        choices=["v1", "v2", "all"],
        default="v2",
        help="Pipeline mode: v1 (single market), v2 (co-optimized), or all (default: v2).",
    )
    parser.add_argument(
        "--market",
        choices=["1", "2", "all"],
        default="all",
        help="For --mode v1: which standalone market to run (default: all).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    specs = load_battery_specs(UNITS_PATH)
    v1_profits: dict[str, float] = {}

    if args.mode in ("v1", "all"):
        selected = (
            ["1", "2"] if (args.mode == "all" or args.market == "all") else [args.market]
        )
        for market_id in selected:
            summary = run_single_market_pipeline(MARKETS[market_id], specs)
            v1_profits[market_id] = summary.total_profit_gbp

    if args.mode in ("v2", "all"):
        run_v2_multi_market_pipeline(
            specs=specs,
            v1_m1_profit=v1_profits.get("1"),
            v1_m2_profit=v1_profits.get("2"),
        )


if __name__ == "__main__":
    main()

"""Input loading, validation, and CSV export helpers."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from battery_profit_optimizer.models import (
    BatterySpecs,
    DispatchSummary,
    MultiMarketSummary,
)

logger = logging.getLogger(__name__)

_REQUIRED_UNIT_PARAMS = {
    "max_charging_rate_mw",
    "max_discharging_rate_mw",
    "max_storage_volume_mwh",
    "battery_charging_efficiency",
    "battery_discharging_efficiency",
    "lifetime_years",
    "lifetime_cycles",
    "storage_volume_degradation_rate_per_cycle",
    "capex_pounds",
    "fixed_operational_costs_pounds_per_year",
}


def _parse_exact_int(params: dict[str, float], key: str) -> int:
    """Convert a numeric CSV parameter to int, rejecting non-integer floats."""
    value = params[key]
    if not float(value).is_integer():
        raise ValueError(f"Parameter '{key}' must be an integer, got {value!r}.")
    return int(value)


def load_battery_specs(path: Path) -> BatterySpecs:
    """Read battery specifications from a two-column ``param,value`` CSV file."""
    df = pd.read_csv(path)
    expected_cols = {"param", "value"}
    if not expected_cols.issubset(df.columns):
        raise ValueError(
            f"Units file {path} must contain columns {sorted(expected_cols)}, "
            f"found {list(df.columns)}."
        )

    if df["param"].isna().any() or df["value"].isna().any():
        raise ValueError(f"Units file {path} contains missing parameter names/values.")

    clean_params = df["param"].astype(str).str.strip()
    if clean_params.duplicated().any():
        dups = clean_params[clean_params.duplicated()].tolist()
        raise ValueError(f"Units file {path} contains duplicate parameters: {dups}.")

    numeric_values = pd.to_numeric(df["value"], errors="raise")
    params: dict[str, float] = {
        name: float(val) for name, val in zip(clean_params, numeric_values)
    }

    missing = sorted(_REQUIRED_UNIT_PARAMS - set(params.keys()))
    if missing:
        raise ValueError(f"Units file {path} is missing required parameters: {missing}")

    return BatterySpecs(
        max_charging_rate_mw=params["max_charging_rate_mw"],
        max_discharging_rate_mw=params["max_discharging_rate_mw"],
        max_storage_volume_mwh=params["max_storage_volume_mwh"],
        battery_charging_efficiency=params["battery_charging_efficiency"],
        battery_discharging_efficiency=params["battery_discharging_efficiency"],
        lifetime_years=_parse_exact_int(params, "lifetime_years"),
        lifetime_cycles=_parse_exact_int(params, "lifetime_cycles"),
        storage_volume_degradation_rate_per_cycle=params[
            "storage_volume_degradation_rate_per_cycle"
        ],
        capex_pounds=params["capex_pounds"],
        fixed_operational_costs_pounds_per_year=params[
            "fixed_operational_costs_pounds_per_year"
        ],
    )


def _normalize_spring_dst_duplicates(
    timestamps: pd.Series,
    expected_step: pd.Timedelta,
) -> tuple[pd.Series, list[pd.Timestamp]]:
    """Repair spring-forward DST mislabelling where 01:00/01:30 are stamped 02:00/02:30.

    On UK spring-forward dates in ``market_1_half_h.csv``, the 48 daily intervals
    appear as ``00:00, 00:30, 02:00, 02:30, 02:00, 02:30, 03:00`` (a +90 min jump
    followed by a repeated pair). Shifting the first pair back by one hour restores
    a contiguous monotonic 30-minute timeline aligned 2:1 with Market 2.
    """
    fixed = timestamps.copy()
    corrected_dates: list[pd.Timestamp] = []
    one_hour = pd.Timedelta(hours=1)
    steps_per_hour = int(one_hour // expected_step)

    if steps_per_hour * expected_step != one_hour:
        return fixed, corrected_dates

    jump_delta = one_hour + expected_step
    n = len(fixed)
    idx = 1
    while idx <= n - 2 * steps_per_hour:
        if fixed.iloc[idx] - fixed.iloc[idx - 1] == jump_delta:
            first_block = fixed.iloc[idx : idx + steps_per_hour]
            second_block = fixed.iloc[idx + steps_per_hour : idx + 2 * steps_per_hour]
            if (first_block.to_numpy() == second_block.to_numpy()).all():
                fixed.iloc[idx : idx + steps_per_hour] = first_block - one_hour
                corrected_dates.append(pd.Timestamp(fixed.iloc[idx]).normalize())
                idx += 2 * steps_per_hour
                continue
        idx += 1

    return fixed, corrected_dates


def load_market_prices(
    path: Path,
    expected_interval_minutes: int = 30,
    normalize_dst_duplicates: bool = True,
) -> pd.DataFrame:
    """Load and validate a wholesale market price CSV (``date,price``).

    Returns a DataFrame with columns:
    - ``timestamp`` (``datetime64[ns]``)
    - ``price_gbp_per_mwh`` (``float64``)
    """
    df = pd.read_csv(path)
    expected_cols = {"date", "price"}
    if not expected_cols.issubset(df.columns):
        raise ValueError(
            f"Market price file {path} must contain columns {sorted(expected_cols)}, "
            f"found {list(df.columns)}."
        )

    if df.empty:
        raise ValueError(f"Market price file {path} is empty.")

    if df["date"].isna().any() or df["price"].isna().any():
        raise ValueError(f"Market price file {path} contains missing date/price cells.")

    timestamps = pd.to_datetime(df["date"], format="%m/%d/%y %H:%M", errors="raise")
    prices = pd.to_numeric(df["price"], errors="raise").astype(float)

    expected_step = pd.Timedelta(minutes=expected_interval_minutes)
    if normalize_dst_duplicates:
        timestamps, corrected_dates = _normalize_spring_dst_duplicates(
            timestamps, expected_step=expected_step
        )
        if corrected_dates:
            formatted = ", ".join(d.strftime("%Y-%m-%d") for d in corrected_dates)
            logger.info(
                "Normalized %d spring-forward DST duplicate hour(s) in %s on: %s",
                len(corrected_dates),
                path.name,
                formatted,
            )

    if timestamps.duplicated().any():
        dup_count = int(timestamps.duplicated().sum())
        raise ValueError(
            f"Market price file {path} still contains {dup_count} duplicate timestamps."
        )

    diffs = timestamps.diff().iloc[1:]
    if not (diffs == expected_step).all():
        bad_counts = diffs[diffs != expected_step].value_counts().to_dict()
        raise ValueError(
            f"Market price file {path} has non-uniform intervals "
            f"(expected {expected_step}): {bad_counts}"
        )

    return pd.DataFrame(
        {
            "timestamp": timestamps.reset_index(drop=True),
            "price_gbp_per_mwh": prices.reset_index(drop=True),
        }
    )


def save_schedule_csv(schedule: pd.DataFrame, output_path: Path) -> Path:
    """Export a dispatch schedule DataFrame to a deterministic CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    schedule.to_csv(
        output_path,
        index=False,
        date_format="%Y-%m-%d %H:%M:%S",
    )
    return output_path


def format_executive_summary(
    summary: DispatchSummary,
    specs: BatterySpecs,
    schedule: pd.DataFrame,
    market_label: str = "V1 — Market 1 (Half-Hourly)",
) -> str:
    """Format a concise Markdown executive summary for a completed dispatch run."""
    start_ts = pd.Timestamp(schedule["timestamp"].iloc[0]).strftime("%Y-%m-%d %H:%M")
    end_ts = pd.Timestamp(schedule["timestamp"].iloc[-1]).strftime("%Y-%m-%d %H:%M")
    idle_intervals = (
        summary.total_intervals
        - summary.active_charge_intervals
        - summary.active_discharge_intervals
    )

    lines = [
        f"# Executive Summary — Battery Profit Optimizer ({market_label})",
        "",
        f"**Period:** {start_ts} to {end_ts} ({summary.total_intervals:,} intervals)",
        "",
        "## Headline Performance",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| **Total profit (gross trading)** | **£{summary.total_profit_gbp:,.2f}** |",
        f"| Grid energy imported | {summary.total_grid_energy_imported_mwh:,.2f} MWh |",
        (
            f"| Battery energy discharged | "
            f"{summary.total_battery_energy_discharged_mwh:,.2f} MWh |"
        ),
        f"| Grid energy exported | {summary.total_grid_energy_exported_mwh:,.2f} MWh |",
        f"| Equivalent full cycles | {summary.equivalent_full_cycles:,.2f} |",
        (
            f"| Active intervals (charge / discharge / idle) | "
            f"{summary.active_charge_intervals:,} / "
            f"{summary.active_discharge_intervals:,} / {idle_intervals:,} |"
        ),
        "",
        "## Battery Parameters Applied (V1 Physics)",
        "",
        (
            f"- Max charging / discharging rate: {specs.max_charging_rate_mw:g} MW / "
            f"{specs.max_discharging_rate_mw:g} MW (battery-side discharge cap)"
        ),
        f"- Storage capacity: {specs.max_storage_volume_mwh:g} MWh",
        (
            "- Charging / discharging efficiency: "
            f"{specs.battery_charging_efficiency:.0%} / "
            f"{specs.battery_discharging_efficiency:.0%} "
            f"(round-trip: {specs.round_trip_efficiency:.2%})"
        ),
        "",
        (
            "> **Note:** V1 reports standalone gross wholesale trading profit only. "
            "Multi-market co-optimization, degradation, fixed OPEX, and cycle-based "
            "replacement CAPEX checks are evaluated in V2 (`outputs/v2_multi_market/`)."
        ),
        "",
    ]
    return "\n".join(lines)


def save_executive_summary(
    summary: DispatchSummary,
    specs: BatterySpecs,
    schedule: pd.DataFrame,
    output_path: Path,
    market_label: str = "V1 — Market 1 (Half-Hourly)",
) -> Path:
    """Write a concise Markdown executive summary to ``output_path``."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = format_executive_summary(
        summary=summary,
        specs=specs,
        schedule=schedule,
        market_label=market_label,
    )
    output_path.write_text(content, encoding="utf-8")
    return output_path


def _fmt_gbp(amount: float) -> str:
    """Format GBP currency with minus sign before the £ symbol (e.g., -£296,293.79)."""
    if amount < 0:
        return f"-£{abs(amount):,.2f}"
    return f"£{amount:,.2f}"


def format_v2_executive_summary(
    summary: MultiMarketSummary,
    specs: BatterySpecs,
    schedule: pd.DataFrame,
    v1_market_1_profit_gbp: float | None = None,
    v1_market_2_profit_gbp: float | None = None,
) -> str:
    """Format a concise Markdown executive summary for a V2 multi-market run."""
    fin = summary.financials
    start_ts = pd.Timestamp(schedule["timestamp"].iloc[0]).strftime("%Y-%m-%d %H:%M")
    end_ts = pd.Timestamp(schedule["timestamp"].iloc[-1]).strftime("%Y-%m-%d %H:%M")
    idle_intervals = (
        summary.total_intervals
        - summary.active_charge_intervals
        - summary.active_discharge_intervals
    )
    capex_status = (
        f"-£{fin.replacement_capex_gbp:,.2f} (triggered: cycles > "
        f"{specs.lifetime_cycles:,})"
        if fin.replacement_capex_triggered
        else f"£0.00 (not triggered: {summary.equivalent_full_cycles:,.1f} / "
        f"{specs.lifetime_cycles:,} cycles)"
    )

    lines = [
        "# Executive Summary — Battery Profit Optimizer (V2: Market 1 + Market 2)",
        "",
        (
            f"**Period:** {start_ts} to {end_ts} "
            f"({summary.total_intervals:,} half-hourly intervals)"
        ),
        "",
        "## Financial Performance",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| **Gross trading profit (combined)** | **{_fmt_gbp(fin.gross_trading_profit_gbp)}** |",
        f"| — Market 1 (half-hourly) net cash flow | {_fmt_gbp(fin.market_1_profit_gbp)} |",
        f"| — Market 2 (hourly) net cash flow | {_fmt_gbp(fin.market_2_profit_gbp)} |",
        (
            f"| Fixed operational costs ({fin.horizon_years:g} yrs × "
            f"£{specs.fixed_operational_costs_pounds_per_year:,.0f}/yr) | "
            f"-£{fin.fixed_opex_gbp:,.2f} |"
        ),
        f"| Replacement CAPEX (> {specs.lifetime_cycles:,} cycles) | {capex_status} |",
        (
            f"| **Net operating profit (after OPEX; initial £{specs.capex_pounds:,.0f} "
            f"CAPEX excluded)** | **{_fmt_gbp(fin.net_profit_gbp)}** |"
        ),
        "",
        "## Operational & Lifecycle Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        (
            f"| Grid energy imported (Total / M1 / M2) | "
            f"{summary.total_grid_energy_imported_mwh:,.2f} MWh "
            f"({summary.market_1_grid_imported_mwh:,.2f} / "
            f"{summary.market_2_grid_imported_mwh:,.2f}) |"
        ),
        (
            f"| Battery energy discharged (Total / M1 / M2) | "
            f"{summary.total_battery_energy_discharged_mwh:,.2f} MWh "
            f"({summary.market_1_battery_discharged_mwh:,.2f} / "
            f"{summary.market_2_battery_discharged_mwh:,.2f}) |"
        ),
        f"| Grid energy exported | {summary.total_grid_energy_exported_mwh:,.2f} MWh |",
        (
            f"| Equivalent full cycles | "
            f"{summary.equivalent_full_cycles:,.2f} / {specs.lifetime_cycles:,} |"
        ),
        (
            f"| Usable storage capacity (start -> end) | "
            f"{summary.starting_capacity_mwh:.3f} MWh -> "
            f"{summary.ending_capacity_mwh:.3f} MWh "
            f"(-{summary.capacity_degraded_pct:.2f}%) |"
        ),
        (
            f"| Active intervals (charge / discharge / idle) | "
            f"{summary.active_charge_intervals:,} / "
            f"{summary.active_discharge_intervals:,} / {idle_intervals:,} |"
        ),
    ]

    if v1_market_1_profit_gbp is not None and v1_market_2_profit_gbp is not None:
        best_single = max(v1_market_1_profit_gbp, v1_market_2_profit_gbp)
        uplift_gbp = fin.gross_trading_profit_gbp - best_single
        uplift_pct = (uplift_gbp / best_single) * 100.0 if best_single > 0 else 0.0
        uplift_prefix = "+" if uplift_gbp >= 0 else ""
        pct_prefix = "+" if uplift_pct >= 0 else ""
        lines.extend(
            [
                "",
                "## V1 vs. V2 Co-Optimization Benchmark (Gross Trading Profit)",
                "",
                "| Strategy | Gross Profit (£) |",
                "|---|---|",
                f"| V1 — Market 1 standalone (half-hourly) | {_fmt_gbp(v1_market_1_profit_gbp)} |",
                f"| V1 — Market 2 standalone (hourly) | {_fmt_gbp(v1_market_2_profit_gbp)} |",
                (
                    "| **V2 — Co-optimized (Market 1 + Market 2)** | "
                    f"**{_fmt_gbp(fin.gross_trading_profit_gbp)}** |"
                ),
                (
                    f"| **Co-optimization uplift vs. best single market** | "
                    f"**{uplift_prefix}{_fmt_gbp(uplift_gbp)} "
                    f"({pct_prefix}{uplift_pct:.1f}%)** |"
                ),
            ]
        )

    lines.extend(
        [
            "",
            "## Modeling Parameters & Rules Applied (V2)",
            "",
            (
                f"- Combined power caps: {specs.max_charging_rate_mw:g} MW charge / "
                f"{specs.max_discharging_rate_mw:g} MW battery-side discharge across both markets"
            ),
            (
                f"- Efficiencies: {specs.battery_charging_efficiency:.0%} charge / "
                f"{specs.battery_discharging_efficiency:.0%} discharge "
                f"(round-trip: {specs.round_trip_efficiency:.2%})"
            ),
            (
                f"- Storage degradation: {specs.storage_volume_degradation_rate_per_cycle:g}% "
                "per full cycle (compound, updated across rolling 3-day windows "
                "with 1-day lookahead)"
            ),
            (
                f"- Asset limits: {specs.lifetime_years} years / "
                f"{specs.lifetime_cycles:,} cycles; replacement CAPEX = "
                f"£{specs.capex_pounds:,.0f} if exceeded"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def save_v2_executive_summary(
    summary: MultiMarketSummary,
    specs: BatterySpecs,
    schedule: pd.DataFrame,
    output_path: Path,
    v1_market_1_profit_gbp: float | None = None,
    v1_market_2_profit_gbp: float | None = None,
) -> Path:
    """Write the V2 multi-market executive summary Markdown report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = format_v2_executive_summary(
        summary=summary,
        specs=specs,
        schedule=schedule,
        v1_market_1_profit_gbp=v1_market_1_profit_gbp,
        v1_market_2_profit_gbp=v1_market_2_profit_gbp,
    )
    output_path.write_text(content, encoding="utf-8")
    return output_path

"""V2 financial accounting and multi-market schedule summarization."""

from __future__ import annotations

import numpy as np
import pandas as pd

from battery_profit_optimizer.models import (
    BatterySpecs,
    FinancialSummary,
    MultiMarketSummary,
)

_HALF_HOUR_DT = 0.5


def evaluate_v2_financials(
    schedule: pd.DataFrame,
    specs: BatterySpecs,
    horizon_years: float = 3.0,
) -> FinancialSummary:
    """Compute V2 realized 3-year P&L (gross profit, fixed OPEX, cycle CAPEX check).

    Assumes the battery is already installed at the start of the horizon (no upfront
    CAPEX deduction). Fixed operational costs are subtracted over ``horizon_years``,
    and replacement CAPEX is only incurred if cumulative cycles exceed
    ``specs.lifetime_cycles``.
    """
    if horizon_years <= 0:
        raise ValueError("horizon_years must be positive.")

    m1_profit = float(schedule["market_1_profit_gbp"].sum())
    m2_profit = float(schedule["market_2_profit_gbp"].sum())
    gross_profit = float(schedule["interval_profit_gbp"].sum())

    fixed_opex = specs.fixed_operational_costs_pounds_per_year * horizon_years
    total_cycles = float(schedule["cumulative_cycles"].iloc[-1])
    replacement_triggered = total_cycles > float(specs.lifetime_cycles)
    replacement_capex = specs.capex_pounds if replacement_triggered else 0.0

    net_profit = gross_profit - fixed_opex - replacement_capex

    return FinancialSummary(
        gross_trading_profit_gbp=gross_profit,
        market_1_profit_gbp=m1_profit,
        market_2_profit_gbp=m2_profit,
        horizon_years=horizon_years,
        fixed_opex_gbp=fixed_opex,
        replacement_capex_triggered=replacement_triggered,
        replacement_capex_gbp=replacement_capex,
        net_profit_gbp=net_profit,
    )


def summarize_multi_market(
    schedule: pd.DataFrame,
    specs: BatterySpecs,
    horizon_years: float = 3.0,
) -> MultiMarketSummary:
    """Compute operational, lifecycle degradation, and financial KPIs for V2."""
    c1 = schedule["market_1_charge_mw"].to_numpy(dtype=np.float64)
    c2 = schedule["market_2_charge_mw"].to_numpy(dtype=np.float64)
    d1 = schedule["market_1_discharge_mw"].to_numpy(dtype=np.float64)
    d2 = schedule["market_2_discharge_mw"].to_numpy(dtype=np.float64)
    tot_c = schedule["total_charge_mw"].to_numpy(dtype=np.float64)
    tot_d = schedule["total_discharge_mw"].to_numpy(dtype=np.float64)

    m1_imp = float(np.sum(c1) * _HALF_HOUR_DT)
    m2_imp = float(np.sum(c2) * _HALF_HOUR_DT)
    tot_imp = m1_imp + m2_imp

    m1_dis = float(np.sum(d1) * _HALF_HOUR_DT)
    m2_dis = float(np.sum(d2) * _HALF_HOUR_DT)
    tot_dis = m1_dis + m2_dis
    tot_exp = tot_dis * specs.battery_discharging_efficiency

    total_cycles = float(schedule["cumulative_cycles"].iloc[-1])
    start_cap = float(specs.max_storage_volume_mwh)
    # Final post-horizon usable capacity after all completed cycles
    end_cap = start_cap * (
        (1.0 - specs.degradation_fraction_per_cycle) ** total_cycles
    )
    degraded_pct = ((start_cap - end_cap) / start_cap) * 100.0

    financials = evaluate_v2_financials(
        schedule=schedule,
        specs=specs,
        horizon_years=horizon_years,
    )

    return MultiMarketSummary(
        total_intervals=len(schedule),
        total_grid_energy_imported_mwh=tot_imp,
        market_1_grid_imported_mwh=m1_imp,
        market_2_grid_imported_mwh=m2_imp,
        total_battery_energy_discharged_mwh=tot_dis,
        market_1_battery_discharged_mwh=m1_dis,
        market_2_battery_discharged_mwh=m2_dis,
        total_grid_energy_exported_mwh=tot_exp,
        equivalent_full_cycles=total_cycles,
        starting_capacity_mwh=start_cap,
        ending_capacity_mwh=end_cap,
        capacity_degraded_pct=degraded_pct,
        active_charge_intervals=int(np.sum(tot_c > 1e-6)),
        active_discharge_intervals=int(np.sum(tot_d > 1e-6)),
        financials=financials,
    )

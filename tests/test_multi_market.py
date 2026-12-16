"""Unit and integration tests for V2 multi-market optimization & financials."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from battery_profit_optimizer.financials import (
    evaluate_v2_financials,
    summarize_multi_market,
)
from battery_profit_optimizer.io import (
    load_battery_specs,
    load_market_prices,
    save_schedule_csv,
    save_v2_executive_summary,
)
from battery_profit_optimizer.models import BatterySpecs
from battery_profit_optimizer.multi_market import (
    solve_multi_market,
    validate_multi_market_schedule,
)
from battery_profit_optimizer.solver import solve_single_market
from battery_profit_optimizer.visualize import plot_multi_market_dispatch

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _specs(
    max_chg: float = 2.0,
    max_dis: float = 2.0,
    max_soc: float = 4.0,
    eta_c: float = 0.95,
    eta_d: float = 0.95,
    deg_pct: float = 0.001,
    lifetime_cycles: int = 5000,
) -> BatterySpecs:
    return BatterySpecs(
        max_charging_rate_mw=max_chg,
        max_discharging_rate_mw=max_dis,
        max_storage_volume_mwh=max_soc,
        battery_charging_efficiency=eta_c,
        battery_discharging_efficiency=eta_d,
        lifetime_years=10,
        lifetime_cycles=lifetime_cycles,
        storage_volume_degradation_rate_per_cycle=deg_pct,
        capex_pounds=500_000.0,
        fixed_operational_costs_pounds_per_year=5_000.0,
    )


def _aligned_dfs(
    p1: list[float],
    p2: list[float],
    start: str = "2020-01-01 00:00",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    m1_ts = pd.date_range(start, periods=len(p1), freq="30min")
    m2_ts = pd.date_range(start, periods=len(p2), freq="1h")
    m1_df = pd.DataFrame({"timestamp": m1_ts, "price_gbp_per_mwh": np.array(p1, float)})
    m2_df = pd.DataFrame({"timestamp": m2_ts, "price_gbp_per_mwh": np.array(p2, float)})
    return m1_df, m2_df


def test_degradation_rate_percent_to_fraction() -> None:
    specs = load_battery_specs(PROJECT_ROOT / "data" / "units.csv")
    assert specs.storage_volume_degradation_rate_per_cycle == pytest.approx(0.001)
    assert specs.degradation_fraction_per_cycle == pytest.approx(1e-5)


def test_v2_market_2_hourly_constancy_and_power_cap() -> None:
    """Market 2 power must be identical across :00 and :30, and total power <= 2 MW."""
    specs = _specs()
    # Hour 0 cheap in M2 (£10), Hour 1 expensive in M2 (£120); M1 also attractive
    m1, m2 = _aligned_dfs(
        p1=[15.0, 20.0, 100.0, 110.0],
        p2=[10.0, 120.0],
    )
    sched = solve_multi_market(m1, m2, specs, overlap_days=0, apply_degradation=False)
    validate_multi_market_schedule(sched, specs)

    # M2 constant across both half-hours of each hour
    assert sched.loc[0, "market_2_charge_mw"] == pytest.approx(
        sched.loc[1, "market_2_charge_mw"]
    )
    assert sched.loc[2, "market_2_discharge_mw"] == pytest.approx(
        sched.loc[3, "market_2_discharge_mw"]
    )
    # Should charge fully in cheaper M2 (£10) and discharge in higher M2 (£120)
    assert sched.loc[0, "market_2_charge_mw"] == pytest.approx(2.0)
    assert sched.loc[2, "market_2_discharge_mw"] == pytest.approx(1.9)
    assert (sched["total_charge_mw"] <= 2.0 + 1e-6).all()
    assert (sched["total_discharge_mw"] <= 2.0 + 1e-6).all()


def test_v2_forbids_cross_market_simultaneous_charge_and_discharge() -> None:
    """Even with a huge simultaneous M1 vs M2 spread, cannot buy & sell at once."""
    specs = _specs()
    # Same instant: M1 = £10 while M2 = £200! Naive LP would pass-through arbitrage.
    m1, m2 = _aligned_dfs(
        p1=[10.0, 10.0, 10.0, 10.0],
        p2=[200.0, 200.0],
    )
    sched = solve_multi_market(m1, m2, specs, overlap_days=0, apply_degradation=False)
    validate_multi_market_schedule(sched, specs)

    simultaneous = (sched["total_charge_mw"] > 1e-6) & (
        sched["total_discharge_mw"] > 1e-6
    )
    assert not simultaneous.any()
    # Optimal legal action: charge in M1 during Hour 0, then discharge in M2 during Hour 1
    assert sched["market_1_charge_mw"].iloc[:2].sum() > 0.0
    assert sched["market_2_discharge_mw"].iloc[2:].sum() > 0.0
    assert sched["cumulative_profit_gbp"].iloc[-1] > 300.0


def test_v2_beats_or_equals_best_single_market() -> None:
    """Co-optimizing M1 + M2 (without degradation) must earn >= each market alone."""
    specs = _specs()
    # M1 cheaper to charge in Hour 0 (£10 vs £30), M2 richer to sell in Hour 1 (£120 vs £80)
    m1, m2 = _aligned_dfs(
        p1=[10.0, 10.0, 80.0, 80.0],
        p2=[30.0, 120.0],
    )
    v1_m1 = solve_single_market(m1, specs, interval_hours=0.5)
    v1_m2 = solve_single_market(m2, specs, interval_hours=1.0)
    v2 = solve_multi_market(m1, m2, specs, overlap_days=0, apply_degradation=False)
    validate_multi_market_schedule(v2, specs)

    v1_best = max(
        float(v1_m1["cumulative_profit_gbp"].iloc[-1]),
        float(v1_m2["cumulative_profit_gbp"].iloc[-1]),
    )
    v2_profit = float(v2["cumulative_profit_gbp"].iloc[-1])
    assert v2_profit > v1_best


def test_v2_degradation_shrinks_capacity_across_months() -> None:
    """Usable storage capacity must shrink in month 2 based on month 1 cycles."""
    # Exaggerated 5%/cycle degradation to verify the capacity fade clearly
    specs = _specs(deg_pct=5.0)
    # 2 days straddling Jan 31 -> Feb 1 (48 half-hours per day = 96 total)
    p1 = [10.0, 10.0, 10.0, 10.0, 100.0, 100.0, 100.0, 100.0] * 12
    p2 = [15.0, 15.0, 95.0, 95.0] * 12
    m1, m2 = _aligned_dfs(p1=p1, p2=p2, start="2020-01-31 00:00")

    sched = solve_multi_market(m1, m2, specs, overlap_days=1, apply_degradation=True)
    validate_multi_market_schedule(sched, specs)

    jan_cap = float(sched.loc[0, "effective_capacity_mwh"])
    feb_cap = float(sched.loc[48, "effective_capacity_mwh"])
    assert jan_cap == pytest.approx(4.0)
    assert feb_cap < jan_cap
    assert (sched["soc_mwh"] <= sched["effective_capacity_mwh"] + 1e-6).all()


def test_v2_financials_opex_and_capex_trigger() -> None:
    specs = _specs(lifetime_cycles=5000)
    base = pd.DataFrame(
        {
            "market_1_profit_gbp": [100_000.0],
            "market_2_profit_gbp": [120_000.0],
            "interval_profit_gbp": [220_000.0],
            "cumulative_cycles": [3_200.0],
        }
    )
    fin_under = evaluate_v2_financials(base, specs, horizon_years=3.0)
    assert fin_under.gross_trading_profit_gbp == pytest.approx(220_000.0)
    assert fin_under.fixed_opex_gbp == pytest.approx(15_000.0)
    assert not fin_under.replacement_capex_triggered
    assert fin_under.replacement_capex_gbp == pytest.approx(0.0)
    assert fin_under.net_profit_gbp == pytest.approx(205_000.0)

    over = base.assign(cumulative_cycles=[5_001.0])
    fin_over = evaluate_v2_financials(over, specs, horizon_years=3.0)
    assert fin_over.replacement_capex_triggered
    assert fin_over.replacement_capex_gbp == pytest.approx(500_000.0)
    assert fin_over.net_profit_gbp == pytest.approx(220_000.0 - 15_000.0 - 500_000.0)


def test_v2_end_to_end_real_slice_outputs(tmp_path: Path) -> None:
    specs = load_battery_specs(PROJECT_ROOT / "data" / "units.csv")
    m1 = load_market_prices(
        PROJECT_ROOT / "data" / "market_1_half_h.csv",
        expected_interval_minutes=30,
    ).iloc[:336]
    m2 = load_market_prices(
        PROJECT_ROOT / "data" / "market_2_h.csv",
        expected_interval_minutes=60,
    ).iloc[:168]

    sched = solve_multi_market(m1, m2, specs, overlap_days=1, apply_degradation=True)
    validate_multi_market_schedule(sched, specs)
    summary = summarize_multi_market(sched, specs, horizon_years=7.0 / 365.0)

    assert summary.total_intervals == 336
    assert summary.financials.gross_trading_profit_gbp > 0.0
    assert summary.ending_capacity_mwh < summary.starting_capacity_mwh

    csv_path = save_schedule_csv(sched, tmp_path / "v2_schedule.csv")
    png_path = plot_multi_market_dispatch(sched, tmp_path / "v2_dispatch.png")
    md_path = save_v2_executive_summary(
        summary=summary,
        specs=specs,
        schedule=sched,
        output_path=tmp_path / "v2_summary.md",
        v1_market_1_profit_gbp=1000.0,
        v1_market_2_profit_gbp=1100.0,
    )
    assert csv_path.exists() and csv_path.stat().st_size > 0
    assert png_path.exists() and png_path.stat().st_size > 0
    assert (
        md_path.exists()
        and "Net operating profit" in md_path.read_text(encoding="utf-8")
    )

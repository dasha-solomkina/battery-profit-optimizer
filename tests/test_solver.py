"""Unit and integration tests for battery_profit_optimizer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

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

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _default_specs(
    max_chg: float = 2.0,
    max_dis: float = 2.0,
    max_soc: float = 4.0,
    eta_c: float = 0.95,
    eta_d: float = 0.95,
) -> BatterySpecs:
    return BatterySpecs(
        max_charging_rate_mw=max_chg,
        max_discharging_rate_mw=max_dis,
        max_storage_volume_mwh=max_soc,
        battery_charging_efficiency=eta_c,
        battery_discharging_efficiency=eta_d,
        lifetime_years=10,
        lifetime_cycles=5000,
        storage_volume_degradation_rate_per_cycle=0.001,
        capex_pounds=500_000.0,
        fixed_operational_costs_pounds_per_year=5_000.0,
    )


def _make_prices_df(prices: list[float], freq: str = "30min") -> pd.DataFrame:
    timestamps = pd.date_range("2020-01-01 00:00", periods=len(prices), freq=freq)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "price_gbp_per_mwh": np.array(prices, dtype=float),
        }
    )


def test_load_battery_specs_real_file() -> None:
    specs = load_battery_specs(PROJECT_ROOT / "data" / "units.csv")
    assert specs.max_charging_rate_mw == 2.0
    assert specs.max_discharging_rate_mw == 2.0
    assert specs.max_storage_volume_mwh == 4.0
    assert specs.battery_charging_efficiency == 0.95
    assert specs.battery_discharging_efficiency == 0.95
    assert specs.lifetime_years == 10
    assert specs.lifetime_cycles == 5000
    assert specs.storage_volume_degradation_rate_per_cycle == 0.001
    assert specs.capex_pounds == 500_000.0
    assert specs.fixed_operational_costs_pounds_per_year == 5_000.0
    assert specs.round_trip_efficiency == pytest.approx(0.9025)


def test_load_market_prices_normalizes_spring_dst_duplicates(tmp_path: Path) -> None:
    csv_path = tmp_path / "dst_sample.csv"
    csv_path.write_text(
        (
            "date,price\n"
            "3/25/18 0:00,61.52\n"
            "3/25/18 0:30,61.52\n"
            "3/25/18 2:00,55.37\n"
            "3/25/18 2:30,55.37\n"
            "3/25/18 2:00,46.77\n"
            "3/25/18 2:30,44.56\n"
            "3/25/18 3:00,44.15\n"
        ),
        encoding="utf-8",
    )

    df = load_market_prices(
        csv_path, expected_interval_minutes=30, normalize_dst_duplicates=True
    )
    expected_ts = pd.date_range("2018-03-25 00:00", periods=7, freq="30min")
    assert list(df["timestamp"]) == list(expected_ts)
    assert list(df["price_gbp_per_mwh"]) == [
        61.52,
        61.52,
        55.37,
        55.37,
        46.77,
        44.56,
        44.15,
    ]


def test_load_market_prices_rejects_missing_values(tmp_path: Path) -> None:
    csv_path = tmp_path / "missing.csv"
    csv_path.write_text(
        "date,price\n1/1/20 0:00,50.0\n1/1/20 0:30,\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing"):
        load_market_prices(csv_path, expected_interval_minutes=30)


def test_solver_known_answer_simple_arbitrage() -> None:
    """Charge full 2 MW in interval 0, discharge exact stored 0.95 MWh in interval 1.

    Battery-side power cap math (dt = 0.5 h, eta_c = eta_d = 0.95):
    - Interval 0 (price £10): charge 2.0 MW -> 1.0 MWh bought (£10 cost),
      SoC becomes 0.95 MWh.
    - Interval 1 (price £100): discharge 1.9 MW -> 0.95 MWh drawn from battery,
      0.95 * 0.95 = 0.9025 MWh exported to grid (£90.25 revenue), SoC -> 0.0 MWh.
    - Net profit = £90.25 - £10.00 = £80.25.
    """
    specs = _default_specs()
    prices = _make_prices_df([10.0, 100.0])

    schedule = solve_single_market(prices, specs, interval_hours=0.5)
    validate_schedule(schedule, specs, interval_hours=0.5)

    assert schedule.loc[0, "charge_mw"] == pytest.approx(2.0)
    assert schedule.loc[0, "discharge_mw"] == pytest.approx(0.0)
    assert schedule.loc[0, "soc_mwh"] == pytest.approx(0.95)

    assert schedule.loc[1, "charge_mw"] == pytest.approx(0.0)
    assert schedule.loc[1, "discharge_mw"] == pytest.approx(1.9)
    assert schedule.loc[1, "soc_mwh"] == pytest.approx(0.0)
    assert schedule.loc[1, "cumulative_profit_gbp"] == pytest.approx(80.25)


def test_solver_skips_spread_below_round_trip_efficiency_threshold() -> None:
    """With 90.25% RTE, a 5% price spread (100 -> 105) is unprofitable."""
    specs = _default_specs()
    prices = _make_prices_df([100.0, 105.0, 100.0, 105.0])

    schedule = solve_single_market(prices, specs, interval_hours=0.5)
    validate_schedule(schedule, specs, interval_hours=0.5)

    assert (schedule["charge_mw"] == 0.0).all()
    assert (schedule["discharge_mw"] == 0.0).all()
    assert schedule["cumulative_profit_gbp"].iloc[-1] == pytest.approx(0.0)


def test_solver_negative_prices_enforces_no_simultaneous_charge_discharge() -> None:
    """Negative prices must not allow simultaneous charging & discharging."""
    specs = _default_specs()
    prices = _make_prices_df([-50.0, -50.0, -20.0, 80.0, 100.0])

    schedule = solve_single_market(prices, specs, interval_hours=0.5)
    validate_schedule(schedule, specs, interval_hours=0.5)

    simultaneous = (schedule["charge_mw"] > 1e-6) & (schedule["discharge_mw"] > 1e-6)
    assert not simultaneous.any()
    # Must profit from getting paid to charge during negative prices and selling later
    assert schedule["charge_mw"].iloc[0] == pytest.approx(2.0)
    assert schedule["cumulative_profit_gbp"].iloc[-1] > 100.0


def test_solver_respects_storage_capacity_and_initial_soc() -> None:
    specs = _default_specs(max_chg=2.0, max_dis=2.0, max_soc=1.0, eta_c=1.0, eta_d=1.0)
    prices = _make_prices_df([10.0, 10.0, 100.0, 100.0])

    schedule = solve_single_market(
        prices, specs, interval_hours=0.5, initial_soc_mwh=0.5
    )
    validate_schedule(schedule, specs, interval_hours=0.5, initial_soc_mwh=0.5)

    # Can only add 0.5 MWh before hitting 1.0 MWh cap, then discharge full 1.0 MWh
    assert schedule["soc_mwh"].max() == pytest.approx(1.0)
    assert schedule["soc_mwh"].iloc[-1] == pytest.approx(0.0)
    assert schedule["cumulative_profit_gbp"].iloc[-1] == pytest.approx(
        -0.5 * 10.0 + 1.0 * 100.0
    )


def test_end_to_end_real_slice_outputs_and_summary(tmp_path: Path) -> None:
    specs = load_battery_specs(PROJECT_ROOT / "data" / "units.csv")
    m1 = load_market_prices(
        PROJECT_ROOT / "data" / "market_1_half_h.csv",
        expected_interval_minutes=30,
    )
    # 7 days (336 half-hour intervals)
    sample = m1.iloc[:336].reset_index(drop=True)

    schedule = solve_single_market(sample, specs, interval_hours=0.5)
    validate_schedule(schedule, specs, interval_hours=0.5)
    summary = summarize_schedule(schedule, specs, interval_hours=0.5)

    assert summary.total_intervals == 336
    assert summary.total_profit_gbp > 0.0
    assert summary.total_grid_energy_imported_mwh > 0.0
    assert summary.total_grid_energy_exported_mwh == pytest.approx(
        summary.total_battery_energy_discharged_mwh
        * specs.battery_discharging_efficiency
    )

    csv_path = save_schedule_csv(schedule, tmp_path / "schedule.csv")
    png_path = plot_dispatch_schedule(schedule, tmp_path / "dispatch.png")
    summary_path = save_executive_summary(
        summary=summary,
        specs=specs,
        schedule=schedule,
        output_path=tmp_path / "summary.md",
    )
    assert csv_path.exists() and csv_path.stat().st_size > 0
    assert png_path.exists() and png_path.stat().st_size > 0
    assert summary_path.exists() and summary_path.stat().st_size > 0

    summary_text = summary_path.read_text(encoding="utf-8")
    assert "Total profit" in summary_text
    assert "Grid energy imported" in summary_text
    assert "Battery energy discharged" in summary_text
    assert "Grid energy exported" in summary_text
    assert "Equivalent full cycles" in summary_text

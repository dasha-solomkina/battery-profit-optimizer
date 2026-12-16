"""Domain data models for battery specifications, dispatch, and financials."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BatterySpecs:
    """Physical and economic parameters loaded from ``data/units.csv``.

    Notes on units:
    - ``battery_charging_efficiency`` and ``battery_discharging_efficiency`` are
      stored as decimal fractions (e.g., ``0.95`` = 95% efficiency / 5% loss).
    - ``storage_volume_degradation_rate_per_cycle`` is stored in **percent per
      cycle** matching the source specification (e.g., ``0.001`` = ``0.001%/cycle``
      = ``0.00001`` fraction per cycle). Use ``degradation_fraction_per_cycle``
      for decimal math.
    """

    max_charging_rate_mw: float
    max_discharging_rate_mw: float
    max_storage_volume_mwh: float
    battery_charging_efficiency: float
    battery_discharging_efficiency: float
    lifetime_years: int
    lifetime_cycles: int
    storage_volume_degradation_rate_per_cycle: float
    capex_pounds: float
    fixed_operational_costs_pounds_per_year: float

    def __post_init__(self) -> None:
        if self.max_charging_rate_mw <= 0:
            raise ValueError("max_charging_rate_mw must be positive.")
        if self.max_discharging_rate_mw <= 0:
            raise ValueError("max_discharging_rate_mw must be positive.")
        if self.max_storage_volume_mwh <= 0:
            raise ValueError("max_storage_volume_mwh must be positive.")
        if not (0.0 < self.battery_charging_efficiency <= 1.0):
            raise ValueError("battery_charging_efficiency must be in (0, 1].")
        if not (0.0 < self.battery_discharging_efficiency <= 1.0):
            raise ValueError("battery_discharging_efficiency must be in (0, 1].")
        if self.lifetime_years <= 0:
            raise ValueError("lifetime_years must be positive.")
        if self.lifetime_cycles <= 0:
            raise ValueError("lifetime_cycles must be positive.")
        if not (0.0 <= self.storage_volume_degradation_rate_per_cycle < 100.0):
            raise ValueError(
                "storage_volume_degradation_rate_per_cycle (%/cycle) "
                "must be in [0, 100)."
            )
        if self.capex_pounds < 0:
            raise ValueError("capex_pounds must be non-negative.")
        if self.fixed_operational_costs_pounds_per_year < 0:
            raise ValueError(
                "fixed_operational_costs_pounds_per_year must be non-negative."
            )

    @property
    def round_trip_efficiency(self) -> float:
        """Combined charging and discharging efficiency (fraction)."""
        return self.battery_charging_efficiency * self.battery_discharging_efficiency

    @property
    def degradation_fraction_per_cycle(self) -> float:
        """Decimal storage capacity loss per equivalent full cycle."""
        return self.storage_volume_degradation_rate_per_cycle / 100.0


@dataclass(frozen=True)
class DispatchSummary:
    """Headline performance metrics for a V1 single-market dispatch schedule."""

    total_profit_gbp: float
    total_grid_energy_imported_mwh: float
    total_battery_energy_discharged_mwh: float
    total_grid_energy_exported_mwh: float
    equivalent_full_cycles: float
    active_charge_intervals: int
    active_discharge_intervals: int
    total_intervals: int


@dataclass(frozen=True)
class FinancialSummary:
    """V2 realized financial breakdown (gross trading, OPEX, replacement CAPEX)."""

    gross_trading_profit_gbp: float
    market_1_profit_gbp: float
    market_2_profit_gbp: float
    horizon_years: float
    fixed_opex_gbp: float
    replacement_capex_triggered: bool
    replacement_capex_gbp: float
    net_profit_gbp: float


@dataclass(frozen=True)
class MultiMarketSummary:
    """Headline operational, lifecycle, and financial metrics for V2 co-optimization."""

    total_intervals: int
    total_grid_energy_imported_mwh: float
    market_1_grid_imported_mwh: float
    market_2_grid_imported_mwh: float
    total_battery_energy_discharged_mwh: float
    market_1_battery_discharged_mwh: float
    market_2_battery_discharged_mwh: float
    total_grid_energy_exported_mwh: float
    equivalent_full_cycles: float
    starting_capacity_mwh: float
    ending_capacity_mwh: float
    capacity_degraded_pct: float
    active_charge_intervals: int
    active_discharge_intervals: int
    financials: FinancialSummary

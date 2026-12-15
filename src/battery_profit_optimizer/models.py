"""Domain data models for battery specifications and dispatch summaries."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BatterySpecs:
    """Physical and economic parameters loaded from ``data/units.csv``.

    V1 dispatch optimization uses the five physical parameters:
    - ``max_charging_rate_mw``
    - ``max_discharging_rate_mw``
    - ``max_storage_volume_mwh``
    - ``battery_charging_efficiency``
    - ``battery_discharging_efficiency``

    The remaining lifecycle and financial parameters are parsed and validated
    so they are available for V2 extensions without changing the loader.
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
        if not (0.0 <= self.storage_volume_degradation_rate_per_cycle < 1.0):
            raise ValueError(
                "storage_volume_degradation_rate_per_cycle must be in [0, 1)."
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


@dataclass(frozen=True)
class DispatchSummary:
    """Headline performance metrics for a completed dispatch schedule."""

    total_profit_gbp: float
    total_grid_energy_imported_mwh: float
    total_battery_energy_discharged_mwh: float
    total_grid_energy_exported_mwh: float
    equivalent_full_cycles: float
    active_charge_intervals: int
    active_discharge_intervals: int
    total_intervals: int

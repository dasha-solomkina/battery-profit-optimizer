"""Single-market battery dispatch optimization using MILP (SciPy HiGHS)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from battery_profit_optimizer.models import BatterySpecs, DispatchSummary

_ZERO_SNAP_TOL = 1e-9


def _build_milp_inputs(
    prices: np.ndarray,
    specs: BatterySpecs,
    interval_hours: float,
    initial_soc_mwh: float,
) -> tuple[np.ndarray, np.ndarray, Bounds, LinearConstraint, int]:
    """Build the optimization problem inputs for SciPy's ``milp`` solver.

    SciPy requires all unknowns to live in a single flat 1D array ``x``.
    For ``T`` time intervals (e.g. 52,608 half-hours), we pack the unknowns
    side-by-side into four sections:
    1. ``charge_mw``    (T numbers) -- how fast we buy power from the grid (0..2 MW)
    2. ``discharge_mw`` (T numbers) -- how fast we draw power from the battery (0..2 MW)
    3. ``soc_mwh``      (T numbers) -- energy left in the battery at each step (0..4 MWh)
    4. ``is_charging``  (K switches, 0 or 1) -- enforces "charge OR discharge, never both"

    How energy and money flow in one interval (length ``dt`` hours):
    - Charging: we buy ``charge_mw * dt`` MWh from the grid, but 5% is lost on the
      way in, so the battery only gains ``0.95 * charge_mw * dt`` MWh.
    - Discharging: we draw ``discharge_mw * dt`` MWh out of the battery, and 5% is
      lost on the way out, so we only sell ``0.95 * discharge_mw * dt`` MWh to the grid.

    Why we only add the 0/1 ``is_charging`` switch on zero/negative-price intervals:
    - When electricity prices are positive, charging and discharging at the same time
      always loses money (because 9.75% of the energy is wasted as heat), so the solver
      never does it on its own.
    - When electricity prices are negative (the grid pays us to consume power), a solver
      without this switch would intentionally waste energy by charging and discharging
      at the same time to collect free money. The 0/1 switch blocks that loophole.
    """
    n_steps = len(prices)
    eta_c = specs.battery_charging_efficiency
    eta_d = specs.battery_discharging_efficiency
    max_chg = specs.max_charging_rate_mw
    max_dis = specs.max_discharging_rate_mw
    max_soc = specs.max_storage_volume_mwh

    if specs.round_trip_efficiency >= 1.0 - 1e-12:
        binary_indices = np.arange(n_steps, dtype=np.int64)
    else:
        binary_indices = np.flatnonzero(prices <= 0.0).astype(np.int64)

    n_bin = len(binary_indices)
    n_vars = 3 * n_steps + n_bin

    # Objective: SciPy minimizes (obj * x), so we negate profit to maximize it.
    # profit = price * (export_efficiency * discharge - charge) * interval_hours
    obj = np.zeros(n_vars, dtype=np.float64)
    obj[0:n_steps] = prices * interval_hours  # cost of buying power
    obj[n_steps : 2 * n_steps] = -prices * eta_d * interval_hours  # revenue from selling

    # Variable bounds
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.empty(n_vars, dtype=np.float64)
    ub[0:n_steps] = max_chg
    ub[n_steps : 2 * n_steps] = max_dis
    ub[2 * n_steps : 3 * n_steps] = max_soc
    if n_bin > 0:
        ub[3 * n_steps :] = 1.0
    bounds = Bounds(lb=lb, ub=ub)

    # Integrality: 0 = continuous, 1 = integer (binary with bounds [0, 1])
    integrality = np.zeros(n_vars, dtype=np.int8)
    if n_bin > 0:
        integrality[3 * n_steps :] = 1

    # --- Rule 1: Battery energy tracking (one row per time interval) ---
    # Plain-English rule:
    #   new_soc = prev_soc + (efficiency * charge * hours) - (discharge * hours)
    #
    # SciPy needs all unknowns on the left and constants on the right:
    #   First interval (t = 0):
    #     soc[0] - (efficiency * hours) * charge[0] + hours * discharge[0] = initial_soc
    #   Every next interval (t >= 1):
    #     soc[t] - soc[t - 1] - (efficiency * hours) * charge[t] + hours * discharge[t] = 0
    t_idx = np.arange(n_steps, dtype=np.int64)

    soc_rows = np.concatenate([t_idx, t_idx[1:], t_idx, t_idx])
    soc_cols = np.concatenate(
        [
            2 * n_steps + t_idx,  # +1 * soc[t]
            2 * n_steps + t_idx[:-1],  # -1 * soc[t - 1]
            t_idx,  # -(efficiency * hours) * charge[t]
            n_steps + t_idx,  # +hours * discharge[t]
        ]
    )
    soc_vals = np.concatenate(
        [
            np.ones(n_steps, dtype=np.float64),
            -np.ones(n_steps - 1, dtype=np.float64),
            np.full(n_steps, -eta_c * interval_hours, dtype=np.float64),
            np.full(n_steps, interval_hours, dtype=np.float64),
        ]
    )

    con_lb = np.zeros(n_steps + 2 * n_bin, dtype=np.float64)
    con_ub = np.zeros(n_steps + 2 * n_bin, dtype=np.float64)
    con_lb[0] = initial_soc_mwh
    con_ub[0] = initial_soc_mwh

    if n_bin > 0:
        # --- Rule 2: Charge OR discharge, never both (two rows per switch) ---
        # Using switch = 1 (charging mode) or switch = 0 (discharging mode):
        #   Row A: charge    - max_chg * switch <= 0        (switch=0 blocks charging)
        #   Row B: discharge + max_dis * switch <= max_dis  (switch=1 blocks discharging)
        k_idx = np.arange(n_bin, dtype=np.int64)
        z_cols = 3 * n_steps + k_idx
        chg_row_ids = n_steps + k_idx
        dis_row_ids = n_steps + n_bin + k_idx

        bin_rows = np.concatenate([chg_row_ids, chg_row_ids, dis_row_ids, dis_row_ids])
        bin_cols = np.concatenate(
            [
                binary_indices,  # +1 * charge[t]
                z_cols,  # -max_chg * switch[k]
                n_steps + binary_indices,  # +1 * discharge[t]
                z_cols,  # +max_dis * switch[k]
            ]
        )
        bin_vals = np.concatenate(
            [
                np.ones(n_bin, dtype=np.float64),
                np.full(n_bin, -max_chg, dtype=np.float64),
                np.ones(n_bin, dtype=np.float64),
                np.full(n_bin, max_dis, dtype=np.float64),
            ]
        )

        all_rows = np.concatenate([soc_rows, bin_rows])
        all_cols = np.concatenate([soc_cols, bin_cols])
        all_vals = np.concatenate([soc_vals, bin_vals])

        con_lb[n_steps:] = -np.inf
        con_ub[n_steps : n_steps + n_bin] = 0.0
        con_ub[n_steps + n_bin :] = max_dis
    else:
        all_rows = soc_rows
        all_cols = soc_cols
        all_vals = soc_vals

    # convert coordinate lists into a compressed sparse matrix (only storing non-zero numbers, using ~3 MB instead of ~68 GB)
    matrix = sparse.csc_matrix(
        (all_vals, (all_rows, all_cols)),
        shape=(n_steps + 2 * n_bin, n_vars),
    )
    constraints = LinearConstraint(matrix, lb=con_lb, ub=con_ub)
    return obj, integrality, bounds, constraints, n_steps


def solve_single_market(
    market_prices: pd.DataFrame,
    specs: BatterySpecs,
    interval_hours: float = 0.5,
    initial_soc_mwh: float = 0.0,
) -> pd.DataFrame:
    """Compute the profit-maximizing dispatch schedule for a single market.

    Parameters
    ----------
    market_prices:
        Validated DataFrame containing ``timestamp`` and ``price_gbp_per_mwh``.
    specs:
        Battery technical specifications.
    interval_hours:
        Duration of each market interval in hours (``0.5`` for Market 1).
    initial_soc_mwh:
        Starting battery State of Charge in MWh (default ``0.0``).

    Returns
    -------
    pd.DataFrame
        Interval-by-interval dispatch schedule with columns:
        ``timestamp``, ``price_gbp_per_mwh``, ``charge_mw``, ``discharge_mw``,
        ``soc_mwh``, ``interval_profit_gbp``, ``cumulative_profit_gbp``.
    """
    required_cols = {"timestamp", "price_gbp_per_mwh"}
    if not required_cols.issubset(market_prices.columns):
        raise ValueError(
            f"market_prices must contain columns {sorted(required_cols)}, "
            f"found {list(market_prices.columns)}."
        )
    if market_prices.empty:
        raise ValueError("market_prices cannot be empty.")
    if interval_hours <= 0:
        raise ValueError("interval_hours must be positive.")
    if not (0.0 <= initial_soc_mwh <= specs.max_storage_volume_mwh):
        raise ValueError(
            f"initial_soc_mwh ({initial_soc_mwh}) must be within "
            f"[0, {specs.max_storage_volume_mwh}]."
        )

    prices = market_prices["price_gbp_per_mwh"].to_numpy(dtype=np.float64)
    obj, integrality, bounds, constraints, n_steps = _build_milp_inputs(
        prices=prices,
        specs=specs,
        interval_hours=interval_hours,
        initial_soc_mwh=initial_soc_mwh,
    )

    result = milp(
        c=obj,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"mip_rel_gap": 1e-9},
    )
    if not result.success or result.x is None:
        raise RuntimeError(
            f"MILP solver failed (status={result.status}): {result.message}"
        )

    # Extract dispatch decisions and clean solver floating-point dust near zero
    charge_mw = np.where(
        np.abs(result.x[0:n_steps]) < _ZERO_SNAP_TOL,
        0.0,
        result.x[0:n_steps],
    )
    discharge_mw = np.where(
        np.abs(result.x[n_steps : 2 * n_steps]) < _ZERO_SNAP_TOL,
        0.0,
        result.x[n_steps : 2 * n_steps],
    )

    # Reconstruct SoC and profits directly from cleaned power values for consistency
    delta_soc = (
        specs.battery_charging_efficiency * charge_mw - discharge_mw
    ) * interval_hours
    soc_mwh = initial_soc_mwh + np.cumsum(delta_soc)
    soc_mwh = np.where(np.abs(soc_mwh) < _ZERO_SNAP_TOL, 0.0, soc_mwh)
    soc_mwh = np.where(
        np.abs(soc_mwh - specs.max_storage_volume_mwh) < _ZERO_SNAP_TOL,
        specs.max_storage_volume_mwh,
        soc_mwh,
    )

    interval_profit_gbp = (
        prices
        * (specs.battery_discharging_efficiency * discharge_mw - charge_mw)
        * interval_hours
    )
    cumulative_profit_gbp = np.cumsum(interval_profit_gbp)

    return pd.DataFrame(
        {
            "timestamp": market_prices["timestamp"].reset_index(drop=True),
            "price_gbp_per_mwh": prices,
            "charge_mw": charge_mw,
            "discharge_mw": discharge_mw,
            "soc_mwh": soc_mwh,
            "interval_profit_gbp": interval_profit_gbp,
            "cumulative_profit_gbp": cumulative_profit_gbp,
        }
    )


def validate_schedule(
    schedule: pd.DataFrame,
    specs: BatterySpecs,
    interval_hours: float = 0.5,
    initial_soc_mwh: float = 0.0,
    tol: float = 1e-6,
) -> None:
    """Independently verify all physical and accounting constraints of a schedule."""
    required_cols = {
        "timestamp",
        "price_gbp_per_mwh",
        "charge_mw",
        "discharge_mw",
        "soc_mwh",
        "interval_profit_gbp",
        "cumulative_profit_gbp",
    }
    missing = sorted(required_cols - set(schedule.columns))
    if missing:
        raise ValueError(f"Schedule is missing required columns: {missing}")

    charge = schedule["charge_mw"].to_numpy(dtype=np.float64)
    discharge = schedule["discharge_mw"].to_numpy(dtype=np.float64)
    soc = schedule["soc_mwh"].to_numpy(dtype=np.float64)
    prices = schedule["price_gbp_per_mwh"].to_numpy(dtype=np.float64)
    interval_profit = schedule["interval_profit_gbp"].to_numpy(dtype=np.float64)
    cumulative_profit = schedule["cumulative_profit_gbp"].to_numpy(dtype=np.float64)

    if (charge < -tol).any() or (charge > specs.max_charging_rate_mw + tol).any():
        raise ValueError("charge_mw violates [0, max_charging_rate_mw] bounds.")

    if (discharge < -tol).any() or (
        discharge > specs.max_discharging_rate_mw + tol
    ).any():
        raise ValueError("discharge_mw violates [0, max_discharging_rate_mw] bounds.")

    if (soc < -tol).any() or (soc > specs.max_storage_volume_mwh + tol).any():
        raise ValueError("soc_mwh violates [0, max_storage_volume_mwh] bounds.")

    simultaneous = (charge > tol) & (discharge > tol)
    if simultaneous.any():
        count = int(simultaneous.sum())
        raise ValueError(
            f"Schedule has simultaneous charge and discharge in {count} interval(s)."
        )

    prev_soc = np.empty_like(soc)
    prev_soc[0] = initial_soc_mwh
    prev_soc[1:] = soc[:-1]
    expected_soc = (
        prev_soc
        + (specs.battery_charging_efficiency * charge - discharge) * interval_hours
    )
    max_soc_err = float(np.max(np.abs(soc - expected_soc)))
    if max_soc_err > tol:
        raise ValueError(
            f"SoC transition balance violated (max error: {max_soc_err:.3e} MWh)."
        )

    expected_profit = (
        prices
        * (specs.battery_discharging_efficiency * discharge - charge)
        * interval_hours
    )
    max_profit_err = float(np.max(np.abs(interval_profit - expected_profit)))
    if max_profit_err > tol:
        raise ValueError(
            f"interval_profit_gbp mismatch (max error: {max_profit_err:.3e} GBP)."
        )

    expected_cum = np.cumsum(expected_profit)
    max_cum_err = float(np.max(np.abs(cumulative_profit - expected_cum)))
    if max_cum_err > tol:
        raise ValueError(
            f"cumulative_profit_gbp mismatch (max error: {max_cum_err:.3e} GBP)."
        )


def summarize_schedule(
    schedule: pd.DataFrame,
    specs: BatterySpecs,
    interval_hours: float = 0.5,
) -> DispatchSummary:
    """Compute headline summary metrics from a solved dispatch schedule."""
    charge = schedule["charge_mw"].to_numpy(dtype=np.float64)
    discharge = schedule["discharge_mw"].to_numpy(dtype=np.float64)

    total_grid_import = float(np.sum(charge) * interval_hours)
    total_battery_discharge = float(np.sum(discharge) * interval_hours)
    total_grid_export = total_battery_discharge * specs.battery_discharging_efficiency
    total_profit = float(schedule["interval_profit_gbp"].sum())
    cycles = total_battery_discharge / specs.max_storage_volume_mwh

    return DispatchSummary(
        total_profit_gbp=total_profit,
        total_grid_energy_imported_mwh=total_grid_import,
        total_battery_energy_discharged_mwh=total_battery_discharge,
        total_grid_energy_exported_mwh=total_grid_export,
        equivalent_full_cycles=cycles,
        active_charge_intervals=int(np.sum(charge > 1e-6)),
        active_discharge_intervals=int(np.sum(discharge > 1e-6)),
        total_intervals=len(schedule),
    )

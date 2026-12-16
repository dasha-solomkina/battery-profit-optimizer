"""V2 multi-market co-optimization (Market 1 half-hourly + Market 2 hourly)."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from battery_profit_optimizer.models import BatterySpecs

logger = logging.getLogger(__name__)

_ZERO_SNAP_TOL = 1e-9
_HALF_HOUR_DT = 0.5
_FULL_HOUR_DT = 1.0


def _validate_aligned_markets(
    market_1_prices: pd.DataFrame,
    market_2_prices: pd.DataFrame,
) -> tuple[pd.Series, np.ndarray, np.ndarray]:
    """Verify Market 1 (30-min) and Market 2 (60-min) align cleanly 2:1."""
    required = {"timestamp", "price_gbp_per_mwh"}
    for label, df in (("market_1_prices", market_1_prices), ("market_2_prices", market_2_prices)):
        if not required.issubset(df.columns):
            raise ValueError(
                f"{label} must contain columns {sorted(required)}, "
                f"found {list(df.columns)}."
            )
        if df.empty:
            raise ValueError(f"{label} cannot be empty.")

    if len(market_1_prices) != 2 * len(market_2_prices):
        raise ValueError(
            f"Expected 2 Market 1 half-hours per Market 2 hour, got "
            f"{len(market_1_prices)} vs {len(market_2_prices)}."
        )

    m1_ts = pd.to_datetime(market_1_prices["timestamp"]).reset_index(drop=True)
    m2_ts = pd.to_datetime(market_2_prices["timestamp"]).reset_index(drop=True)

    if not (m1_ts.iloc[::2].to_numpy() == m2_ts.to_numpy()).all():
        raise ValueError("Even Market 1 timestamps do not match Market 2 hourly timestamps.")
    if not (
        (m1_ts.iloc[1::2].to_numpy() - m2_ts.to_numpy()) == np.timedelta64(30, "m")
    ).all():
        raise ValueError("Odd Market 1 timestamps are not 30 minutes after Market 2 hours.")

    p1 = market_1_prices["price_gbp_per_mwh"].to_numpy(dtype=np.float64)
    p2 = market_2_prices["price_gbp_per_mwh"].to_numpy(dtype=np.float64)
    return m1_ts, p1, p2


def _initial_binary_indices(
    p1: np.ndarray,
    p2: np.ndarray,
    specs: BatterySpecs,
) -> np.ndarray:
    """Identify half-hours that need a 0/1 charge-or-discharge switch.

    When round-trip efficiency < 100%, a switch is needed wherever either price
    is non-positive or the simultaneous M1-vs-M2 spread exceeds efficiency loss.
    """
    n_hh = len(p1)
    if specs.round_trip_efficiency >= 1.0 - 1e-12:
        return np.arange(n_hh, dtype=np.int64)
    p2_hh = np.repeat(p2, 2)
    non_pos = (p1 <= 0.0) | (p2_hh <= 0.0)
    cross_arb = (~non_pos) & (
        np.maximum(p1, p2_hh) * specs.round_trip_efficiency >= np.minimum(p1, p2_hh)
    )
    return np.flatnonzero(non_pos | cross_arb).astype(np.int64)


def _build_window_milp(
    p1: np.ndarray,
    p2: np.ndarray,
    specs: BatterySpecs,
    effective_capacity_mwh: float,
    initial_soc_mwh: float,
    binary_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, Bounds, LinearConstraint]:
    """Build sparse MILP inputs for a multi-market window of ``T = 2 * H`` half-hours.

    Flat decision vector ``x`` layout:
    1. ``m1_charge``    (T) -- Market 1 charging power (half-hourly, 0..2 MW)
    2. ``m1_discharge`` (T) -- Market 1 discharging power (half-hourly, 0..2 MW)
    3. ``m2_charge``    (H) -- Market 2 charging power (hourly, constant over :00 & :30)
    4. ``m2_discharge`` (H) -- Market 2 discharging power (hourly, constant over :00 & :30)
    5. ``soc``          (T) -- Battery State of Charge at end of each half-hour (0..cap)
    6. ``is_charging``  (K) -- Binary 0/1 switches on intervals needing exclusivity
    """
    n_hh = len(p1)
    n_hr = len(p2)
    n_bin = len(binary_indices)
    eta_c = specs.battery_charging_efficiency
    eta_d = specs.battery_discharging_efficiency
    max_chg = specs.max_charging_rate_mw
    max_dis = specs.max_discharging_rate_mw

    # Column offsets into flat vector x
    off_m1_c = 0
    off_m1_d = n_hh
    off_m2_c = 2 * n_hh
    off_m2_d = 2 * n_hh + n_hr
    off_soc = 2 * n_hh + 2 * n_hr
    off_bin = 3 * n_hh + 2 * n_hr
    n_vars = 3 * n_hh + 2 * n_hr + n_bin

    # Objective: minimize (-total_profit) across Market 1 (0.5h) and Market 2 (1.0h)
    obj = np.zeros(n_vars, dtype=np.float64)
    obj[off_m1_c : off_m1_c + n_hh] = p1 * _HALF_HOUR_DT
    obj[off_m1_d : off_m1_d + n_hh] = -p1 * eta_d * _HALF_HOUR_DT
    obj[off_m2_c : off_m2_c + n_hr] = p2 * _FULL_HOUR_DT
    obj[off_m2_d : off_m2_d + n_hr] = -p2 * eta_d * _FULL_HOUR_DT

    # Bounds on individual variables
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.empty(n_vars, dtype=np.float64)
    ub[off_m1_c : off_m1_c + n_hh] = max_chg
    ub[off_m1_d : off_m1_d + n_hh] = max_dis
    ub[off_m2_c : off_m2_c + n_hr] = max_chg
    ub[off_m2_d : off_m2_d + n_hr] = max_dis
    ub[off_soc : off_soc + n_hh] = effective_capacity_mwh
    if n_bin > 0:
        ub[off_bin : off_bin + n_bin] = 1.0
    bounds = Bounds(lb=lb, ub=ub)

    # Only the 0/1 switches are integer variables
    integrality = np.zeros(n_vars, dtype=np.int8)
    if n_bin > 0:
        integrality[off_bin : off_bin + n_bin] = 1

    t_idx = np.arange(n_hh, dtype=np.int64)
    h_idx = t_idx // 2  # hour index h for each half-hour t (0, 0, 1, 1, ...)

    # --- Rule 1: Shared battery energy tracking (T equality rows) ---
    # new_soc = prev_soc + eta_c * 0.5 * (m1_chg + m2_chg) - 0.5 * (m1_dis + m2_dis)
    soc_rows = np.concatenate([t_idx, t_idx[1:], t_idx, t_idx, t_idx, t_idx])
    soc_cols = np.concatenate(
        [
            off_soc + t_idx,  # +1 * soc[t]
            off_soc + t_idx[:-1],  # -1 * soc[t - 1]
            off_m1_c + t_idx,  # -(eta_c * 0.5) * m1_charge[t]
            off_m2_c + h_idx,  # -(eta_c * 0.5) * m2_charge[h]
            off_m1_d + t_idx,  # +0.5 * m1_discharge[t]
            off_m2_d + h_idx,  # +0.5 * m2_discharge[h]
        ]
    )
    soc_vals = np.concatenate(
        [
            np.ones(n_hh, dtype=np.float64),
            -np.ones(n_hh - 1, dtype=np.float64),
            np.full(n_hh, -eta_c * _HALF_HOUR_DT, dtype=np.float64),
            np.full(n_hh, -eta_c * _HALF_HOUR_DT, dtype=np.float64),
            np.full(n_hh, _HALF_HOUR_DT, dtype=np.float64),
            np.full(n_hh, _HALF_HOUR_DT, dtype=np.float64),
        ]
    )

    # --- Rule 2: Combined 2 MW power cap on every half-hour (2 * T rows) ---
    # m1_charge[t] + m2_charge[h] <= max_chg
    # m1_discharge[t] + m2_discharge[h] <= max_dis
    cap_c_rows = n_hh + t_idx
    cap_d_rows = 2 * n_hh + t_idx
    cap_rows = np.concatenate([cap_c_rows, cap_c_rows, cap_d_rows, cap_d_rows])
    cap_cols = np.concatenate(
        [
            off_m1_c + t_idx,
            off_m2_c + h_idx,
            off_m1_d + t_idx,
            off_m2_d + h_idx,
        ]
    )
    cap_vals = np.ones(4 * n_hh, dtype=np.float64)

    n_rows = 3 * n_hh + 2 * n_bin
    con_lb = np.zeros(n_rows, dtype=np.float64)
    con_ub = np.zeros(n_rows, dtype=np.float64)
    con_lb[0] = initial_soc_mwh
    con_ub[0] = initial_soc_mwh
    con_lb[n_hh:] = -np.inf
    con_ub[n_hh : 2 * n_hh] = max_chg
    con_ub[2 * n_hh : 3 * n_hh] = max_dis

    if n_bin > 0:
        # --- Rule 3: No simultaneous charge/discharge on targeted half-hours ---
        # m1_charge[t]    + m2_charge[h]    - max_chg * switch[k] <= 0
        # m1_discharge[t] + m2_discharge[h] + max_dis * switch[k] <= max_dis
        k_idx = np.arange(n_bin, dtype=np.int64)
        bin_h = binary_indices // 2
        z_cols = off_bin + k_idx
        bin_c_rows = 3 * n_hh + k_idx
        bin_d_rows = 3 * n_hh + n_bin + k_idx

        bin_rows = np.concatenate(
            [bin_c_rows, bin_c_rows, bin_c_rows, bin_d_rows, bin_d_rows, bin_d_rows]
        )
        bin_cols = np.concatenate(
            [
                off_m1_c + binary_indices,
                off_m2_c + bin_h,
                z_cols,
                off_m1_d + binary_indices,
                off_m2_d + bin_h,
                z_cols,
            ]
        )
        bin_vals = np.concatenate(
            [
                np.ones(n_bin, dtype=np.float64),
                np.ones(n_bin, dtype=np.float64),
                np.full(n_bin, -max_chg, dtype=np.float64),
                np.ones(n_bin, dtype=np.float64),
                np.ones(n_bin, dtype=np.float64),
                np.full(n_bin, max_dis, dtype=np.float64),
            ]
        )
        all_rows = np.concatenate([soc_rows, cap_rows, bin_rows])
        all_cols = np.concatenate([soc_cols, cap_cols, bin_cols])
        all_vals = np.concatenate([soc_vals, cap_vals, bin_vals])

        con_ub[3 * n_hh : 3 * n_hh + n_bin] = 0.0
        con_ub[3 * n_hh + n_bin :] = max_dis
    else:
        all_rows = np.concatenate([soc_rows, cap_rows])
        all_cols = np.concatenate([soc_cols, cap_cols])
        all_vals = np.concatenate([soc_vals, cap_vals])

    matrix = sparse.csc_matrix(
        (all_vals, (all_rows, all_cols)),
        shape=(n_rows, n_vars),
    )
    constraints = LinearConstraint(matrix, lb=con_lb, ub=con_ub)
    return obj, integrality, bounds, constraints


def _solve_window(
    p1: np.ndarray,
    p2: np.ndarray,
    specs: BatterySpecs,
    effective_capacity_mwh: float,
    initial_soc_mwh: float,
    mip_rel_gap: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve one rolling multi-market window with lazy binary-switch verification."""
    n_hh = len(p1)
    n_hr = len(p2)
    binary_indices = _initial_binary_indices(p1=p1, p2=p2, specs=specs)

    for _attempt in range(5):
        obj, integrality, bounds, constraints = _build_window_milp(
            p1=p1,
            p2=p2,
            specs=specs,
            effective_capacity_mwh=effective_capacity_mwh,
            initial_soc_mwh=initial_soc_mwh,
            binary_indices=binary_indices,
        )

        result = milp(
            c=obj,
            integrality=integrality,
            bounds=bounds,
            constraints=constraints,
            options={"mip_rel_gap": mip_rel_gap},
        )
        if not result.success or result.x is None:
            raise RuntimeError(
                f"Multi-market MILP failed (status={result.status}): {result.message}"
            )

        m1_c = result.x[0:n_hh]
        m1_d = result.x[n_hh : 2 * n_hh]
        m2_c_hr = result.x[2 * n_hh : 2 * n_hh + n_hr]
        m2_d_hr = result.x[2 * n_hh + n_hr : 2 * n_hh + 2 * n_hr]

        m1_c = np.where(np.abs(m1_c) < _ZERO_SNAP_TOL, 0.0, m1_c)
        m1_d = np.where(np.abs(m1_d) < _ZERO_SNAP_TOL, 0.0, m1_d)
        m2_c_hr = np.where(np.abs(m2_c_hr) < _ZERO_SNAP_TOL, 0.0, m2_c_hr)
        m2_d_hr = np.where(np.abs(m2_d_hr) < _ZERO_SNAP_TOL, 0.0, m2_d_hr)

        m2_c = np.repeat(m2_c_hr, 2)
        m2_d = np.repeat(m2_d_hr, 2)

        # Verify zero simultaneous charge/discharge across all half-hours; if any
        # hourly-commitment spillover occurred, add switches there and re-solve.
        simultaneous = np.flatnonzero((m1_c + m2_c > 1e-6) & (m1_d + m2_d > 1e-6))
        if len(simultaneous) == 0:
            return m1_c, m1_d, m2_c, m2_d
        binary_indices = np.union1d(binary_indices, simultaneous).astype(np.int64)

    raise RuntimeError("Could not eliminate simultaneous charge/discharge in window.")


def _rolling_commit_ranges(
    timestamps: pd.Series,
    window_days: int,
) -> list[tuple[int, int]]:
    """Partition half-hours into rolling commit chunks aligned to month boundaries.

    Each calendar month is split into slices of at most ``window_days`` days (always
    ending on full-hour boundaries) so MILP subproblems stay small and fast while
    usable battery capacity degrades smoothly across boundaries.
    """
    periods = pd.to_datetime(timestamps).dt.to_period("M")
    change_points = np.flatnonzero(periods.to_numpy()[1:] != periods.to_numpy()[:-1]) + 1
    boundaries = [0] + change_points.tolist() + [len(timestamps)]
    max_chunk_hh = window_days * 48

    ranges: list[tuple[int, int]] = []
    for m_start, m_end in zip(boundaries[:-1], boundaries[1:]):
        if (m_end - m_start) % 2 != 0:
            raise ValueError(
                f"Month slice [{m_start}, {m_end}) does not end on a full-hour boundary."
            )
        cur = int(m_start)
        while cur < int(m_end):
            nxt = min(int(m_end), cur + max_chunk_hh)
            ranges.append((cur, nxt))
            cur = nxt
    return ranges


def solve_multi_market(
    market_1_prices: pd.DataFrame,
    market_2_prices: pd.DataFrame,
    specs: BatterySpecs,
    initial_soc_mwh: float = 0.0,
    window_days: int = 3,
    overlap_days: int = 1,
    apply_degradation: bool = True,
    mip_rel_gap: float = 1e-4,
) -> pd.DataFrame:
    """Co-optimize Market 1 (half-hourly) and Market 2 (hourly) via rolling-horizon MILP.

    Solves rolling ``window_days``-day windows with an ``overlap_days`` lookahead buffer
    (24h+ lookahead = 12+ full battery fill-times) so boundaries avoid end-of-horizon
    distortion while keeping every MILP fast. Ending State of Charge and compound
    degraded usable storage capacity are handed off seamlessly between windows.
    """
    if window_days <= 0:
        raise ValueError("window_days must be positive.")
    if overlap_days < 0:
        raise ValueError("overlap_days must be non-negative.")
    if not (0.0 <= initial_soc_mwh <= specs.max_storage_volume_mwh):
        raise ValueError(
            f"initial_soc_mwh ({initial_soc_mwh}) must be within "
            f"[0, {specs.max_storage_volume_mwh}]."
        )

    m1_ts, p1, p2 = _validate_aligned_markets(market_1_prices, market_2_prices)
    total_hh = len(p1)
    overlap_hh = overlap_days * 48
    deg_frac = specs.degradation_fraction_per_cycle if apply_degradation else 0.0

    m1_charge = np.zeros(total_hh, dtype=np.float64)
    m1_discharge = np.zeros(total_hh, dtype=np.float64)
    m2_charge = np.zeros(total_hh, dtype=np.float64)
    m2_discharge = np.zeros(total_hh, dtype=np.float64)
    effective_capacity = np.zeros(total_hh, dtype=np.float64)
    soc_mwh = np.zeros(total_hh, dtype=np.float64)
    cumulative_cycles_arr = np.zeros(total_hh, dtype=np.float64)

    current_soc = float(initial_soc_mwh)
    cumulative_cycles = 0.0
    commit_ranges = _rolling_commit_ranges(m1_ts, window_days=window_days)

    for win_idx, (start, end) in enumerate(commit_ranges):
        cap_w = specs.max_storage_volume_mwh * ((1.0 - deg_frac) ** cumulative_cycles)
        if current_soc > cap_w + 1e-6:
            # Rare edge case if prior window ended 100% full right before capacity step-down
            cap_w = current_soc
        elif current_soc > cap_w:
            current_soc = cap_w

        solve_end = min(total_hh, end + overlap_hh)
        w_m1_c, w_m1_d, w_m2_c, w_m2_d = _solve_window(
            p1=p1[start:solve_end],
            p2=p2[start // 2 : solve_end // 2],
            specs=specs,
            effective_capacity_mwh=cap_w,
            initial_soc_mwh=current_soc,
            mip_rel_gap=mip_rel_gap,
        )

        keep = end - start
        c1 = w_m1_c[:keep]
        d1 = w_m1_d[:keep]
        c2 = w_m2_c[:keep]
        d2 = w_m2_d[:keep]

        m1_charge[start:end] = c1
        m1_discharge[start:end] = d1
        m2_charge[start:end] = c2
        m2_discharge[start:end] = d2
        effective_capacity[start:end] = cap_w

        # Reconstruct SoC directly from committed dispatch for exact machine consistency
        delta_soc = (
            specs.battery_charging_efficiency * (c1 + c2) - (d1 + d2)
        ) * _HALF_HOUR_DT
        win_soc = current_soc + np.cumsum(delta_soc)
        win_soc = np.where(np.abs(win_soc) < _ZERO_SNAP_TOL, 0.0, win_soc)
        win_soc = np.where(
            np.abs(win_soc - cap_w) < _ZERO_SNAP_TOL, cap_w, win_soc
        )
        soc_mwh[start:end] = win_soc
        current_soc = float(win_soc[-1])

        # Incremental equivalent full cycles relative to current usable storage volume
        step_cycles = ((d1 + d2) * _HALF_HOUR_DT) / cap_w
        win_cum_cycles = cumulative_cycles + np.cumsum(step_cycles)
        cumulative_cycles_arr[start:end] = win_cum_cycles
        cumulative_cycles = float(win_cum_cycles[-1])

        if (win_idx + 1) % 100 == 0 or win_idx == len(commit_ranges) - 1:
            logger.info(
                "Solved V2 window %d/%d (%s): capacity=%.4f MWh, cycles=%.1f",
                win_idx + 1,
                len(commit_ranges),
                m1_ts.iloc[start].strftime("%Y-%m-%d"),
                cap_w,
                cumulative_cycles,
            )

    p2_hh = np.repeat(p2, 2)
    total_charge = m1_charge + m2_charge
    total_discharge = m1_discharge + m2_discharge

    m1_profit = (
        p1
        * (specs.battery_discharging_efficiency * m1_discharge - m1_charge)
        * _HALF_HOUR_DT
    )
    m2_profit = (
        p2_hh
        * (specs.battery_discharging_efficiency * m2_discharge - m2_charge)
        * _HALF_HOUR_DT
    )
    interval_profit = m1_profit + m2_profit
    cumulative_profit = np.cumsum(interval_profit)

    return pd.DataFrame(
        {
            "timestamp": m1_ts,
            "market_1_price_gbp_per_mwh": p1,
            "market_2_price_gbp_per_mwh": p2_hh,
            "market_1_charge_mw": m1_charge,
            "market_1_discharge_mw": m1_discharge,
            "market_2_charge_mw": m2_charge,
            "market_2_discharge_mw": m2_discharge,
            "total_charge_mw": total_charge,
            "total_discharge_mw": total_discharge,
            "soc_mwh": soc_mwh,
            "effective_capacity_mwh": effective_capacity,
            "cumulative_cycles": cumulative_cycles_arr,
            "market_1_profit_gbp": m1_profit,
            "market_2_profit_gbp": m2_profit,
            "interval_profit_gbp": interval_profit,
            "cumulative_profit_gbp": cumulative_profit,
        }
    )


def validate_multi_market_schedule(
    schedule: pd.DataFrame,
    specs: BatterySpecs,
    initial_soc_mwh: float = 0.0,
    tol: float = 1e-6,
) -> None:
    """Independently verify every physical, hourly-commitment, and accounting rule."""
    required_cols = {
        "timestamp",
        "market_1_price_gbp_per_mwh",
        "market_2_price_gbp_per_mwh",
        "market_1_charge_mw",
        "market_1_discharge_mw",
        "market_2_charge_mw",
        "market_2_discharge_mw",
        "total_charge_mw",
        "total_discharge_mw",
        "soc_mwh",
        "effective_capacity_mwh",
        "cumulative_cycles",
        "market_1_profit_gbp",
        "market_2_profit_gbp",
        "interval_profit_gbp",
        "cumulative_profit_gbp",
    }
    missing = sorted(required_cols - set(schedule.columns))
    if missing:
        raise ValueError(f"Multi-market schedule is missing columns: {missing}")

    if len(schedule) % 2 != 0:
        raise ValueError("Multi-market schedule must contain an even number of half-hours.")

    c1 = schedule["market_1_charge_mw"].to_numpy(dtype=np.float64)
    d1 = schedule["market_1_discharge_mw"].to_numpy(dtype=np.float64)
    c2 = schedule["market_2_charge_mw"].to_numpy(dtype=np.float64)
    d2 = schedule["market_2_discharge_mw"].to_numpy(dtype=np.float64)
    tot_c = schedule["total_charge_mw"].to_numpy(dtype=np.float64)
    tot_d = schedule["total_discharge_mw"].to_numpy(dtype=np.float64)
    soc = schedule["soc_mwh"].to_numpy(dtype=np.float64)
    cap = schedule["effective_capacity_mwh"].to_numpy(dtype=np.float64)
    p1 = schedule["market_1_price_gbp_per_mwh"].to_numpy(dtype=np.float64)
    p2 = schedule["market_2_price_gbp_per_mwh"].to_numpy(dtype=np.float64)

    # Non-negativity per market
    for name, arr in (
        ("market_1_charge_mw", c1),
        ("market_1_discharge_mw", d1),
        ("market_2_charge_mw", c2),
        ("market_2_discharge_mw", d2),
    ):
        if (arr < -tol).any():
            raise ValueError(f"{name} contains negative values.")

    # Market 2 hourly commitment constancy (:00 and :30 must be identical)
    if np.max(np.abs(c2[0::2] - c2[1::2])) > tol:
        raise ValueError("market_2_charge_mw is not constant across 1-hour intervals.")
    if np.max(np.abs(d2[0::2] - d2[1::2])) > tol:
        raise ValueError("market_2_discharge_mw is not constant across 1-hour intervals.")

    # Combined power totals & caps
    if np.max(np.abs(tot_c - (c1 + c2))) > tol:
        raise ValueError("total_charge_mw does not equal market_1 + market_2 charge.")
    if np.max(np.abs(tot_d - (d1 + d2))) > tol:
        raise ValueError("total_discharge_mw does not equal market_1 + market_2 discharge.")

    if (tot_c > specs.max_charging_rate_mw + tol).any():
        raise ValueError("Combined charge_mw violates max_charging_rate_mw.")
    if (tot_d > specs.max_discharging_rate_mw + tol).any():
        raise ValueError("Combined discharge_mw violates max_discharging_rate_mw.")

    # Strict cross-market no-simultaneous-charge/discharge
    simultaneous = (tot_c > tol) & (tot_d > tol)
    if simultaneous.any():
        raise ValueError(
            f"Schedule has simultaneous charge & discharge in {int(simultaneous.sum())} "
            "half-hour(s)."
        )

    # Degraded storage capacity & SoC bounds
    if (cap <= 0).any() or (cap > specs.max_storage_volume_mwh + tol).any():
        raise ValueError("effective_capacity_mwh out of valid (0, max_storage_volume] bounds.")
    if (soc < -tol).any() or (soc > cap + tol).any():
        raise ValueError("soc_mwh violates [0, effective_capacity_mwh] bounds.")

    # Shared SoC energy balance
    prev_soc = np.empty_like(soc)
    prev_soc[0] = initial_soc_mwh
    prev_soc[1:] = soc[:-1]
    expected_soc = (
        prev_soc
        + (specs.battery_charging_efficiency * tot_c - tot_d) * _HALF_HOUR_DT
    )
    max_soc_err = float(np.max(np.abs(soc - expected_soc)))
    if max_soc_err > tol:
        raise ValueError(f"Shared SoC balance violated (max error: {max_soc_err:.3e} MWh).")

    # Profit accounting
    exp_m1_p = p1 * (specs.battery_discharging_efficiency * d1 - c1) * _HALF_HOUR_DT
    exp_m2_p = p2 * (specs.battery_discharging_efficiency * d2 - c2) * _HALF_HOUR_DT
    exp_int_p = exp_m1_p + exp_m2_p
    exp_cum_p = np.cumsum(exp_int_p)

    if float(np.max(np.abs(schedule["market_1_profit_gbp"].to_numpy() - exp_m1_p))) > tol:
        raise ValueError("market_1_profit_gbp mismatch.")
    if float(np.max(np.abs(schedule["market_2_profit_gbp"].to_numpy() - exp_m2_p))) > tol:
        raise ValueError("market_2_profit_gbp mismatch.")
    if float(np.max(np.abs(schedule["interval_profit_gbp"].to_numpy() - exp_int_p))) > tol:
        raise ValueError("interval_profit_gbp mismatch.")
    if float(np.max(np.abs(schedule["cumulative_profit_gbp"].to_numpy() - exp_cum_p))) > tol:
        raise ValueError("cumulative_profit_gbp mismatch.")

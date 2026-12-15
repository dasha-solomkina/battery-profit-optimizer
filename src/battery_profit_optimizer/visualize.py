"""Visualization utilities for battery dispatch schedules and cumulative profit."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
from matplotlib.axes import Axes

# Palette structured per market so V2 can add Market 2 series alongside Market 1
_MARKET_COLORS = {
    "market_1_charge": "#2563EB",  # Blue (-MW, buying / charging)
    "market_1_discharge": "#16A34A",  # Green (+MW, selling / discharging)
    "market_2_charge": "#7C3AED",  # Reserved for V2 Market 2
    "market_2_discharge": "#EA580C",  # Reserved for V2 Market 2
    "profit_line": "#111827",  # Near-black for cumulative profit line
}


def _select_zoom_window(
    schedule: pd.DataFrame,
    zoom_start: pd.Timestamp | None = None,
    zoom_days: int = 7,
) -> pd.DataFrame:
    """Return a slice of ``zoom_days`` days for the high-resolution detail panel.

    If ``zoom_start`` is omitted, selects the contiguous ``zoom_days`` calendar
    window with the highest realized profit so active trading cycles are clearly visible.
    """
    ts = pd.to_datetime(schedule["timestamp"])
    if zoom_start is not None:
        start = pd.Timestamp(zoom_start)
        end = start + pd.Timedelta(days=zoom_days)
        window = schedule[(ts >= start) & (ts < end)]
        if not window.empty:
            return window.reset_index(drop=True)

    daily_profit = (
        schedule.assign(_date=ts.dt.floor("D"))
        .groupby("_date")["interval_profit_gbp"]
        .sum()
    )
    if len(daily_profit) <= zoom_days:
        return schedule.reset_index(drop=True)

    rolling_profit = daily_profit.rolling(window=zoom_days).sum()
    best_end_date = pd.Timestamp(rolling_profit.idxmax())
    best_start_date = best_end_date - pd.Timedelta(days=zoom_days - 1)
    best_end_exclusive = best_end_date + pd.Timedelta(days=1)

    window = schedule[(ts >= best_start_date) & (ts < best_end_exclusive)]
    return window.reset_index(drop=True)


def _plot_dispatch_panel(
    ax: Axes,
    timestamps: pd.Series,
    charge_series: Sequence[tuple[str, pd.Series, str]],
    discharge_series: Sequence[tuple[str, pd.Series, str]],
    cumulative_profit: pd.Series,
    bar_width_days: float,
    panel_title: str,
    y_power_label: str,
) -> None:
    """Plot stacked market charge/discharge bars (-MW/+MW) with twinx profit line."""
    x_dates = mdates.date2num(pd.to_datetime(timestamps))

    charge_bottom = pd.Series(0.0, index=timestamps.index)
    for label, values, color in charge_series:
        neg_vals = -values.to_numpy(dtype=float)
        ax.bar(
            x_dates,
            neg_vals,
            bottom=charge_bottom.to_numpy(dtype=float),
            width=bar_width_days,
            color=color,
            alpha=0.85,
            label=label,
            align="edge",
            linewidth=0,
        )
        charge_bottom = charge_bottom + neg_vals

    discharge_bottom = pd.Series(0.0, index=timestamps.index)
    for label, values, color in discharge_series:
        pos_vals = values.to_numpy(dtype=float)
        ax.bar(
            x_dates,
            pos_vals,
            bottom=discharge_bottom.to_numpy(dtype=float),
            width=bar_width_days,
            color=color,
            alpha=0.85,
            label=label,
            align="edge",
            linewidth=0,
        )
        discharge_bottom = discharge_bottom + pos_vals

    ax.axhline(0.0, color="#6B7280", linewidth=0.9, zorder=2)
    y_min, y_max = ax.get_ylim()
    ax.set_ylim(y_min * 1.08, y_max * 1.25)
    ax.set_ylabel(y_power_label, fontsize=10, fontweight="bold")
    ax.set_title(panel_title, fontsize=11, fontweight="bold", loc="left", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.xaxis_date()

    # Secondary axis: accumulated profit (£)
    ax_profit = ax.twinx()
    ax_profit.plot(
        x_dates,
        cumulative_profit.to_numpy(dtype=float),
        color=_MARKET_COLORS["profit_line"],
        linewidth=1.8,
        label="Cumulative Profit (£)",
        zorder=4,
    )
    ax_profit.set_ylabel("Cumulative Profit (£)", fontsize=10, fontweight="bold")
    ax_profit.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda val, _pos: f"£{val:,.0f}")
    )

    # Combine legends from primary (bars) and secondary (profit line) axes
    handles_left, labels_left = ax.get_legend_handles_labels()
    handles_right, labels_right = ax_profit.get_legend_handles_labels()
    ax.legend(
        handles_left + handles_right,
        labels_left + labels_right,
        loc="upper left",
        frameon=True,
        facecolor="white",
        framealpha=0.9,
        fontsize=9,
        ncol=3,
    )


def plot_dispatch_schedule(
    schedule: pd.DataFrame,
    output_path: Path,
    title: str = "Battery Dispatch & Cumulative Profit — Market 1 (Half-Hourly)",
    zoom_start: pd.Timestamp | None = None,
    zoom_days: int = 7,
) -> Path:
    """Create and save a two-panel static PNG dispatch & profit visualization.

    - **Top panel:** Full-horizon overview with daily average charge (-MW) and
      discharge (+MW) bars plus cumulative profit (£) on the secondary Y-axis.
    - **Bottom panel:** High-resolution half-hourly dispatch bars over a
      ``zoom_days``-day window alongside cumulative profit (£).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = schedule.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Aggregate daily averages for readable full-horizon bar display
    daily = (
        df.set_index("timestamp")
        .resample("D")
        .agg(
            charge_mw=("charge_mw", "mean"),
            discharge_mw=("discharge_mw", "mean"),
            cumulative_profit_gbp=("cumulative_profit_gbp", "last"),
        )
        .dropna(subset=["cumulative_profit_gbp"])
        .reset_index()
    )

    zoom_df = _select_zoom_window(df, zoom_start=zoom_start, zoom_days=zoom_days)
    zoom_start_str = zoom_df["timestamp"].iloc[0].strftime("%Y-%m-%d")
    zoom_end_str = zoom_df["timestamp"].iloc[-1].strftime("%Y-%m-%d")

    fig, (ax_full, ax_zoom) = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(14, 9),
        constrained_layout=True,
    )
    fig.suptitle(title, fontsize=13, fontweight="bold")

    # Top panel: full horizon (daily average bars + cumulative profit)
    _plot_dispatch_panel(
        ax=ax_full,
        timestamps=daily["timestamp"],
        charge_series=[
            (
                "Market 1 Charge (-MW)",
                daily["charge_mw"],
                _MARKET_COLORS["market_1_charge"],
            )
        ],
        discharge_series=[
            (
                "Market 1 Discharge (+MW)",
                daily["discharge_mw"],
                _MARKET_COLORS["market_1_discharge"],
            )
        ],
        cumulative_profit=daily["cumulative_profit_gbp"],
        bar_width_days=0.9,
        panel_title="Full Horizon Overview (Daily Mean Power & Cumulative Profit)",
        y_power_label="Daily Mean Power (MW)",
    )
    ax_full.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax_full.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    # Bottom panel: 7-day half-hourly detail view
    step_days = 0.5 / 24.0
    if len(zoom_df) >= 2:
        delta_s = (
            zoom_df["timestamp"].iloc[1] - zoom_df["timestamp"].iloc[0]
        ).total_seconds()
        if delta_s > 0:
            step_days = delta_s / 86400.0

    _plot_dispatch_panel(
        ax=ax_zoom,
        timestamps=zoom_df["timestamp"],
        charge_series=[
            (
                "Market 1 Charge (-MW)",
                zoom_df["charge_mw"],
                _MARKET_COLORS["market_1_charge"],
            )
        ],
        discharge_series=[
            (
                "Market 1 Discharge (+MW)",
                zoom_df["discharge_mw"],
                _MARKET_COLORS["market_1_discharge"],
            )
        ],
        cumulative_profit=zoom_df["cumulative_profit_gbp"],
        bar_width_days=step_days * 0.9,
        panel_title=(
            f"{zoom_days}-Day Half-Hourly Detail "
            f"({zoom_start_str} to {zoom_end_str})"
        ),
        y_power_label="Interval Power (MW)",
    )
    ax_zoom.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax_zoom.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%Y"))

    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path

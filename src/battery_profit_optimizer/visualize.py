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

# Aurora Energy Research brand color palette (from auroraer.com CSS tokens)
AURORA_PALETTE = {
    # Primary brand & neutrals
    "primary_yellow": "#FFCC00",  # --color_primary
    "primary_tint": "#FFF9DF",  # --color_vanilla
    "charcoal": "#1D1D1D",  # --color_secondary
    "dark_gray": "#3C3C3B",  # --color_dark_gray
    "light_gray": "#6D6D6C",  # --color_light_gray
    "silver_gray": "#CECECE",  # --color_silver_gray
    "platinum_gray": "#E5E5E5",  # --color_platinum_gray
    "silver_bg": "#F7F7F7",  # --color_silver
    "white": "#FFFFFF",  # --color_white
    # Chart series accents (Aurora's signature Yellow + Teal + Charcoal identity)
    "market_1_charge": "#288184",  # --color_blue (Aurora Teal, buying / charging)
    "market_1_discharge": "#FFCC00",  # --color_primary (Aurora Yellow, selling)
    "market_1_discharge_line": "#E0AE00",  # Deeper gold for crisp yellow line on white
    "market_2_charge": "#3C3C3B",  # --color_dark_gray (Market 2 charging in V2)
    "market_2_discharge": "#EE791A",  # --color_orange (Market 2 discharging in V2)
    "medium_gray": "#9D9D9D",  # --color_medium_gray
    "teal_accent": "#288184",  # --color_blue
}


def _select_zoom_window(
    schedule: pd.DataFrame,
    zoom_start: pd.Timestamp | None = None,
    zoom_days: int = 3,
) -> pd.DataFrame:
    """Return a slice of ``zoom_days`` days for the high-resolution detail panel.

    If ``zoom_start`` is omitted, selects the contiguous ``zoom_days`` calendar
    window with the highest realized profit so active arbitrage cycles stand out.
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


def _select_trend_callout_indices(
    timestamps: pd.Series,
    include_year_ends: bool,
) -> list[int]:
    """Return positional indices on the trend line to annotate with markers & labels."""
    n = len(timestamps)
    if n == 0:
        return []
    if n == 1:
        return [0]

    indices = [0]
    if include_year_ends:
        ts = pd.to_datetime(timestamps)
        for pos in range(1, n - 1):
            # Mark each Jan 1 boundary (end of the previous calendar year)
            if ts.iloc[pos].month == 1 and ts.iloc[pos].day == 1:
                indices.append(pos)
    indices.append(n - 1)
    return sorted(set(indices))


def _annotate_points(
    ax: Axes,
    x_vals: Sequence[float],
    y_vals: Sequence[float],
    callout_indices: Sequence[int],
    label_prefix: str = "£",
    label_suffix: str = "",
) -> None:
    """Plot Aurora-yellow markers and crisp callout pills on selected line points."""
    n = len(y_vals)
    if n == 0 or not callout_indices:
        return

    marker_x = [x_vals[i] for i in callout_indices]
    marker_y = [y_vals[i] for i in callout_indices]
    ax.scatter(
        marker_x,
        marker_y,
        s=52,
        facecolor=AURORA_PALETTE["primary_yellow"],
        edgecolor=AURORA_PALETTE["charcoal"],
        linewidth=1.5,
        zorder=6,
    )

    for idx in callout_indices:
        x_val = x_vals[idx]
        y_val = y_vals[idx]
        label = f"{label_prefix}{y_val:,.0f}{label_suffix}"

        if idx == 0:
            xytext = (10, 12)
            ha = "left"
        elif idx == n - 1:
            xytext = (-10, 12)
            ha = "right"
        else:
            xytext = (0, 14)
            ha = "center"

        ax.annotate(
            label,
            xy=(x_val, y_val),
            xytext=xytext,
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=AURORA_PALETTE["charcoal"],
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": AURORA_PALETTE["primary_tint"],
                "edgecolor": AURORA_PALETTE["primary_yellow"],
                "linewidth": 1.2,
            },
            zorder=7,
        )


def _style_axes(
    ax: Axes,
    ax_right: Axes,
    panel_title: str,
    y_left_label: str,
    y_right_label: str,
    right_formatter: mticker.Formatter,
) -> None:
    """Apply consistent Aurora Energy Research typography, gridlines, and spines."""
    ax.set_facecolor(AURORA_PALETTE["white"])
    ax.set_ylabel(
        y_left_label,
        fontsize=10,
        fontweight="bold",
        color=AURORA_PALETTE["charcoal"],
    )
    ax.set_title(
        panel_title,
        fontsize=11,
        fontweight="bold",
        color=AURORA_PALETTE["charcoal"],
        loc="left",
        pad=10,
    )
    ax.grid(axis="y", linestyle="--", color=AURORA_PALETTE["silver_gray"], alpha=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=AURORA_PALETTE["dark_gray"], labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AURORA_PALETTE["silver_gray"])
    ax.spines["bottom"].set_color(AURORA_PALETTE["silver_gray"])
    ax.xaxis_date()

    ax_right.set_ylabel(
        y_right_label,
        fontsize=10,
        fontweight="bold",
        color=AURORA_PALETTE["charcoal"],
    )
    ax_right.tick_params(colors=AURORA_PALETTE["dark_gray"], labelsize=9)
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["left"].set_visible(False)
    ax_right.spines["bottom"].set_visible(False)
    ax_right.spines["right"].set_color(AURORA_PALETTE["silver_gray"])
    ax_right.yaxis.set_major_formatter(right_formatter)

    handles_left, labels_left = ax.get_legend_handles_labels()
    handles_right, labels_right = ax_right.get_legend_handles_labels()
    ax.legend(
        handles_left + handles_right,
        labels_left + labels_right,
        loc="upper left",
        frameon=True,
        facecolor=AURORA_PALETTE["white"],
        edgecolor=AURORA_PALETTE["platinum_gray"],
        framealpha=0.95,
        fontsize=9,
        ncol=len(handles_left) + len(handles_right),
    )


def _plot_macro_panel(
    ax: Axes,
    bar_timestamps: pd.Series,
    charge_series: Sequence[tuple[str, pd.Series, str]],
    discharge_series: Sequence[tuple[str, pd.Series, str]],
    profit_timestamps: pd.Series,
    cumulative_profit: pd.Series,
    bar_width_days: float,
    panel_title: str,
    y_power_label: str,
    include_year_ends: bool,
) -> None:
    """Plot stacked bidirectional bars (-MW/+MW) with cumulative profit (£) line."""
    x_bars = mdates.date2num(pd.to_datetime(bar_timestamps))
    x_profit = mdates.date2num(pd.to_datetime(profit_timestamps))

    charge_bottom = pd.Series(0.0, index=bar_timestamps.index)
    for label, values, color in charge_series:
        neg_vals = -values.to_numpy(dtype=float)
        ax.bar(
            x_bars,
            neg_vals,
            bottom=charge_bottom.to_numpy(dtype=float),
            width=bar_width_days,
            color=color,
            alpha=0.95,
            label=label,
            align="edge",
            linewidth=0,
        )
        charge_bottom = charge_bottom + neg_vals

    discharge_bottom = pd.Series(0.0, index=bar_timestamps.index)
    for label, values, color in discharge_series:
        pos_vals = values.to_numpy(dtype=float)
        ax.bar(
            x_bars,
            pos_vals,
            bottom=discharge_bottom.to_numpy(dtype=float),
            width=bar_width_days,
            color=color,
            alpha=0.95,
            label=label,
            align="edge",
            linewidth=0,
        )
        discharge_bottom = discharge_bottom + pos_vals

    ax.axhline(0.0, color=AURORA_PALETTE["dark_gray"], linewidth=0.9, zorder=2)
    y_min, y_max = ax.get_ylim()
    ax.set_ylim(y_min * 1.15, y_max * 1.32)

    ax_profit = ax.twinx()
    profit_vals = cumulative_profit.to_numpy(dtype=float)
    ax_profit.plot(
        x_profit,
        profit_vals,
        color=AURORA_PALETTE["charcoal"],
        linewidth=2.1,
        label="Cumulative Profit (£)",
        zorder=4,
    )
    p_min, p_max = ax_profit.get_ylim()
    p_span = max(p_max - p_min, 1.0)
    ax_profit.set_ylim(p_min - p_span * 0.06, p_max + p_span * 0.16)

    callout_indices = _select_trend_callout_indices(
        timestamps=profit_timestamps,
        include_year_ends=include_year_ends,
    )
    _annotate_points(
        ax=ax_profit,
        x_vals=x_profit,
        y_vals=profit_vals,
        callout_indices=callout_indices,
        label_prefix="£",
    )

    _style_axes(
        ax=ax,
        ax_right=ax_profit,
        panel_title=panel_title,
        y_left_label=y_power_label,
        y_right_label="Cumulative Profit (£)",
        right_formatter=mticker.FuncFormatter(lambda val, _pos: f"£{val:,.0f}"),
    )


def _plot_arbitrage_price_panel(
    ax: Axes,
    timestamps: pd.Series,
    charge_mw: pd.Series,
    discharge_mw: pd.Series,
    prices: pd.Series,
    panel_title: str,
    market_name: str = "Market 1",
) -> None:
    """Plot Market Price alongside Charge (Buy) and Discharge (Sell) price lines."""
    x_dates = mdates.date2num(pd.to_datetime(timestamps))
    price_vals = prices.to_numpy(dtype=float)
    chg_vals = charge_mw.to_numpy(dtype=float)
    dis_vals = discharge_mw.to_numpy(dtype=float)

    ax.set_facecolor(AURORA_PALETTE["white"])

    # Base wholesale market price line
    ax.plot(
        x_dates,
        price_vals,
        color=AURORA_PALETTE["medium_gray"],
        linewidth=1.3,
        alpha=0.75,
        label=f"{market_name} Price (£/MWh)",
        zorder=2,
    )

    # Charge (Buy) price line + markers along price valleys
    chg_mask = chg_vals > 1e-6
    if chg_mask.any():
        avg_buy = float((chg_vals[chg_mask] * price_vals[chg_mask]).sum()) / float(
            chg_vals[chg_mask].sum()
        )
        ax.plot(
            x_dates[chg_mask],
            price_vals[chg_mask],
            color=AURORA_PALETTE["market_1_charge"],
            linewidth=2.1,
            marker="o",
            markersize=4.5,
            markerfacecolor=AURORA_PALETTE["market_1_charge"],
            markeredgecolor=AURORA_PALETTE["white"],
            markeredgewidth=0.6,
            label=f"Charge / Buy Price (avg £{avg_buy:,.0f}/MWh)",
            zorder=4,
        )

    # Discharge (Sell) price line + markers along price peaks
    dis_mask = dis_vals > 1e-6
    if dis_mask.any():
        avg_sell = float((dis_vals[dis_mask] * price_vals[dis_mask]).sum()) / float(
            dis_vals[dis_mask].sum()
        )
        ax.plot(
            x_dates[dis_mask],
            price_vals[dis_mask],
            color=AURORA_PALETTE["market_1_discharge_line"],
            linewidth=2.3,
            marker="o",
            markersize=5.2,
            markerfacecolor=AURORA_PALETTE["market_1_discharge"],
            markeredgecolor=AURORA_PALETTE["charcoal"],
            markeredgewidth=0.9,
            label=f"Discharge / Sell Price (avg £{avg_sell:,.0f}/MWh)",
            zorder=5,
        )

    p_min, p_max = ax.get_ylim()
    p_span = max(p_max - p_min, 1.0)
    ax.set_ylim(min(0.0, p_min - p_span * 0.05), p_max + p_span * 0.18)

    # Highlight the peak wholesale price in the 3-day window
    peak_idx = int(prices.idxmax())
    _annotate_points(
        ax=ax,
        x_vals=x_dates,
        y_vals=price_vals,
        callout_indices=[peak_idx],
        label_prefix="Peak £",
        label_suffix="/MWh",
    )

    ax.set_ylabel(
        "Price (£/MWh)",
        fontsize=10,
        fontweight="bold",
        color=AURORA_PALETTE["charcoal"],
    )
    ax.set_title(
        panel_title,
        fontsize=11,
        fontweight="bold",
        color=AURORA_PALETTE["charcoal"],
        loc="left",
        pad=10,
    )
    ax.grid(axis="y", linestyle="--", color=AURORA_PALETTE["silver_gray"], alpha=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=AURORA_PALETTE["dark_gray"], labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AURORA_PALETTE["silver_gray"])
    ax.spines["bottom"].set_color(AURORA_PALETTE["silver_gray"])
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda val, _pos: f"£{val:,.0f}")
    )
    ax.xaxis_date()
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor=AURORA_PALETTE["white"],
        edgecolor=AURORA_PALETTE["platinum_gray"],
        framealpha=0.95,
        fontsize=9,
        ncol=3,
    )


def plot_dispatch_schedule(
    schedule: pd.DataFrame,
    output_path: Path,
    title: str | None = None,
    zoom_start: pd.Timestamp | None = None,
    zoom_days: int = 3,
    market_name: str = "Market 1",
) -> Path:
    """Create and save a two-panel static PNG dispatch & profit visualization.

    Styled with Aurora Energy Research's brand palette:
    - **Top panel (Macro):** Monthly average charge (-MW) and discharge (+MW)
      stacked bars across the full horizon + cumulative profit (£) trend line
      with start, year-end, and final callouts (falls back to daily bars for
      short schedules under 60 days).
    - **Bottom panel (Arbitrage Price Envelope):** 3-day (``zoom_days=3``)
      high-profit window plotting Market Price alongside executed Charge (Buy)
      and Discharge (Sell) price lines on a single £/MWh axis.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = schedule.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    horizon_days = (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).days

    if horizon_days >= 60:
        agg = (
            df.set_index("timestamp")
            .resample("MS")
            .agg(
                charge_mw=("charge_mw", "mean"),
                discharge_mw=("discharge_mw", "mean"),
                cumulative_profit_gbp=("cumulative_profit_gbp", "last"),
            )
            .dropna(subset=["cumulative_profit_gbp"])
            .reset_index()
        )
        # Anchor profit trend line at exact £0 on the first month start and end
        # each month at the next month start so year-end callouts land on Jan 1.
        last_end = agg["timestamp"].iloc[-1] + pd.DateOffset(months=1)
        profit_timestamps = pd.Series(
            list(agg["timestamp"]) + [last_end],
            dtype="datetime64[ns]",
        )
        profit_values = pd.Series(
            [0.0] + agg["cumulative_profit_gbp"].tolist(),
            dtype=float,
        )
        bar_width_days = 22.0
        macro_title = "Full Horizon Overview (Monthly Mean Power & Cumulative Profit)"
        macro_y_label = "Monthly Mean Power (MW)"
        include_year_ends = True
    else:
        agg = (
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
        last_end = agg["timestamp"].iloc[-1] + pd.Timedelta(days=1)
        profit_timestamps = pd.Series(
            list(agg["timestamp"]) + [last_end],
            dtype="datetime64[ns]",
        )
        profit_values = pd.Series(
            [0.0] + agg["cumulative_profit_gbp"].tolist(),
            dtype=float,
        )
        bar_width_days = 0.8
        macro_title = "Horizon Overview (Daily Mean Power & Cumulative Profit)"
        macro_y_label = "Daily Mean Power (MW)"
        include_year_ends = False

    zoom_df = _select_zoom_window(df, zoom_start=zoom_start, zoom_days=zoom_days)
    zoom_start_str = zoom_df["timestamp"].iloc[0].strftime("%d %b %Y")
    zoom_end_str = zoom_df["timestamp"].iloc[-1].strftime("%d %b %Y")

    fig, (ax_full, ax_zoom) = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(14, 9.2),
        constrained_layout=True,
        facecolor=AURORA_PALETTE["white"],
    )
    resolved_title = (
        title
        if title is not None
        else f"Battery Dispatch & Cumulative Profit — {market_name}"
    )
    fig.suptitle(
        resolved_title,
        fontsize=14,
        fontweight="bold",
        color=AURORA_PALETTE["charcoal"],
    )

    # Top panel: Monthly (or Daily for short slices) bidirectional bars + profit line
    _plot_macro_panel(
        ax=ax_full,
        bar_timestamps=agg["timestamp"],
        charge_series=[
            (
                f"{market_name} Charge (-MW)",
                agg["charge_mw"],
                AURORA_PALETTE["market_1_charge"],
            )
        ],
        discharge_series=[
            (
                f"{market_name} Discharge (+MW)",
                agg["discharge_mw"],
                AURORA_PALETTE["market_1_discharge"],
            )
        ],
        profit_timestamps=profit_timestamps,
        cumulative_profit=profit_values,
        bar_width_days=bar_width_days,
        panel_title=macro_title,
        y_power_label=macro_y_label,
        include_year_ends=include_year_ends,
    )
    ax_full.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax_full.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    # Bottom panel: 3-day arbitrage price envelope (Market vs. Buy vs. Sell prices)
    _plot_arbitrage_price_panel(
        ax=ax_zoom,
        timestamps=zoom_df["timestamp"],
        charge_mw=zoom_df["charge_mw"],
        discharge_mw=zoom_df["discharge_mw"],
        prices=zoom_df["price_gbp_per_mwh"],
        panel_title=(
            f"{zoom_days}-Day Arbitrage Price Spread "
            f"({zoom_start_str} – {zoom_end_str}): "
            "Charge vs. Discharge Execution Prices"
        ),
        market_name=market_name,
    )
    ax_zoom.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
    ax_zoom.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
        facecolor=AURORA_PALETTE["white"],
    )
    plt.close(fig)
    return output_path


def _plot_multi_market_price_panel(
    ax: Axes,
    zoom_df: pd.DataFrame,
    panel_title: str,
) -> None:
    """Plot Market 1 & Market 2 prices alongside executed Buy/Sell price envelopes."""
    x_dates = mdates.date2num(pd.to_datetime(zoom_df["timestamp"]))
    p1 = zoom_df["market_1_price_gbp_per_mwh"].to_numpy(dtype=float)
    p2 = zoom_df["market_2_price_gbp_per_mwh"].to_numpy(dtype=float)
    c1 = zoom_df["market_1_charge_mw"].to_numpy(dtype=float)
    c2 = zoom_df["market_2_charge_mw"].to_numpy(dtype=float)
    d1 = zoom_df["market_1_discharge_mw"].to_numpy(dtype=float)
    d2 = zoom_df["market_2_discharge_mw"].to_numpy(dtype=float)
    tot_c = c1 + c2
    tot_d = d1 + d2

    ax.set_facecolor(AURORA_PALETTE["white"])

    # Reference market price curves
    ax.plot(
        x_dates,
        p1,
        color=AURORA_PALETTE["medium_gray"],
        linewidth=1.2,
        alpha=0.75,
        label="Market 1 Price",
        zorder=2,
    )
    ax.plot(
        x_dates,
        p2,
        color=AURORA_PALETTE["light_gray"],
        linewidth=1.2,
        linestyle="--",
        alpha=0.8,
        label="Market 2 Price",
        zorder=2,
    )

    # Executed Charge (Buy) price envelope (power-weighted across M1 & M2)
    chg_mask = tot_c > 1e-6
    if chg_mask.any():
        buy_prices = (c1[chg_mask] * p1[chg_mask] + c2[chg_mask] * p2[chg_mask]) / (
            tot_c[chg_mask]
        )
        avg_buy = float((tot_c[chg_mask] * buy_prices).sum()) / float(
            tot_c[chg_mask].sum()
        )
        ax.plot(
            x_dates[chg_mask],
            buy_prices,
            color=AURORA_PALETTE["market_1_charge"],
            linewidth=2.0,
            label=f"Executed Buy Price (avg £{avg_buy:,.0f}/MWh)",
            zorder=4,
        )
        m1_dom = c1[chg_mask] >= c2[chg_mask]
        ax.scatter(
            x_dates[chg_mask][m1_dom],
            buy_prices[m1_dom],
            s=22,
            color=AURORA_PALETTE["market_1_charge"],
            edgecolor=AURORA_PALETTE["white"],
            linewidth=0.5,
            zorder=5,
        )
        if (~m1_dom).any():
            ax.scatter(
                x_dates[chg_mask][~m1_dom],
                buy_prices[~m1_dom],
                s=22,
                color=AURORA_PALETTE["market_2_charge"],
                edgecolor=AURORA_PALETTE["white"],
                linewidth=0.5,
                zorder=5,
            )

    # Executed Discharge (Sell) price envelope (power-weighted across M1 & M2)
    dis_mask = tot_d > 1e-6
    if dis_mask.any():
        sell_prices = (d1[dis_mask] * p1[dis_mask] + d2[dis_mask] * p2[dis_mask]) / (
            tot_d[dis_mask]
        )
        avg_sell = float((tot_d[dis_mask] * sell_prices).sum()) / float(
            tot_d[dis_mask].sum()
        )
        ax.plot(
            x_dates[dis_mask],
            sell_prices,
            color=AURORA_PALETTE["market_1_discharge_line"],
            linewidth=2.2,
            label=f"Executed Sell Price (avg £{avg_sell:,.0f}/MWh)",
            zorder=4,
        )
        m1_dom = d1[dis_mask] >= d2[dis_mask]
        ax.scatter(
            x_dates[dis_mask][m1_dom],
            sell_prices[m1_dom],
            s=28,
            color=AURORA_PALETTE["market_1_discharge"],
            edgecolor=AURORA_PALETTE["charcoal"],
            linewidth=0.8,
            zorder=6,
        )
        if (~m1_dom).any():
            ax.scatter(
                x_dates[dis_mask][~m1_dom],
                sell_prices[~m1_dom],
                s=28,
                color=AURORA_PALETTE["market_2_discharge"],
                edgecolor=AURORA_PALETTE["charcoal"],
                linewidth=0.8,
                zorder=6,
            )

    p_min, p_max = ax.get_ylim()
    p_span = max(p_max - p_min, 1.0)
    ax.set_ylim(min(0.0, p_min - p_span * 0.05), p_max + p_span * 0.20)

    # Peak price callout across both markets
    max_curve = pd.Series(p1).combine(pd.Series(p2), max)
    peak_idx = int(max_curve.idxmax())
    _annotate_points(
        ax=ax,
        x_vals=x_dates,
        y_vals=max_curve.to_numpy(dtype=float),
        callout_indices=[peak_idx],
        label_prefix="Peak £",
        label_suffix="/MWh",
    )

    ax.set_ylabel(
        "Price (£/MWh)",
        fontsize=10,
        fontweight="bold",
        color=AURORA_PALETTE["charcoal"],
    )
    ax.set_title(
        panel_title,
        fontsize=11,
        fontweight="bold",
        color=AURORA_PALETTE["charcoal"],
        loc="left",
        pad=10,
    )
    ax.grid(axis="y", linestyle="--", color=AURORA_PALETTE["silver_gray"], alpha=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=AURORA_PALETTE["dark_gray"], labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AURORA_PALETTE["silver_gray"])
    ax.spines["bottom"].set_color(AURORA_PALETTE["silver_gray"])
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda val, _pos: f"£{val:,.0f}")
    )
    ax.xaxis_date()
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor=AURORA_PALETTE["white"],
        edgecolor=AURORA_PALETTE["platinum_gray"],
        framealpha=0.95,
        fontsize=8.8,
        ncol=2,
    )


def plot_multi_market_dispatch(
    schedule: pd.DataFrame,
    output_path: Path,
    title: str = "Battery Dispatch & Cumulative Profit — V2 Co-Optimized (M1 + M2)",
    zoom_start: pd.Timestamp | None = None,
    zoom_days: int = 3,
) -> Path:
    """Create and save the V2 two-panel multi-market stacked dispatch PNG chart."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = schedule.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    horizon_days = (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).days

    if horizon_days >= 60:
        agg = (
            df.set_index("timestamp")
            .resample("MS")
            .agg(
                m1_charge=("market_1_charge_mw", "mean"),
                m2_charge=("market_2_charge_mw", "mean"),
                m1_discharge=("market_1_discharge_mw", "mean"),
                m2_discharge=("market_2_discharge_mw", "mean"),
                cumulative_profit_gbp=("cumulative_profit_gbp", "last"),
            )
            .dropna(subset=["cumulative_profit_gbp"])
            .reset_index()
        )
        last_end = agg["timestamp"].iloc[-1] + pd.DateOffset(months=1)
        profit_timestamps = pd.Series(
            list(agg["timestamp"]) + [last_end],
            dtype="datetime64[ns]",
        )
        profit_values = pd.Series(
            [0.0] + agg["cumulative_profit_gbp"].tolist(),
            dtype=float,
        )
        bar_width_days = 22.0
        macro_title = (
            "Full Horizon Overview (Monthly Stacked M1 + M2 Power & Cumulative Profit)"
        )
        macro_y_label = "Monthly Mean Power (MW)"
        include_year_ends = True
    else:
        agg = (
            df.set_index("timestamp")
            .resample("D")
            .agg(
                m1_charge=("market_1_charge_mw", "mean"),
                m2_charge=("market_2_charge_mw", "mean"),
                m1_discharge=("market_1_discharge_mw", "mean"),
                m2_discharge=("market_2_discharge_mw", "mean"),
                cumulative_profit_gbp=("cumulative_profit_gbp", "last"),
            )
            .dropna(subset=["cumulative_profit_gbp"])
            .reset_index()
        )
        last_end = agg["timestamp"].iloc[-1] + pd.Timedelta(days=1)
        profit_timestamps = pd.Series(
            list(agg["timestamp"]) + [last_end],
            dtype="datetime64[ns]",
        )
        profit_values = pd.Series(
            [0.0] + agg["cumulative_profit_gbp"].tolist(),
            dtype=float,
        )
        bar_width_days = 0.8
        macro_title = (
            "Horizon Overview (Daily Stacked M1 + M2 Power & Cumulative Profit)"
        )
        macro_y_label = "Daily Mean Power (MW)"
        include_year_ends = False

    zoom_df = _select_zoom_window(df, zoom_start=zoom_start, zoom_days=zoom_days)
    zoom_start_str = zoom_df["timestamp"].iloc[0].strftime("%d %b %Y")
    zoom_end_str = zoom_df["timestamp"].iloc[-1].strftime("%d %b %Y")

    fig, (ax_full, ax_zoom) = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(14, 9.4),
        constrained_layout=True,
        facecolor=AURORA_PALETTE["white"],
    )
    fig.suptitle(
        title,
        fontsize=14,
        fontweight="bold",
        color=AURORA_PALETTE["charcoal"],
    )

    _plot_macro_panel(
        ax=ax_full,
        bar_timestamps=agg["timestamp"],
        charge_series=[
            (
                "M1 Charge (-MW)",
                agg["m1_charge"],
                AURORA_PALETTE["market_1_charge"],
            ),
            (
                "M2 Charge (-MW)",
                agg["m2_charge"],
                AURORA_PALETTE["market_2_charge"],
            ),
        ],
        discharge_series=[
            (
                "M1 Discharge (+MW)",
                agg["m1_discharge"],
                AURORA_PALETTE["market_1_discharge"],
            ),
            (
                "M2 Discharge (+MW)",
                agg["m2_discharge"],
                AURORA_PALETTE["market_2_discharge"],
            ),
        ],
        profit_timestamps=profit_timestamps,
        cumulative_profit=profit_values,
        bar_width_days=bar_width_days,
        panel_title=macro_title,
        y_power_label=macro_y_label,
        include_year_ends=include_year_ends,
    )
    ax_full.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax_full.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    _plot_multi_market_price_panel(
        ax=ax_zoom,
        zoom_df=zoom_df,
        panel_title=(
            f"{zoom_days}-Day Co-Optimized Price Spread "
            f"({zoom_start_str} – {zoom_end_str}): "
            "Executed Buy vs. Sell Prices (M1 & M2)"
        ),
    )
    ax_zoom.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
    ax_zoom.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
        facecolor=AURORA_PALETTE["white"],
    )
    plt.close(fig)
    return output_path

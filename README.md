# Battery Profit Optimizer

Grid-scale battery dispatch optimizer for UK wholesale electricity markets, covering standalone single-market benchmarks (**V1**) and co-optimized multi-market trading with battery degradation and financial accounting (**V2**).

## Approach Summary

Battery dispatch over the 3-year historical wholesale dataset (`2018-01-01` to `2020-12-31`, `52,608` half-hourly Market 1 intervals aligned 2:1 with `26,304` hourly Market 2 intervals after transparently repairing 3 UK spring-forward DST duplicate hours) is formulated as a sparse Mixed-Integer Linear Program (MILP) solved with SciPy's HiGHS solver (`scipy.optimize.milp`), loading all battery specifications dynamically from `data/units.csv`. **V1** benchmarks each market independently under continuous power limits (`2 MW` charge / `2 MW` battery-side discharge), `4 MWh` storage, `95%` one-way efficiencies (`90.25%` round-trip), and binary exclusivity switches on non-positive-price intervals. **V2** co-optimizes both markets simultaneously via a rolling-horizon MILP (3-day commit windows with 1-day lookahead overlap) enforcing hourly Market 2 commitment constancy, combined `2 MW` instantaneous power limits, strict cross-market no-simultaneous-charge/discharge exclusivity, compound storage degradation (`0.001%/cycle`), 3-year fixed OPEX (`£15,000`), and the `5,000`-cycle replacement CAPEX check (`£500,000`), with every schedule verified by an independent physics and accounting validator before export.

## Project Structure

```text
battery-profit-optimizer/
├── data/
│   ├── units.csv                         # All 10 battery physical & economic parameters
│   ├── market_1_half_h.csv               # Market 1 half-hourly prices (£/MWh)
│   └── market_2_h.csv                    # Market 2 hourly prices (£/MWh)
├── outputs/
│   ├── v1_single_market/
│   │   ├── market_1/                     # V1 Market 1 CSV, PNG, MD summary
│   │   └── market_2/                     # V1 Market 2 CSV, PNG, MD summary
│   └── v2_multi_market/                  # V2 co-optimized CSV, PNG, MD summary
├── src/battery_profit_optimizer/
│   ├── models.py                         # BatterySpecs, DispatchSummary, MultiMarketSummary, FinancialSummary
│   ├── io.py                             # CSV loading, DST normalization, CSV & MD summary export
│   ├── solver.py                         # V1 single-market MILP & validator
│   ├── multi_market.py                   # V2 rolling-horizon multi-market MILP, degradation & validator
│   ├── financials.py                     # V2 OPEX, replacement CAPEX check & multi-market KPIs
│   └── visualize.py                      # Aurora-styled V1 & V2 stacked two-panel charts
├── tests/
│   ├── test_solver.py                    # V1 unit & integration tests
│   └── test_multi_market.py              # V2 co-optimization, degradation & financial tests
├── run.py                                # CLI entrypoint (--mode v1|v2|all)
└── pyproject.toml
```

## Setup & Reproduction

Requires Python `>=3.9`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run V2 co-optimization (default), V1 standalones, or all models:

```bash
python run.py --mode v2                  # V2 co-optimized Market 1 + Market 2
python run.py --mode v1 --market 1       # V1 Market 1 standalone
python run.py --mode v1 --market 2       # V1 Market 2 standalone
python run.py --mode all                 # Run V1 (M1 & M2) + V2
```

Run tests, linting, and type checks:

```bash
pytest -v
ruff check src tests run.py
mypy src tests run.py
```

## Results (`2018-01-01` to `2020-12-31`)

| Metric                             | V1: Market 1 Only                    | V1: Market 2 Only                    | V2: Co-Optimized (M1 + M2)                       |
| ---------------------------------- | ------------------------------------ | ------------------------------------ | ------------------------------------------------ |
| **Gross trading profit**           | `£152,324.12`                        | `£173,866.73`                        | `£207,371.59` (`+19.3%` vs. best single market)  |
| **Fixed OPEX (3 yrs)**             | *(V1 physics only)*                  | *(V1 physics only)*                  | `-£15,000.00`                                    |
| **Replacement CAPEX (>5k cycles)** | *(V1 physics only)*                  | *(V1 physics only)*                  | `£0.00` (not triggered)                          |
| **Net operating profit (V2)**      | —                                    | —                                    | `£192,371.59` *(excl. initial £500k CAPEX)*      |
| **Grid energy imported**           | `10,168.42 MWh`                      | `9,574.21 MWh`                       | `14,498.45 MWh` (`11,208.00` M1 / `3,290.45` M2) |
| **Battery energy discharged**      | `9,660.00 MWh`                       | `9,095.50 MWh`                       | `13,773.53 MWh` (`2,011.46` M1 / `11,762.07` M2) |
| **Grid energy exported**           | `9,177.00 MWh`                       | `8,640.73 MWh`                       | `13,084.85 MWh`                                  |
| **Equivalent full cycles**         | `2,415.00`                           | `2,273.88`                           | `3,503.87 / 5,000`                               |
| **Usable capacity (start → end)**  | `4.000 MWh` (fixed)                  | `4.000 MWh` (fixed)                  | `4.000 → 3.862 MWh` (`-3.44%`)                   |
| **Outputs folder**                 | `outputs/v1_single_market/market_1/` | `outputs/v1_single_market/market_2/` | `outputs/v2_multi_market/`                       |

*Notes:* `data/units.csv` *stores one-way retention efficiencies (*`0.95 = 1 - 0.05` *loss) and raw degradation (*`0.001` *=* `0.001%/cycle`*). Both V1 and V2 apply a* `2 MW` *battery-side discharge cap (*`1.9 MW` *max grid export); V2 assumes the battery is already installed at* `2018-01-01`*, subtracting 3 years of fixed OPEX and triggering* `£500,000` *replacement CAPEX only if cycles exceed* `5,000`*.*

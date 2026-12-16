# Battery profit optimizer

Grid-scale battery dispatch optimizer for wholesale electricity markets (V1).

## Approach Summary

Battery dispatch over the 3-year historical price series (`52,608` half-hourly intervals) is formulated as a sparse Mixed-Integer Linear Program (MILP) solved to global optimality using SciPy's HiGHS solver (`scipy.optimize.milp`). Continuous decision variables model charging power (`charge_mw`), battery-side discharging power (`discharge_mw`), and end-of-interval State of Charge (`soc_mwh`) subject to power caps, storage capacity limits, and separate charging/discharging efficiencies (`95%` each, `90.25%` round-trip). To prevent artificial profit from simultaneously charging and discharging during negative- or zero-price intervals via efficiency losses, binary exclusivity constraints are attached to all non-positive-price intervals (and all intervals if lossless), while positive-price intervals strictly satisfy exclusivity by round-trip efficiency loss. All battery specifications are loaded dynamically from `data/units.csv`, DST-mislabelled spring-forward duplicate timestamps in Market 1 are normalized transparently, and every solved schedule passes an independent physics and profit validator before exporting.

## Project Structure

```text
battery-profit-optimizer/
├── data/
│   ├── units.csv               # Battery physical & economic parameters
│   ├── market_1_half_h.csv     # Market 1 half-hourly prices (£/MWh)
│   └── market_2_h.csv          # Market 2 hourly prices (£/MWh, reserved for V2)
├── outputs/
│   ├── market_1/               # Market 1 standalone schedule, chart & summary
│   └── market_2/               # Market 2 standalone schedule, chart & summary
├── src/battery_profit_optimizer/
│   ├── models.py               # BatterySpecs & DispatchSummary dataclasses
│   ├── io.py                   # CSV loading, validation, DST normalization & export
│   ├── solver.py               # MILP solver, physics validator & summary metrics
│   └── visualize.py            # Two-panel matplotlib chart (V2 multi-market ready)
├── tests/
│   └── test_solver.py          # Unit & integration tests
├── run.py                      # End-to-end CLI entrypoint
└── pyproject.toml
```

## Setup & Reproduction

Requires Python `>=3.9`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run standalone V1 optimization (Market 1, Market 2, or both):

```bash
python run.py --market 1
python run.py --market 2
python run.py --market all
```

Run tests, linting, and type checks:

```bash
pytest -v
ruff check src tests run.py
mypy src tests run.py
```

## V1 Standalone Results (`2018-01-01` to `2020-12-31`)

| Metric                        | Market 1 (Half-Hourly) | Market 2 (Hourly)   |
| ----------------------------- | ---------------------- | ------------------- |
| **Intervals solved**          | `52,608`               | `26,304`            |
| **Total profit (gross)**      | `£152,324.12`          | `£173,866.73`       |
| **Grid energy imported**      | `10,168.42 MWh`        | `9,574.21 MWh`      |
| **Battery energy discharged** | `9,660.00 MWh`         | `9,095.50 MWh`      |
| **Grid energy exported**      | `9,177.00 MWh`         | `8,640.73 MWh`      |
| **Equivalent full cycles**    | `2,415.00`             | `2,273.88`          |
| **Outputs folder**            | `outputs/market_1/`    | `outputs/market_2/` |

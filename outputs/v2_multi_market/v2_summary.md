# Executive Summary — Battery Profit Optimizer (V2: Market 1 + Market 2)

**Period:** 2018-01-01 00:00 to 2020-12-31 23:30 (52,608 half-hourly intervals)

## Financial Performance

| Metric | Value |
|---|---|
| **Gross trading profit (combined)** | **£207,371.59** |
| — Market 1 (half-hourly) net cash flow | -£296,293.79 |
| — Market 2 (hourly) net cash flow | £503,665.37 |
| Fixed operational costs (3 yrs × £5,000/yr) | -£15,000.00 |
| Replacement CAPEX (> 5,000 cycles) | £0.00 (not triggered: 3,503.9 / 5,000 cycles) |
| **Net operating profit (after OPEX; initial £500,000 CAPEX excluded)** | **£192,371.59** |

## Operational & Lifecycle Metrics

| Metric | Value |
|---|---|
| Grid energy imported (Total / M1 / M2) | 14,498.45 MWh (11,208.00 / 3,290.45) |
| Battery energy discharged (Total / M1 / M2) | 13,773.53 MWh (2,011.46 / 11,762.07) |
| Grid energy exported | 13,084.85 MWh |
| Equivalent full cycles | 3,503.87 / 5,000 |
| Usable storage capacity (start -> end) | 4.000 MWh -> 3.862 MWh (-3.44%) |
| Active intervals (charge / discharge / idle) | 16,782 / 15,186 / 20,640 |

## V1 vs. V2 Co-Optimization Benchmark (Gross Trading Profit)

| Strategy | Gross Profit (£) |
|---|---|
| V1 — Market 1 standalone (half-hourly) | £152,324.12 |
| V1 — Market 2 standalone (hourly) | £173,866.73 |
| **V2 — Co-optimized (Market 1 + Market 2)** | **£207,371.59** |
| **Co-optimization uplift vs. best single market** | **+£33,504.85 (+19.3%)** |

## Modeling Parameters & Rules Applied (V2)

- Combined power caps: 2 MW charge / 2 MW battery-side discharge across both markets
- Efficiencies: 95% charge / 95% discharge (round-trip: 90.25%)
- Storage degradation: 0.001% per full cycle (compound, updated across rolling 3-day windows with 1-day lookahead)
- Asset limits: 10 years / 5,000 cycles; replacement CAPEX = £500,000 if exceeded

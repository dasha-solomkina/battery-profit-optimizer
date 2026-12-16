# Executive Summary — Battery Profit Optimizer (V1 — Market 1 (Half-Hourly))

**Period:** 2018-01-01 00:00 to 2020-12-31 23:30 (52,608 intervals)

## Headline Performance

| Metric | Value |
|---|---|
| **Total profit (gross trading)** | **£152,324.12** |
| Grid energy imported | 10,168.42 MWh |
| Battery energy discharged | 9,660.00 MWh |
| Grid energy exported | 9,177.00 MWh |
| Equivalent full cycles | 2,415.00 |
| Active intervals (charge / discharge / idle) | 11,859 / 9,787 / 30,962 |

## Battery Parameters Applied (V1 Physics)

- Max charging / discharging rate: 2 MW / 2 MW (battery-side discharge cap)
- Storage capacity: 4 MWh
- Charging / discharging efficiency: 95% / 95% (round-trip: 90.25%)

> **Note:** V1 reports standalone gross wholesale trading profit only. Multi-market co-optimization, degradation, fixed OPEX, and cycle-based replacement CAPEX checks are evaluated in V2 (`outputs/v2_multi_market/`).

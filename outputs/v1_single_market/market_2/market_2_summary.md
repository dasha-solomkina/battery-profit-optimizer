# Executive Summary — Battery Profit Optimizer (V1 — Market 2 (Hourly))

**Period:** 2018-01-01 00:00 to 2020-12-31 23:00 (26,304 intervals)

## Headline Performance

| Metric | Value |
|---|---|
| **Total profit (gross trading)** | **£173,866.73** |
| Grid energy imported | 9,574.21 MWh |
| Battery energy discharged | 9,095.50 MWh |
| Grid energy exported | 8,640.73 MWh |
| Equivalent full cycles | 2,273.88 |
| Active intervals (charge / discharge / idle) | 6,424 / 4,602 / 15,278 |

## Battery Parameters Applied (V1 Physics)

- Max charging / discharging rate: 2 MW / 2 MW (battery-side discharge cap)
- Storage capacity: 4 MWh
- Charging / discharging efficiency: 95% / 95% (round-trip: 90.25%)

> **Note:** V1 reports standalone gross wholesale trading profit only. Multi-market co-optimization, degradation, fixed OPEX, and cycle-based replacement CAPEX checks are evaluated in V2 (`outputs/v2_multi_market/`).

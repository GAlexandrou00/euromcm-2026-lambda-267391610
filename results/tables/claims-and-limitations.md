# What we find and how we interpret it

- **Model and effort.** We compare complete strategies in `policy_summary.csv` and `paired_summary.csv`. We find gains over Fixed Bravo, with higher resource use than Fixed Alfa or Mixture. We do not isolate the separate contributions of selection, checking and effort.
- **Location and waiting.** We use `allocation.csv` and `waiting.csv` to compare cleaner-site choices with later processing. We include their effects on subsequent model choices and second attempts.
- **When waiting helps.** We obtain identical Immediate and Flexible results with equal carbon intensity. We use the all-urgent control to remove long deferrals while retaining location choices.
- **Changed conditions.** We report harder tasks, poor information, forecast error and burst demand in `daily_metrics.csv` and `routed_checker_errors.csv`. We use one seed for each stress case, so we treat these as illustrations rather than broad robustness estimates.
- **Task categories.** We report service, coverage and response time by category in `task_summary.csv`. We construct task categories, not demographic groups, and assume different model capabilities across them.
- **Demand growth.** We calculate fixed-average break-even thresholds in `rebound.csv`. We also flag changes in overall service, category service and response time. We compare different populations in `demand_growth.csv` to show how lower per-request emissions can coexist with higher total emissions; we do not estimate a real demand response.
- **Additional overhead.** We convert emissions savings to an additional-energy allowance at Site X's assumed intensity of 100 gCO2/kWh. We do not measure production routing energy or use Python runtime as response time or electricity consumption.

We favour a conditional pilot beginning with cleaner-site routing. We would allow long waits only where the service accepts them. We do not claim measured savings for a commercial model or public agency.

Before deployment, we would need representative task labels, affordable before-answer features, measured model-error correlations and effort gains, reliable predictors and checking scores, hardware time and electricity measurements, capacity and deadline information, communication delays, carbon forecasts and demand monitoring. We would also need to define whether grid factors represent average or marginal emissions.

We count active electricity only, excluding idle servers, cooling, communication, hardware manufacture and offline preparation/training. We assume conditionally independent outcomes, an inexpensive informative checker, known durations and an expected benefit from additional effort. We have not validated those assumptions empirically.

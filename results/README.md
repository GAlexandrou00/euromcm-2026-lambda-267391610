# Our results

We generate these results from our hypothetical simulation. We keep detailed logs in `runs/` and exclude them from Git. We include the compact outputs in `tables/` and `figures/` so you can build the report without rerunning the study.

## Where we save outputs

- We save fitted coefficients, historical data splits and validation results in `runs/final/pre-answer/` and `runs/final/checker/`.
- We save our 30 baseline runs in `runs/final/main/`, using seeds 20261016–20261020.
- We save sixteen control/stress runs in `runs/final/stress/`, using seed 20261016. We treat these as illustrations of particular conditions.
- When we regenerate all 46 runs together, we save them in `runs/final/study/`. We do not combine this with duplicate copies of the original main/stress runs.

We save requests, potential outcomes, site conditions, source copies, settings and fitted models for each collection. We record decisions, attempts, response checks, server bookings and final outcomes. We also save file hashes, package versions and runtime. We keep shorter decision logs for final runs than development runs, while using the same selection rule.

## How we use the files

We use `python scripts/audit.py COLLECTION` to check saved files, costs, schedules, outcomes and the equal-carbon control. We use `python scripts/analyse.py COLLECTION...` to summarise strategies, tasks, allocation, waiting, checking errors and demand growth. We create report figures and table fragments with `python scripts/make_report.py`. We give the full commands in the root README.

We record source collections and numerical-file hashes in `tables/analysis-manifest.json`. We record figure, table and source-diagnostic hashes in `tables/presentation-manifest.json`. When we change the simulation, we regenerate the affected results and presentation files. We do not repeat experiments when changing report wording.

We include five figures and ten generated table fragments: nine aggregate tables and one recorded-request example. We record our reproduction work in `tables/final-audit.md`.

We select the recorded example using the rule in `presentation-manifest.json`, without filtering for a favourable outcome. We retain the source hashes so you can trace the example to its simulation records.

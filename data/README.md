# Data and simulation records

We simulate all data using the settings in [config.json](../config.json). We run 30 baseline runs and sixteen control/stress runs. We did not collect real model responses, agency requests or hardware energy measurements.

We save detailed inputs and logs under `results/runs/`, which is excluded from Git. The code and settings regenerate them. The optional `--generate-data` command creates inputs under `data/processed/generated/`.

## What the router can see

| Information | Owner | Runtime policy access |
|---|---|---|
| Arrived public request | Generator/simulator | Current request only |
| Hidden difficulty, true probabilities and all candidate labels | Synthetic world; historical training/offline evaluation | None |
| Potential response-check scores | Simulator | Only selected action's score, after executed response and paid check completion |
| Action costs, site capacity/eligibility and communication | Public profile projection | Yes |
| Issued carbon forecasts and current observations | Observation layer | Values available by decision time only |
| Known committed intervals, including future starts | Server calendars | Yes |
| Completed attempts/checks and remaining budget | Request progress | This request's evidence only |
| Future arrivals/outages and future actual carbon | Environment/event queue | None |

We save hidden outcomes so we can audit the results. “Hidden” describes the runtime information contract, not a privacy restriction on artificial data. `PolicyView` is a programming contract, not a security sandbox: the simulator must still project the correct observation sources.

## Units and identifiers

We measure all `_s` values in continuous seconds since simulated midnight. `deadline_s` is absolute and never resets after recovery. Work is normalised, size/difficulty/probabilities are dimensionless, power is W, energy is kWh and emissions are gCO2. Grid factors are gCO2/kWh. Report tables sometimes convert g to mg explicitly. Missing values are JSON null/CSV blank; zero emissions are valid values.

We use request IDs to identify records within a bank; reservation, attempt and operation IDs identify events within a replay. Join across runs using scenario, policy and seed as well. Server IDs are zero-based. Model identity A/B and site identity A/B/C are different concepts.

## Requests and hidden outcomes

| Record | Fields |
|---|---|
| `PublicRequest` | `request_id`, `task_type`, `arrival_time_s`, `size`, `observed_difficulty`, `urgent`, `deadline_s` |
| `HiddenOutcome` | `action_id`, `true_success_probability`, `acceptable`, `checking_score` |
| `HiddenRequestTruth` | `request_id`, `true_difficulty`, `outcomes` (exactly one per action) |

We use three categories: routine, reasoning and open_ended. Actions in stable order are A_standard, A_additional, B_standard and B_additional. The response score is noisy evidence, not automatically a calibrated probability. True labels never accompany a score into the live checker.

We use `generate_history(config, seed=None)` to return separate public/hidden tuples; `history_split(config)` provides disjoint whole-request fit/validation IDs. `generate_day(config, scenario, seed)` returns public requests, hidden truth and simulator-owned `DayEnvironment`.

We generate 5,000 historical requests with uniform timestamps in the service window. Evaluation samples a Poisson count with mean 5,000 and sorted uniform timestamps during 08:00–16:00. Development instead has 100 history requests and expected 20 arrivals. Final fit/validation sizes are 4,000/1,000; development uses 80/20. Different root seeds separate history (20261015), split (20261014) and evaluation (20261016–20261020).

We define the outcome equation, task/action strengths, effort gain, size/deadline distributions and score distributions in config.json. Candidate draws are independent conditional on task category and hidden difficulty. That assumption, cheap informative checking and assumed additional-effort benefit are limitations, not measured properties.

We use independent PCG64 SeedSequence streams with a root seed and these stream IDs: arrivals 0, task 1, hidden difficulty 2, difficulty noise 3, size 4, urgency 5, outcome uniforms 6, checking scores 7 and mixture choices 8. Burst population uses an additional configured key 9. All policies in a scenario/seed share the same bank, including unused outcomes and one fixed-mixture choice per request.

| Scenario | Preserved | Changed |
|---|---|---|
| Equal carbon, carbon error | Exact baseline requests, outcomes, scores and mixture choices | Environment only |
| All urgent | Task, size, difficulty, outcomes/scores and mixture choices | Urgency/deadlines |
| Harder requests | Arrival/task/size/urgency and underlying separate outcome-uniform stream | Difficulty, observation and resulting outcomes/scores |
| Poor information | True difficulty, probabilities/labels, arrival/task/size/urgency | Difficulty noise and checking scores |
| Burst | Every ordinary request/outcome/mixture choice | Separate added population during 12:00–12:15 |

We sample carbon intensity at the start of each 900-second interval and hold it constant within that interval. The carbon-error case moves actual B's minimum to 14:00 but leaves future forecast minimum at noon. Current actual bins become observations when reached. Source inputs, splits, versions and hashes are saved by `scripts/run.py --generate-data`; that mode performs no fitting or routing.

## Model, site and routing inputs

| Record | Fields |
|---|---|
| `ActionProfile` | `action_id`, `model_id`, `effort`, `work_per_size`, `seconds_per_size`, `active_power_watts` |
| `ControlProfile` | `duration_s`, `active_power_watts`, `work_units` |
| `SiteProfile` | `site_id`, `server_count`, `communication_round_trip_s`, `eligible_actions` |
| `PolicyLimits` | `quality_floor`, `check_threshold`, `max_attempts`, `max_work_units`, `max_lookahead_s`, `carbon_bin_s`, `control_site_id`, `router`, `checker` |
| `SiteAvailability` | `site_id`, `accepting_new_starts`, `observed_at_s` |
| `CarbonForecastBin` | `site_id`, `start_s`, `end_s`, `intensity_gco2_per_kwh`, `issued_at_s` |
| `CarbonObservation` | `site_id`, `start_s`, `end_s`, `intensity_gco2_per_kwh`, `observed_at_s` |
| `SuccessPrediction` | `action_id`, `probability` |

We use `public_profiles_from_config` to select only the public fields, excluding the full configuration, generator coefficients, seeds and actual-carbon curves. Simulator-only `ActualCarbonBin` is a distinct type. A future forecast is permitted if already issued; an actual observation must concern the current bin and be known by now.

We store the available routing information in a fixed `PolicyView`, which contains `request`, `now_s`, `progress`, `limits`, `actions`, `sites`, `availability`, `reservations`, `forecasts`, `current_carbon` and cached numerical `predictions`. Its derived `remaining_work_units` excludes spent and earmarked work. Collections become immutable tuples. The view has no hidden bank, estimator callback, full configuration or future-event queue. Fixed policies can have empty predictions; adaptive selection requires exactly one per allowed action.

We reject future requests/observations, unissued forecasts, unknown commitments, premature/cross-request evidence, checks for unexecuted actions, repeated actions and overspent budgets. Already known future commitments remain legitimate evidence.

## Execution and final outcomes

| Record | Fields |
|---|---|
| `Reservation` | `reservation_id`, `request_id`, `action_id`, `site_id`, `server_id`, `created_at_s`, `start_s`, `end_s` |
| `AttemptRecord` | `attempt_id`, `request_id`, `attempt_number`, `action_id`, `site_id`, `server_id`, `reservation_id`, `inference_start_s`, `inference_end_s`, `response_ready_s`, `active_power_watts`, `work_units`, `energy_kwh`, `emissions_gco2` |
| `ControlOperation` | `operation_id`, `request_id`, `kind`, `site_id`, `start_s`, `end_s`, `active_power_watts`, `work_units`, `energy_kwh`, `emissions_gco2`, optional `attempt_id` |
| `CheckObservation` | `request_id`, `attempt_id`, `action_id`, `completed_at_s`, `score`, `estimated_acceptance`, `passed` |
| `RequestProgress` | `request_id`, `spent_work_units`, `earmarked_work_units`, `completed_attempts`, `checks`, `pending_reservation_id`, `predicted_quality_unmet` |
| `RequestOutcome` | `request_id`, `resolved_at_s`, `status`, `final_attempt_id`, `returned_at_s`, `predicted_quality_unmet`, `reason` |

We reserve inference servers over half-open `[start,end)` intervals only. Communication and control time are outside server occupancy. An attempt record represents inference plus inward communication before its check. A failed search can have no attempt ID. Cancellation IDs remain logged so old start events cannot execute.

We use the statuses accepted (passing estimated check), flagged (returned with unresolved uncertainty), unchecked (fixed policy) and unserved (no return). Unserved has no final attempt or return time but can incur searches. Returned time equals final resolution, potentially later than the response's `response_ready_s`. Accepted status does not establish correctness.

We distinguish `spend_work`, `earmark_work` and `release_earmarked_work`. Remaining work is budget minus spent minus earmarked. Inference/check work is earmarked on commitment and charged on execution. Cancellation never refunds dispatch or already executed work. `routing_permitted` guards impossible time/work searches; permitted unsuccessful searches retain costs. The 1e-12 work tolerance is numerical roundoff, not additional capacity.

## Resource arithmetic and calendars

We use `action_resources` and `control_resources` to calculate `ResourceDemand(work_units,duration_s,active_power_watts)` with joule/kWh properties. `ResourceUsage` adds energy and emissions. `actual_resource_usage` uses actual bins; `forecast_resource_usage` uses permitted forecasts/current observations. Control wrappers price the configured control site. Candidate arithmetic is not execution charging.

We calculate joules as power × seconds for constant power; kWh = joules / 3,600,000. Carbon sums power × overlap seconds × bin factor / 3,600,000 across the whole operation. Missing/overlapping coverage, negative/nonfinite values, reversed time, future actual records and unissued forecasts are rejected. Current observations override their bin only. The active boundary excludes idle, cooling, network and embodied hardware; preparation/training is separate.

We record timing in `AttemptTiming`, with the fields `earliest_inference_start_s`, `inference_start_s`, `inference_end_s`, `response_ready_s`, `final_completion_s`, `waiting_s`, `end_to_end_s`. Earliest start is dispatch completion plus outward communication. Optional checking follows inward communication. All elapsed time starts at the original request arrival.

We create one `ServerCalendar` per physical server with `make_server_calendars`. `find_gap` binary-searches past old intervals and scans conflicts for the earliest full free interval. `earliest_site_placement(...,dispatch_completed_s,availability,checker=None,not_before_s=None)` searches all servers at one site, respecting current availability/eligibility and the full forward deadline. `not_before_s` supports future boundary anchors. `commit_reservation`/`commit_placement` reject overlaps/duplicate IDs atomically. Known reservations are binding immediately; same-time subsequent decisions must respect them.

## Frozen estimators

We fit four L2 logistic regressions with `fit_pre_answer` using the public features `(observed_difficulty,size,task_reasoning,task_open_ended)`. `FeatureScaling` saves fitting-only means and population SDs; zero SD uses one after centring. `PreAnswerEstimators` contains scaling, ordered `FittedSuccessModel` coefficients/intercepts/iterations, fit/validation IDs and schema version. JSON restoration needs no pickle. `predict_success(request,action,estimators)` returns a scalar, with no generated response required.

We fit the response checker with `fit_response_quality` using 17 features: the four public features, three action indicators, nine action×(difficulty/reasoning/open) interactions and clipped-score logit. `ResponseQualityEstimator` has its own fitting-only scaler, coefficients/intercept, epsilon, split IDs, iterations and schema. `estimate_response_quality` receives only the executed action's revealed score and permitted public features. Both fits use the root-config settings; missing classes/nonconvergence are explicit failures. Evaluation requests never train either fit, and no online update occurs.

We fit the predictors with `scripts/run.py --profile final --fit-pre-answer` and `--fit-checker`. Their ignored collections save frozen JSON, exact history/split, held-out predictions, Brier/ten-bin calibration, checker errors, settings/iterations/package versions and hashes. Empty calibration bins stay missing. False acceptance divides by unacceptable outcomes; false rejection by acceptable outcomes; bad among passed uses passed outcomes. Historical all-candidate diagnostics differ from routed-response diagnostics saved later by scripts/analyse.py.

## Candidate decisions and adaptive execution

We call `choose_initial_action(view,calendars,placement_mode=...)` after the routing calculation and record the result in `InitialRoutingDecision`. `AdaptiveCandidate` contains placement, predicted success, forecast inference/checking usages, required work and incremental emissions. `ActionNomination` contains action/prediction/required work, site alternatives, nominee, exclusion reason and evaluated candidate count. Decision fields are request/time/floor/remaining work, nominations, selection, chosen and sticky unmet-quality flag.

For Immediate, we keep the earliest checked completion for each model/effort choice. Site-earliest-carbon compares each site's earliest interval; flexible adds deduplicated earliest gaps after future 900-second boundaries, within the original deadline/two-hour horizon. Qualified nominees minimise forecast inference plus check emissions; numerical costs within 1e-10 gCO2 of the minimum tie by completion/action/site/server/start. Best effort maximises predicted quality then uses completion, emissions and stable IDs; no feasible candidate records infeasibility. An unqualified action's nomination preserves completion-first fallback. The current dispatch is a common sunk term, never charged twice. Enumeration is greedy over declared candidates, not globally optimal.

We keep hidden quality outcomes and checking scores out of `simulate_fixed`. `simulate_adaptive` receives public requests, simulator environment, frozen pre/check estimators and score-only `CheckingSignal` records. Preparation projects request/action/score from truth; Y and true probability are absent. Unused scores remain simulator-owned. At paid check completion only the executed score is looked up, transformed and saved as `CheckObservation`.

We accept the latest response when its check passes. A failed first check can trigger one paid recovery to an unused strictly higher cached-pre-answer probability, with original deadline/budget retained. After at most two distinct executed actions, return the latest as accepted/flagged. No oracle compares earlier hidden outcomes; no text-conditioned revision or Bayesian failure update occurs. A failed recovery search can delay final delivery of the first response.

We store execution records in `SimulationLogs`, which contains policy/scenario/seed, public requests, outcomes, attempts, controls, reservations, cancellation IDs, events, final progress, checks and operation-linked initial/recovery decisions. Final traces omit optional alternatives after selection but retain nominees/choices/evaluated counts; development retains full alternatives. `retain_candidate_alternatives` changes logging only. The first full-scale pilot verified byte-identical scientific outputs after pricing/trace optimisation. A later full-scale equal-carbon check exposed decimal-rounding ties; corrected explicit-tolerance reruns replace the obsolete collections.

## Offline metrics and saved outputs

We use `summarise(logs,public_requests,hidden_bank,tail_quantile=0.95,quantile_method='linear',task_order=...)` to match the final attempt to hidden Y and return `EvaluationSummary(overall,by_task,requests)`. It validates IDs, final/last response semantics, check/control/evidence joins, work and final statuses. It is never a runtime policy input.

We report the following in `MetricSummary`: arrival/return/unserved/acceptable/on-time counts; coverage, acceptable completion and acceptable-on-time rates; deadline-service failure; conditional response quality; mean/median/linear-p95 return latency; first/second attempt and escalation counts/rate; routing/checking/status/quality-unmet counts; and inference/control/total work, kWh and gCO2. Per-arrival cost divides all incurred resources by all arrivals; per-acceptable-on-time cost retains failed/intermediate costs in its numerator. Category rows use the same definitions. Empty counts/totals are zero; undefined ratios/latencies are null or blank.

We use `RequestEvaluation` to save request/category/status/final attempt/action, return/acceptance/timeliness flags, response/resolution delays, operation counts, quality-unmet flag and inference/control/total resource breakdowns. Replays save shared banks, exact source snapshots, models/configuration and versions/hashes alongside per-run JSONL/CSV and overall/task CSVs. `scripts/audit.py` independently checks saved arithmetic, capacity, labels, checks, quantiles, hashes and equal-carbon equality. `scripts/analyse.py` creates paired/daily/task/allocation/waiting/checker/rebound tables; `scripts/make_report.py` creates figures and report fragments without simulation.

We give reproduction commands and collection choices in the root README. Final main/stress collections contain 46 unique jobs; a single regenerated `study` collection is an alternative, not an additional set. Never analyse duplicate jobs or superseded-rounding collections. Current evidence is conditional numerical simulation, not empirical judge validity or measured environmental benefit.

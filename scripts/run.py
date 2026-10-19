"""We load the settings, fit the predictors and run the simulation experiments.

We save the results, inputs and source copies so you can repeat the study."""

import argparse
from importlib.metadata import version
import csv
from copy import deepcopy
from dataclasses import asdict, fields
import hashlib
import json
import math
from pathlib import Path
import platform
import time


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = SCRIPT_DIR.parent / "config.json"


def _merge_overrides(base: dict, overrides: dict) -> None:
    """We apply a profile or scenario to a copy of the base settings."""
    for key, value in overrides.items():
        if key not in base:
            raise ValueError(f"Unknown profile override: {key}")
        if isinstance(value, dict):
            if not isinstance(base[key], dict):
                raise ValueError(f"Profile override changes the type of {key}")
            _merge_overrides(base[key], value)
        else:
            base[key] = deepcopy(value)


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON number: {value}")


def _positive(value: object, name: str, *, integer: bool = False) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
        or (integer and not isinstance(value, int))
    ):
        raise ValueError(f"{name} must be a positive {'integer' if integer else 'number'}")


def validate_config(config: dict) -> None:
    """We check parameter ranges, units, ordering and references."""
    if config["scheduling"].get("emissions_tie_tolerance_gco2") != 1e-10:
        raise ValueError("This implementation requires the declared 1e-10 gCO2 numerical tie tolerance")
    if config["schema_version"] != 1:
        raise ValueError("Unsupported configuration schema_version")
    if config["units"]["joules_per_kWh"] != 3_600_000:
        raise ValueError("One kWh must equal 3,600,000 joules")
    if config["environment"]["communication_outward_fraction"] != 0.5:
        raise ValueError("The implemented timing model splits communication equally")
    history = config["history"]
    for key in ("request_count", "fit_count", "validation_count"):
        _positive(history[key], f"history.{key}", integer=True)
    if history["fit_count"] + history["validation_count"] != history["request_count"]:
        raise ValueError("History fit_count + validation_count must equal request_count")

    requests = config["requests"]
    _positive(requests["evaluation_seconds"], "requests.evaluation_seconds")
    arrivals = requests["arrivals"]
    _positive(arrivals["expected_count"], "requests.arrivals.expected_count")
    if not 0 <= arrivals["window_start_seconds"] < arrivals["window_end_seconds"] <= requests["evaluation_seconds"]:
        raise ValueError("Arrival window must lie inside the evaluation day")
    probabilities = requests["task_probabilities"]
    if set(probabilities) != set(config["ordering"]["tasks"]):
        raise ValueError("Task probabilities and task ordering must name the same categories")
    if any(not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities.values()) or not math.isclose(sum(probabilities.values()), 1.0):
        raise ValueError("Task probabilities must be finite, nonnegative and sum to one")
    if not 0 <= requests["urgency"]["urgent_probability"] <= 1:
        raise ValueError("urgent_probability must lie between zero and one")
    for key in ("urgent_deadline_seconds", "deferrable_deadline_seconds"):
        _positive(requests["urgency"][key], key)

    for field in ("actions", "sites"):
        if set(config[field]) != set(config["ordering"][field]) or len(config[field]) != len(config["ordering"][field]):
            raise ValueError(f"{field} ordering must match its definitions")
    actions = config["actions"]
    for action_id, action in actions.items():
        for field in ("work_per_size", "seconds_per_size"):
            _positive(action[field], f"actions.{action_id}.{field}")
        for task in config["ordering"]["tasks"]:
            config["quality_generator"]["alpha"][action["model"]][task]
        config["quality_generator"]["effort_gain"][action["effort"]]
    for site_id, site in config["sites"].items():
        _positive(site["servers"], f"sites.{site_id}.servers", integer=True)
        _positive(site["communication_round_trip_seconds"], f"sites.{site_id}.communication")
        if not set(site["eligible_actions"]).issubset(actions):
            raise ValueError(f"Unknown eligible action at site {site_id}")
        carbon = site["carbon_profile"]
        if carbon["kind"] == "constant":
            if not math.isfinite(carbon["value"]) or carbon["value"] < 0:
                raise ValueError(f"Negative/non-finite carbon intensity at site {site_id}")
        elif carbon["kind"] == "cosine":
            if not all(math.isfinite(carbon[field]) for field in ("offset", "amplitude", "time_shift_seconds")) or carbon["offset"] < abs(carbon["amplitude"]):
                raise ValueError(f"Carbon curve can be negative or non-finite at site {site_id}")
            _positive(carbon["period_seconds"], f"sites.{site_id}.carbon period")
        else:
            raise ValueError(f"Unknown carbon profile at site {site_id}")
    if config["resources"]["control_site"] not in config["sites"]:
        raise ValueError("Control site is undefined")
    _positive(config["resources"]["active_inference_power_watts"], "active inference power")
    for operation in ("router", "checker"):
        for field in ("seconds", "watts", "work"):
            _positive(config["resources"][operation][field], f"{operation}.{field}")
    routing = config["routing"]
    for key in ("predicted_quality_floor", "post_check_threshold"):
        if not 0 < routing[key] < 1:
            raise ValueError(f"{key} must lie strictly between zero and one")
    _positive(routing["max_work_per_request"], "max_work_per_request")
    _positive(routing["max_executed_attempts"], "max_executed_attempts", integer=True)
    if routing["max_executed_attempts"] > len(actions):
        raise ValueError("Attempt limit exceeds the number of distinct actions")
    _positive(config["environment"]["carbon_bin_seconds"], "carbon_bin_seconds")
    _positive(config["scheduling"]["max_lookahead_seconds"], "max_lookahead_seconds")
    seeds = config["randomness"]["evaluation_seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("Evaluation seeds must be distinct nonnegative integers")
    for name in ("history_seed", "split_seed"):
        if type(config["randomness"][name]) is not int or config["randomness"][name] < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if config["randomness"]["history_seed"] in seeds:
        raise ValueError("History seed must differ from all evaluation seeds")
    streams = list(config["randomness"]["stream_ids"].values())
    if len(set(streams)) != len(streams) or any(type(stream) is not int or stream < 0 for stream in streams):
        raise ValueError("Random stream IDs must be distinct nonnegative integers")
    for policy_id, policy in config["policies"].items():
        if policy["placement"] not in config["scheduling"]["placement_modes"]:
            raise ValueError(f"Unknown placement for {policy_id}")
        if policy.get("action") is not None and policy["action"] not in actions:
            raise ValueError(f"Unknown fixed action for {policy_id}")


def load_config(path: Path = DEFAULT_CONFIG, profile: str = "development") -> dict:
    """We load the selected profile and its experiment settings."""
    with Path(path).open(encoding="utf-8") as source:
        config = json.load(source, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    profiles = config.pop("profiles")
    if profile not in profiles:
        raise ValueError(f"Unknown profile {profile!r}; choose from {', '.join(profiles)}")
    selected = profiles[profile]
    _merge_overrides(config, selected["overrides"])
    validate_config(config)
    seeds = config["randomness"]["evaluation_seeds"]
    jobs = []
    seen = set()
    for group in selected["experiment_groups"]:
        count = group["seed_count"]
        _positive(count, f"{group['name']}.seed_count", integer=True)
        if count > len(seeds):
            raise ValueError(f"{group['name']} requests more evaluation seeds than configured")
        for scenario in group["scenarios"]:
            if scenario not in config["scenarios"]:
                raise ValueError(f"Unknown scenario {scenario}")
            for policy in group["policies"]:
                if policy not in config["policies"]:
                    raise ValueError(f"Unknown policy {policy}")
                for seed in seeds[:count]:
                    key = (scenario, policy, seed)
                    if key not in seen:
                        jobs.append({"group": group["name"], "scenario": scenario, "policy": policy, "seed": seed})
                        seen.add(key)
    if not jobs:
        raise ValueError("Profile must select at least one planned job")
    config["run"] = {
        "profile": profile,
        "purpose": selected["purpose"],
        "execution_status": "configuration_only_no_experiments_executed",
        "planned_jobs": jobs,
    }
    return config


def generate_input_files(config: dict, output_dir: Path, config_source: Path = DEFAULT_CONFIG) -> dict:
    """We save shared requests, hidden outcomes and settings for each scenario and seed."""
    import numpy as np
    from model import generate_day, generate_history, history_split

    output_dir = Path(output_dir)
    if (output_dir / "resolved-config.json").resolve() == Path(config_source).resolve():
        raise ValueError("Generated snapshot must not overwrite the source configuration")
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []

    def write_json(relative: str, value: object) -> None:
        path = output_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        written.append(path)

    def write_rows(relative: str, records: tuple) -> None:
        path = output_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as target:
            for record in records:
                target.write(json.dumps(asdict(record), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        written.append(path)

    write_json("resolved-config.json", config)
    public, hidden = generate_history(config)
    write_rows("history/requests.jsonl", public)
    write_rows("history/hidden-truth.jsonl", hidden)
    write_json("history/split.json", history_split(config))
    manifest = {
        "manifest_schema_version": 1,
        "artifact_type": "hypothetical_synthetic_input_banks",
        "status": "inputs_generated_no_fits_or_policy_runs",
        "profile": config["run"]["profile"],
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": f"{platform.system()}-{platform.machine()}",
        "configuration_source_sha256": hashlib.sha256(Path(config_source).read_bytes()).hexdigest(),
        "source_files_sha256": {
            name: hashlib.sha256((SCRIPT_DIR / name).read_bytes()).hexdigest()
            for name in ("model.py", "run.py")
        },
        "history": {
            "seed": config["randomness"]["history_seed"],
            "request_count": len(public),
            "candidate_outcome_count": sum(len(row.outcomes) for row in hidden),
            "split_seed": config["randomness"]["split_seed"],
            "directory": "history",
        },
        "evaluation_banks": [],
    }
    pairs = dict.fromkeys((job["scenario"], job["seed"]) for job in config["run"]["planned_jobs"])
    for scenario, seed in pairs:
        public, hidden, environment = generate_day(config, scenario, seed)
        directory = f"evaluation/{scenario}/{seed}"
        write_rows(f"{directory}/requests.jsonl", public)
        write_rows(f"{directory}/hidden-truth.jsonl", hidden)
        write_json(f"{directory}/environment.json", asdict(environment))
        manifest["evaluation_banks"].append({
            "scenario": scenario, "seed": seed, "directory": directory,
            "request_count": len(public),
            "candidate_outcome_count": sum(len(row.outcomes) for row in hidden),
        })
    manifest["files"] = {
        path.relative_to(output_dir).as_posix(): {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size,
        }
        for path in written
    }
    write_json("manifest.json", manifest)
    return manifest


def run_fixed_simulations(config: dict, output_dir: Path, config_source: Path = DEFAULT_CONFIG) -> dict:
    return _run_policy_simulations(config, output_dir, config_source)


def run_immediate_simulations(config: dict, output_dir: Path, pre_answer_path: Path, checker_path: Path,
                              config_source: Path = DEFAULT_CONFIG) -> dict:
    return _run_policy_simulations(config, output_dir, config_source,
                                   pre_answer_path=pre_answer_path, checker_path=checker_path)


def _run_policy_simulations(config: dict, output_dir: Path, config_source: Path, *,
                            pre_answer_path=None, checker_path=None, all_policies=False) -> dict:
    """We run the selected strategies with fixed predictors and save their results."""
    import numpy as np
    from model import (RequestEvaluation, checking_signals_from_truth, generate_day, simulate_adaptive,
                       simulate_fixed, summarise, pre_answer_estimators_from_dict, response_quality_estimator_from_dict)

    immediate = pre_answer_path is not None
    if immediate:
        pre_answer = pre_answer_estimators_from_dict(json.loads(Path(pre_answer_path).read_text(encoding="utf-8")))
        checker = response_quality_estimator_from_dict(json.loads(Path(checker_path).read_text(encoding="utf-8")))
    output_dir = Path(output_dir)
    source_path = Path(config_source).resolve()
    protected = {source_path} | ({Path(pre_answer_path).resolve(), Path(checker_path).resolve()} if immediate else set())
    if any((output_dir / name).resolve() == source_path for name in ("resolved-config.json", "manifest.json")):
        raise ValueError("Replay output must not overwrite the source configuration")
    jobs = [job for job in config["run"]["planned_jobs"]
            if config["policies"][job["policy"]]["kind"] in ("fixed", "fixed_mixture")
            or (immediate and config["policies"][job["policy"]]["kind"] == "adaptive"
                and (all_policies or config["policies"][job["policy"]]["placement"] == "per_action_earliest_completion"))]
    if not jobs:
        raise ValueError("No supported fixed-policy jobs selected")
    written = []

    def replay_target(relative):
        path = output_dir / relative
        if path.resolve() in protected:
            raise ValueError("Replay output must not overwrite source configuration or fitted models")
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def write_json(relative, value):
        path = replay_target(relative)
        path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        written.append(path)

    def write_rows(relative, records):
        path = replay_target(relative)
        with path.open("w", encoding="utf-8", newline="\n") as target:
            for row in records:
                target.write(json.dumps(asdict(row), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        written.append(path)

    def write_csv(relative, fieldnames, rows):
        path = replay_target(relative)
        with path.open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        written.append(path)

    banks = {}
    metric_rows, task_rows = [], []
    manifest = {
        "manifest_schema_version": 1,
        "artifact_type": "hypothetical_immediate_policy_replays" if immediate else "hypothetical_fixed_policy_replays",
        "status": "immediate_replays_evaluated_flexible_jobs_pending" if immediate else "fixed_replays_offline_evaluated_adaptive_jobs_pending",
        "profile": config["run"]["profile"],
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "package_versions": {name: version(name) for name in ("numpy", "scikit-learn", "matplotlib")},
        "platform": f"{platform.system()}-{platform.machine()}",
        "configuration_source_sha256": hashlib.sha256(Path(config_source).read_bytes()).hexdigest(),
        "source_files_sha256": {name: hashlib.sha256((SCRIPT_DIR / name).read_bytes()).hexdigest()
                                for name in ("model.py", "run.py")},
        "planned_job_count": len(config["run"]["planned_jobs"]),
        "skipped_unsupported_job_count": len(config["run"]["planned_jobs"]) - len(jobs),
        "event_priority": config["ordering"]["event_priority"],
        "routing_completion_ties": config["ordering"]["routing_completion_ties"],
        "metric_definitions": {
            "schema_version": 1,
            "service_denominator": "all arriving requests",
            "quality_source": "withheld final-action simulated acceptance label; not a checker decision",
            "latency_population": "returned responses only; accompany with coverage",
            "tail_quantile": config["metrics"]["tail_latency_quantile"],
            "quantile_method": config["metrics"]["quantile_method"],
            "undefined_csv_value": "empty cell (None in JSON/Python)",
            "energy_includes": config["resources"]["energy_includes"],
            "energy_excludes": config["resources"]["energy_excludes"],
        },
        "runs": [],
        "decision_trace_mode": "all_alternatives" if config["run"]["profile"] == "development" else "nominees_chosen_and_candidate_counts",
    }
    if immediate:
        write_json("models/pre-answer-estimators.json", asdict(pre_answer))
        write_json("models/checker.json", asdict(checker))
        manifest["frozen_model_sources_sha256"] = {
            "pre-answer": hashlib.sha256(Path(pre_answer_path).read_bytes()).hexdigest(),
            "checker": hashlib.sha256(Path(checker_path).read_bytes()).hexdigest()}
        manifest["estimator_updates_during_execution"] = False
    if all_policies:
        manifest["artifact_type"] = "hypothetical_policy_replays"
        manifest["status"] = "selected_policy_jobs_offline_evaluated"
    manifest["selection"] = config["run"].get("selection", {})
    write_json("source-snapshot.json", {name: (SCRIPT_DIR / name).read_text(encoding="utf-8")
                                       for name in ("model.py", "run.py")})
    for job in jobs:
        scenario, seed, policy = job["scenario"], job["seed"], job["policy"]
        key = (scenario, seed)
        input_directory = f"inputs/{scenario}/{seed}"
        if key not in banks:
            public, hidden, environment = generate_day(config, scenario, seed)
            banks[key] = public, hidden, environment
            write_rows(f"{input_directory}/requests.jsonl", public)
            write_rows(f"{input_directory}/hidden-truth.jsonl", hidden)
            write_json(f"{input_directory}/environment.json", asdict(environment))
        public, hidden, environment = banks[key]
        started = time.perf_counter()
        if config["policies"][policy]["kind"] == "adaptive":
            logs = simulate_adaptive(public, environment, policy, config, pre_answer=pre_answer, checker=checker,
                                     checking_signals=checking_signals_from_truth(hidden),
                                     retain_candidate_alternatives=config["run"]["profile"] == "development")
        else:
            logs = simulate_fixed(public, environment, policy, config)
        wall_time = time.perf_counter() - started
        evaluation_started = time.perf_counter()
        evaluation = summarise(logs, public, hidden,
                               tail_quantile=config["metrics"]["tail_latency_quantile"],
                               quantile_method=config["metrics"]["quantile_method"],
                               task_order=tuple(config["ordering"]["tasks"]))
        evaluation_wall_time = time.perf_counter() - evaluation_started
        directory = f"{scenario}/{policy}/{seed}"
        for name in ("outcomes", "attempts", "controls", "reservations", "events", "final_progress", "checks", "decisions"):
            write_rows(f"{directory}/{name.replace('_', '-')}.jsonl", getattr(logs, name))
        write_csv(f"{directory}/request-evaluations.csv",
                  [field.name for field in fields(RequestEvaluation)],
                  [asdict(row) for row in evaluation.requests])
        metadata = {"profile": config["run"]["profile"], **job}
        metric_rows.append({**metadata, **asdict(evaluation.overall)})
        task_rows.extend({**metadata, **asdict(row)} for row in evaluation.by_task)
        info = {**job, "directory": directory, "input_directory": input_directory,
                "request_count": len(public), "attempt_count": len(logs.attempts),
                "control_operation_count": len(logs.controls),
                "outcome_count": len(logs.outcomes),
                "cancelled_reservation_ids": list(logs.cancelled_reservation_ids),
                "wall_time_seconds": wall_time,
                "evaluation_wall_time_seconds": evaluation_wall_time,
                "status": "policy_replay_and_offline_evaluation_complete"}
        write_json(f"{directory}/run-info.json", info)
        manifest["runs"].append(info)
        print(f"Completed {scenario}/{policy}/{seed}: {len(public)} arrivals; simulation {wall_time:.3f} s", flush=True)
    replay_config = deepcopy(config)
    replay_config["run"]["execution_status"] = "selected_policy_jobs_offline_evaluated"
    replay_config["run"]["executed_jobs"] = jobs
    write_json("resolved-config.json", replay_config)
    write_csv("metrics.csv", list(metric_rows[0]), metric_rows)
    write_csv("metrics_by_task.csv", list(task_rows[0]), task_rows)
    manifest["files"] = {path.relative_to(output_dir).as_posix(): {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}
        for path in written}
    write_json("manifest.json", manifest)
    return manifest


def run_pre_answer_fit(config: dict, output_dir: Path, config_source: Path = DEFAULT_CONFIG) -> dict:
    return _run_historical_fit(config, output_dir, config_source, kind="pre-answer")


def run_response_quality_fit(config: dict, output_dir: Path, config_source: Path = DEFAULT_CONFIG) -> dict:
    return _run_historical_fit(config, output_dir, config_source, kind="checker")


def _run_historical_fit(config: dict, output_dir: Path, config_source: Path, *, kind: str) -> dict:
    """We fit on historical training requests and validate separately, without evaluation-day data."""
    import numpy as np
    import sklearn
    from model import (estimate_response_quality, fit_pre_answer, fit_response_quality, generate_history,
                       history_split, pre_answer_estimators_from_dict, predict_success,
                       response_quality_estimator_from_dict, validate_pre_answer, validate_response_quality)

    if kind not in ("pre-answer", "checker"):
        raise ValueError("Unknown historical fit kind")
    is_checker = kind == "checker"
    output_dir, source_path = Path(output_dir), Path(config_source).resolve()
    public, hidden = generate_history(config)
    split = history_split(config)
    started = time.perf_counter()
    fitter = fit_response_quality if is_checker else fit_pre_answer
    estimators = fitter(public, hidden, **split, estimator_config=config["estimators"])
    fit_seconds = time.perf_counter() - started
    if is_checker:
        predictions, metrics, calibration, errors = validate_response_quality(
            public, hidden, estimators, threshold=config["routing"]["post_check_threshold"],
            bins=config["metrics"]["calibration_bins"])
    else:
        predictions, metrics, calibration = validate_pre_answer(
            public, hidden, estimators, bins=config["metrics"]["calibration_bins"])
    written = []

    def target(relative):
        path = output_dir / relative
        if path.resolve() == source_path:
            raise ValueError("Fit output must not overwrite the source configuration")
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def write_json(relative, value):
        path = target(relative)
        path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        written.append(path)

    def write_rows(relative, rows):
        path = target(relative)
        with path.open("w", encoding="utf-8", newline="\n") as destination:
            for row in rows:
                destination.write(json.dumps(asdict(row), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        written.append(path)

    def write_csv(relative, rows):
        path = target(relative)
        with path.open("w", encoding="utf-8", newline="") as destination:
            writer = csv.DictWriter(destination, fieldnames=[field.name for field in fields(rows[0])], lineterminator="\n")
            writer.writeheader()
            writer.writerows(asdict(row) for row in rows)
        written.append(path)

    snapshot = deepcopy(config)
    snapshot["run"]["execution_status"] = f"{kind.replace('-', '_')}_fit_and_historical_validation_only"
    write_json("resolved-config.json", snapshot)
    write_rows("history/requests.jsonl", public)
    write_rows("history/hidden-truth.jsonl", hidden)
    write_json("history/split.json", split)
    model_filename = "checker.json" if is_checker else "estimators.json"
    write_json(model_filename, asdict(estimators))
    # We reload the saved coefficients before calculating validation results.
    restore = response_quality_estimator_from_dict if is_checker else pre_answer_estimators_from_dict
    restored = restore(json.loads((output_dir / model_filename).read_text(encoding="utf-8")))
    requests = {row.request_id: row for row in public}
    for row in predictions:
        probability = (estimate_response_quality(requests[row.request_id], row.action_id, row.checking_score, restored)
                       if is_checker else predict_success(requests[row.request_id], row.action_id, restored))
        if probability != row.probability:
            raise ValueError("Saved quality estimator predictions failed exact round-trip")
    write_csv("validation-predictions.csv", predictions)
    write_csv("validation-metrics.csv", metrics)
    write_csv("validation-calibration.csv", calibration)
    if is_checker:
        write_csv("validation-errors.csv", errors)
    manifest = {
        "manifest_schema_version": 1, "artifact_type": f"synthetic_{kind.replace('-', '_')}_fit",
        "status": f"{kind.replace('-', '_')}_historical_validation_complete_no_policy_jobs",
        "profile": config["run"]["profile"],
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "scikit_learn_version": sklearn.__version__, "platform": f"{platform.system()}-{platform.machine()}",
        "configuration_source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "source_files_sha256": {name: hashlib.sha256((SCRIPT_DIR / name).read_bytes()).hexdigest()
                                for name in ("model.py", "run.py")},
        "history_seed": config["randomness"]["history_seed"], "split_seed": config["randomness"]["split_seed"],
        "history_request_count": len(public), "fit_request_count": len(split["fit_ids"]),
        "validation_request_count": len(split["validation_ids"]),
        "evaluation_day_data_used": False, "evaluation_policy_jobs_executed": 0,
        "features": list(estimators.scaling.feature_names), "task_reference": "routine",
        "fitting_action_rows": len(split["fit_ids"]) * 4,
        "validation_action_rows": len(predictions),
        "logistic_params_passed": config["estimators"]["logistic_params"],
        "scaling": config["estimators"]["scaling"], "positive_class": 1,
        "convergence": ({"pooled_checker": {"converged": True, "n_iter": estimators.n_iter}}
                        if is_checker else {row.action_id: {"converged": True, "n_iter": row.n_iter} for row in estimators.models}),
        "fit_wall_time_seconds": fit_seconds,
        "validation": {
            "brier_definition": "mean squared error of probability against held-out binary acceptance; per action and, for checker, pooled across action rows",
            "calibration_bins": config["metrics"]["calibration_bins"],
            "bin_convention": "fixed equal-width [lower,upper); last bin includes probability 1",
            "empty_bin_csv_value": "blank mean/rate, zero count",
            "bin_counts": {row.action_id: [item.count for item in calibration if item.action_id == row.action_id] for row in metrics},
            "interpretation": "synthetic historical holdout; not real-language validation or a policy comparison",
        },
        "files": {path.relative_to(output_dir).as_posix(): {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size} for path in written},
    }
    if is_checker:
        manifest["checker"] = {
            "feature_recipe": config["estimators"]["post_answer"],
            "threshold": config["routing"]["post_check_threshold"],
            "decision": "pass when q_post >= threshold",
            "false_acceptance_rate": "false_acceptance_count / unacceptable_count",
            "false_rejection_rate": "false_rejection_count / acceptable_count",
            "unacceptable_among_accepted_rate": "false_acceptance_count / passed_count",
            "zero_denominator_csv_value": "blank (None in Python)",
            "validation_population": "all four actions of held-out historical requests; not a routed subset",
            "online_refit": False, "frozen_during_stress": True,
            "runtime_reveal": "only an executed response through charged checking; adaptive integration remains pending",
        }
    write_json("manifest.json", manifest)
    return manifest


def preview_initial_routing(config: dict, output_dir: Path, models_path: Path, config_source: Path = DEFAULT_CONFIG) -> dict:
    """We record initial choices with empty servers; this is not a shared schedule."""
    import numpy as np
    from model import (CarbonObservation, PolicyView, RequestProgress, SuccessPrediction, choose_initial_action,
                       generate_day, make_server_calendars, pre_answer_estimators_from_dict,
                       predict_success, public_profiles_from_config, routing_permitted, spend_work)

    output_dir, models_path = Path(output_dir), Path(models_path)
    estimators = pre_answer_estimators_from_dict(json.loads(models_path.read_text(encoding="utf-8")))
    actions, sites, limits = public_profiles_from_config(config)
    seed = config["randomness"]["evaluation_seeds"][0]
    public, _, environment = generate_day(config, "baseline", seed)
    views, decisions = [], []
    for request in public:
        progress = RequestProgress(request.request_id)
        if not routing_permitted(request, progress, limits, now_s=request.arrival_time_s):
            raise ValueError("Snapshot preview requires a permitted initial search")
        # We record estimated costs for this independent routing preview.
        progress = spend_work(progress, limits, limits.router.work_units)
        now = request.arrival_time_s + limits.router.duration_s
        observations = tuple(CarbonObservation(row.site_id, row.start_s, row.end_s,
                             row.intensity_gco2_per_kwh, now) for row in environment.actual_carbon
                             if row.start_s <= now < row.end_s) if config["environment"]["observe_current_bin"] else ()
        view = PolicyView(request, now, progress, limits, actions, sites, environment.initial_availability,
                          forecasts=tuple(row for row in environment.forecasts if row.issued_at_s <= now < row.end_s),
                          current_carbon=observations,
                          predictions=tuple(SuccessPrediction(action.action_id, predict_success(request, action.action_id, estimators))
                                            for action in actions))
        views.append(view)
        decisions.append(choose_initial_action(view, make_server_calendars(sites)))
    written = []
    protected = {Path(config_source).resolve(), models_path.resolve()}

    def target(name):
        path = output_dir / name
        if path.resolve() in protected:
            raise ValueError("Preview output must not overwrite source configuration or fitted models")
        path.parent.mkdir(parents=True, exist_ok=True)
        written.append(path)
        return path

    def write_json(name, value):
        target(name).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")

    def write_rows(name, values):
        with target(name).open("w", encoding="utf-8", newline="\n") as destination:
            for value in values:
                destination.write(json.dumps(asdict(value), sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n")

    snapshot = deepcopy(config)
    snapshot["run"]["execution_status"] = "independent_initial_decision_snapshots_only"
    write_json("resolved-config.json", snapshot)
    write_json("pre-answer-estimators.json", asdict(estimators))
    write_rows("requests.jsonl", public)
    write_rows("views.jsonl", views)
    write_rows("decisions.jsonl", decisions)
    columns = ("request_id", "decision_time_s", "selection", "predicted_quality_unmet", "action_id", "site_id",
               "server_id", "predicted_success", "final_completion_s", "required_work_units", "predicted_incremental_emissions_gco2")
    with target("decisions.csv").open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in decisions:
            chosen = row.chosen
            writer.writerow({"request_id": row.request_id, "decision_time_s": row.decision_time_s,
                "selection": row.selection, "predicted_quality_unmet": row.predicted_quality_unmet,
                "action_id": chosen.placement.action_id if chosen else None,
                "site_id": chosen.placement.site_id if chosen else None,
                "server_id": chosen.placement.server_id if chosen else None,
                "predicted_success": chosen.predicted_success if chosen else None,
                "final_completion_s": chosen.placement.timing.final_completion_s if chosen else None,
                "required_work_units": chosen.required_work_units if chosen else None,
                "predicted_incremental_emissions_gco2": chosen.predicted_incremental_emissions_gco2 if chosen else None})
    manifest = {
        "manifest_schema_version": 1, "artifact_type": "independent_initial_routing_snapshots",
        "status": "decision_preview_only_no_attempts_checks_shared_capacity_or_service_metrics",
        "profile": config["run"]["profile"], "scenario": "baseline", "seed": seed,
        "request_count": len(public), "decision_count": len(decisions),
        "calendar_convention": "empty calendars independently for each arrived request; never aggregate as a feasible shared schedule",
        "dispatch_convention": "assumed completed and charged once in each isolated snapshot; excluded as a common sunk cost from ranking",
        "cost_objective": "forecast inference plus required checking emissions; no expected future-cascade optimisation",
        "hidden_information": "no response labels or scores in views/decisions; current observations and issued forecasts only",
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "configuration_source_sha256": hashlib.sha256(Path(config_source).read_bytes()).hexdigest(),
        "frozen_model_source_sha256": hashlib.sha256(models_path.read_bytes()).hexdigest(),
        "source_files_sha256": {name: hashlib.sha256((SCRIPT_DIR / name).read_bytes()).hexdigest()
                                for name in ("model.py", "run.py")},
        "files": {path.relative_to(output_dir).as_posix(): {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size} for path in written},
    }
    write_json("manifest.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="scientific JSON source (default: config.json in repository root)")
    parser.add_argument("--profile", choices=("development", "final"), default="development")
    parser.add_argument("--print-config", action="store_true", help="print the full resolved profile as JSON")
    parser.add_argument("--save-config", type=Path, metavar="PATH", help="save the full resolved profile snapshot")
    parser.add_argument("--generate-data", action="store_true", help="generate synthetic input banks, without fitting or running policies")
    parser.add_argument("--simulate-fixed", action="store_true", help="replay supported fixed-policy jobs; save logs and offline overall/per-task metrics")
    parser.add_argument("--simulate-immediate", action="store_true", help="replay fixed policies and adaptive immediate with frozen estimators, checking and bounded recovery")
    parser.add_argument("--simulate-all", action="store_true", help="replay all selected policies, including carbon-aware site/time placement")
    parser.add_argument("--scenario", action="append", help="select planned scenario(s) for --simulate-all")
    parser.add_argument("--policy", action="append", help="select planned policy/policies for --simulate-all")
    parser.add_argument("--seed", type=int, action="append", help="select planned seed(s) for --simulate-all")
    parser.add_argument("--fit-pre-answer", action="store_true", help="fit four historical predictors; save frozen coefficients and held-out Brier/calibration results")
    parser.add_argument("--fit-checker", action="store_true", help="fit the pooled after-answer checker; save held-out probabilities, calibration and threshold errors")
    parser.add_argument("--preview-initial-routing", action="store_true", help="save independent initial-decision snapshots with empty calendars; not an adaptive simulation")
    parser.add_argument("--pre-answer-models", type=Path, help="frozen estimators.json for preview/immediate replay (default: selected profile's saved pre-answer fit)")
    parser.add_argument("--checker-model", type=Path, help="frozen checker.json for immediate replay (default: selected profile's saved checker)")
    parser.add_argument("--output-dir", type=Path, help="mode-specific generated-data/results destination; preview defaults to results/runs/PROFILE/initial-routing")
    args = parser.parse_args(argv)
    if sum((args.print_config, args.generate_data, args.simulate_fixed, args.simulate_immediate, args.simulate_all, args.fit_pre_answer, args.fit_checker, args.preview_initial_routing)) > 1:
        parser.error("Configuration printing, generation, fixed replay, each fit and initial preview are separate modes")
    if args.output_dir is not None and not (args.generate_data or args.simulate_fixed or args.simulate_immediate or args.simulate_all or args.fit_pre_answer or args.fit_checker or args.preview_initial_routing):
        parser.error("--output-dir requires a generation, replay, fitting or preview mode")
    if args.pre_answer_models is not None and not (args.preview_initial_routing or args.simulate_immediate or args.simulate_all):
        parser.error("--pre-answer-models requires --preview-initial-routing or --simulate-immediate")
    if args.checker_model is not None and not (args.simulate_immediate or args.simulate_all):
        parser.error("--checker-model requires --simulate-immediate")
    if any((args.scenario, args.policy, args.seed)) and not args.simulate_all:
        parser.error("Job filters require --simulate-all")
    manifest = None
    try:
        config = load_config(args.config, args.profile)
        if args.simulate_all:
            selectors = {"scenario": args.scenario, "policy": args.policy, "seed": args.seed}
            planned = config["run"]["planned_jobs"]
            for key, values in selectors.items():
                if values and not set(values) <= {job[key] for job in planned}:
                    raise ValueError(f"Unplanned {key} selection")
            config["run"]["planned_jobs"] = [job for job in planned if all(
                not values or job[key] in values for key, values in selectors.items())]
            if not config["run"]["planned_jobs"]:
                raise ValueError("No planned jobs match the filters")
            config["run"]["selection"] = selectors
        encoded = json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        if args.save_config is not None:
            if args.save_config.resolve() == args.config.resolve():
                raise ValueError("--save-config must not overwrite the scientific source configuration")
            args.save_config.parent.mkdir(parents=True, exist_ok=True)
            args.save_config.write_text(encoded, encoding="utf-8")
        if args.generate_data:
            output_dir = args.output_dir or DEFAULT_CONFIG.parent / "data" / "processed" / "generated" / args.profile
            manifest = generate_input_files(config, output_dir, args.config)
        elif args.simulate_fixed:
            output_dir = args.output_dir or DEFAULT_CONFIG.parent / "results" / "runs" / args.profile / "fixed"
            manifest = run_fixed_simulations(config, output_dir, args.config)
        elif args.simulate_immediate or args.simulate_all:
            output_dir = args.output_dir or DEFAULT_CONFIG.parent / "results" / "runs" / args.profile / ("study" if args.simulate_all else "immediate")
            pre_path = args.pre_answer_models or DEFAULT_CONFIG.parent / "results" / "runs" / args.profile / "pre-answer" / "estimators.json"
            checker_path = args.checker_model or DEFAULT_CONFIG.parent / "results" / "runs" / args.profile / "checker" / "checker.json"
            manifest = _run_policy_simulations(config, output_dir, args.config,
                pre_answer_path=pre_path, checker_path=checker_path, all_policies=args.simulate_all)
        elif args.fit_pre_answer:
            output_dir = args.output_dir or DEFAULT_CONFIG.parent / "results" / "runs" / args.profile / "pre-answer"
            manifest = run_pre_answer_fit(config, output_dir, args.config)
        elif args.fit_checker:
            output_dir = args.output_dir or DEFAULT_CONFIG.parent / "results" / "runs" / args.profile / "checker"
            manifest = run_response_quality_fit(config, output_dir, args.config)
        elif args.preview_initial_routing:
            output_dir = args.output_dir or DEFAULT_CONFIG.parent / "results" / "runs" / args.profile / "initial-routing"
            models_path = args.pre_answer_models or DEFAULT_CONFIG.parent / "results" / "runs" / args.profile / "pre-answer" / "estimators.json"
            manifest = preview_initial_routing(config, output_dir, models_path, args.config)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(f"Configuration error: {error}")
    if args.print_config:
        print(encoded, end="")
    else:
        print(f"Configuration ready: {args.profile}")
        print(f"History: {config['history']['request_count']} requests; expected daily arrivals: {config['requests']['arrivals']['expected_count']}")
        print(f"Planned policy/scenario/seed jobs: {len(config['run']['planned_jobs'])}")
        if args.save_config is not None:
            print(f"Resolved configuration saved to {args.save_config}")
        if args.simulate_fixed or args.simulate_immediate or args.simulate_all:
            print(f"Executed {len(manifest['runs'])} supported policy replays; {manifest['skipped_unsupported_job_count']} planned jobs remain unexecuted.")
            print(f"Replay manifest: {output_dir / 'manifest.json'}")
            print(f"Offline metrics: {output_dir / 'metrics.csv'} and {output_dir / 'metrics_by_task.csv'}")
            print("All three adaptive placement modes are implemented; development outputs are not final findings.")
        elif args.fit_pre_answer:
            print(f"Fitted four pre-answer predictors on {manifest['fit_request_count']} requests; validated on {manifest['validation_request_count']} held-out requests.")
            print(f"Frozen coefficients/scaling: {output_dir / 'estimators.json'}")
            print(f"Validation results: {output_dir / 'validation-metrics.csv'} and {output_dir / 'validation-calibration.csv'}")
            print("No evaluation-day data used and no policy jobs executed in fitting mode.")
        elif args.fit_checker:
            print(f"Fitted pooled after-answer checker on {manifest['fit_request_count']} historical requests ({manifest['fitting_action_rows']} action rows).")
            print(f"Validated on {manifest['validation_request_count']} held-out requests ({manifest['validation_action_rows']} action rows).")
            print(f"Frozen checker: {output_dir / 'checker.json'}")
            print(f"Brier/calibration/errors: {output_dir / 'validation-metrics.csv'}, {output_dir / 'validation-calibration.csv'}, {output_dir / 'validation-errors.csv'}")
            print("No evaluation-day data used and no policy jobs executed in fitting mode.")
        elif args.preview_initial_routing:
            print(f"Saved {manifest['decision_count']} independent initial-choice snapshots using frozen predictors.")
            print(f"Decision summary: {output_dir / 'decisions.csv'}; full evidence/nominations: views.jsonl and decisions.jsonl")
            print("Each snapshot has empty calendars. No shared schedule, inference, checking, service metrics or adaptive experiment was executed.")
        elif manifest is not None:
            print(f"Generated {manifest['history']['request_count']} historical requests and {len(manifest['evaluation_banks'])} evaluation banks.")
            print(f"Input manifest: {output_dir / 'manifest.json'}")
        else:
            print("Inputs: --generate-data. Fixed logs: --simulate-fixed. Fits: --fit-pre-answer or --fit-checker. Initial decisions: --preview-initial-routing.")
        if not (args.simulate_fixed or args.simulate_immediate or args.simulate_all or args.fit_pre_answer or args.fit_checker or args.preview_initial_routing):
            print("Policy execution is available through --simulate-all. No policy experiments executed in this mode.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

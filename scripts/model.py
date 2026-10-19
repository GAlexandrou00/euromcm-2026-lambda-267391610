"""We simulate requests, quality estimates, routing, server use and resource costs.

We measure time in seconds since midnight, electricity in kWh and emissions
in gCO2. We use hypothetical data and keep hidden outcomes out of routing decisions."""

from bisect import bisect_left, bisect_right
from copy import deepcopy
from dataclasses import dataclass, field, replace
import heapq
import math
import warnings
from numbers import Real
from typing import Literal, get_args

import numpy as np


TaskType = Literal["routine", "reasoning", "open_ended"]
ActionID = Literal["A_standard", "A_additional", "B_standard", "B_additional"]
SiteID = Literal["A", "B", "C"]
OutcomeStatus = Literal["accepted", "flagged", "unchecked", "unserved"]


def _number(value: Real, name: str, *, minimum: float = 0.0) -> None:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}")


def _probability(value: Real, name: str) -> None:
    _number(value, name)
    if value > 1:
        raise ValueError(f"{name} must be <= 1")


def _record_tuple(values, record_type: type, name: str) -> tuple:
    """We copy the records and check that they have the expected types."""
    result = tuple(values)
    if any(type(value) is not record_type for value in result):
        raise TypeError(f"{name} must contain only {record_type.__name__} records")
    return result


@dataclass(frozen=True, slots=True)
class PublicRequest:
    """We use this class to represent request information visible to the router."""

    request_id: int
    task_type: TaskType
    arrival_time_s: float
    size: float
    observed_difficulty: float
    urgent: bool
    deadline_s: float

    def __post_init__(self) -> None:
        if type(self.request_id) is not int or self.request_id < 0:
            raise ValueError("request_id must be a nonnegative integer")
        if self.task_type not in get_args(TaskType):
            raise ValueError("Unknown task_type")
        if type(self.urgent) is not bool:
            raise TypeError("urgent must be a bool")
        _number(self.arrival_time_s, "arrival_time_s")
        _number(self.deadline_s, "deadline_s")
        _number(self.size, "size")
        _probability(self.observed_difficulty, "observed_difficulty")
        if self.size == 0 or self.deadline_s <= self.arrival_time_s:
            raise ValueError("Size and time allowance must be positive")


@dataclass(frozen=True, slots=True)
class HiddenOutcome:
    """We use this class to represent simulated outcome for one model/effort choice, hidden from the router."""

    action_id: ActionID
    true_success_probability: float
    acceptable: bool
    checking_score: float

    def __post_init__(self) -> None:
        if self.action_id not in get_args(ActionID):
            raise ValueError("Unknown hidden action_id")
        if type(self.acceptable) is not bool:
            raise TypeError("acceptable must be a bool")
        _probability(self.true_success_probability, "true_success_probability")
        _probability(self.checking_score, "checking_score")


@dataclass(frozen=True, slots=True)
class HiddenRequestTruth:
    """We use this class to represent hidden difficulty and potential outcomes, kept separately from the request."""

    request_id: int
    true_difficulty: float
    outcomes: tuple[HiddenOutcome, ...]

    def __post_init__(self) -> None:
        if type(self.request_id) is not int or self.request_id < 0:
            raise ValueError("request_id must be a nonnegative integer")
        _probability(self.true_difficulty, "true_difficulty")
        outcomes = _record_tuple(self.outcomes, HiddenOutcome, "outcomes")
        object.__setattr__(self, "outcomes", outcomes)
        if (
            len(outcomes) != len(get_args(ActionID))
            or {outcome.action_id for outcome in outcomes} != set(get_args(ActionID))
        ):
            raise ValueError("Hidden bank needs exactly one outcome for each action")


@dataclass(frozen=True, slots=True)
class ActionProfile:
    action_id: ActionID
    model_id: str
    effort: str
    work_per_size: float
    seconds_per_size: float
    active_power_watts: float

    def __post_init__(self) -> None:
        if self.action_id not in get_args(ActionID):
            raise ValueError("Unknown action profile")
        if self.model_id not in ("A", "B") or self.effort not in ("standard", "additional"):
            raise ValueError("Unknown model/effort")
        if self.action_id != f"{self.model_id}_{self.effort}":
            raise ValueError("Action identity disagrees with model/effort")
        for name in ("work_per_size", "seconds_per_size", "active_power_watts"):
            _number(getattr(self, name), name)
            if getattr(self, name) == 0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True, slots=True)
class ControlProfile:
    duration_s: float
    active_power_watts: float
    work_units: float

    def __post_init__(self) -> None:
        for name in ("duration_s", "active_power_watts", "work_units"):
            _number(getattr(self, name), name)
            if getattr(self, name) == 0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True, slots=True)
class SiteProfile:
    """We use this class to represent server capacity, supported models and communication delay at a site."""

    site_id: SiteID
    server_count: int
    communication_round_trip_s: float
    eligible_actions: tuple[ActionID, ...]

    def __post_init__(self) -> None:
        actions = tuple(self.eligible_actions)
        if self.site_id not in get_args(SiteID):
            raise ValueError("Unknown site_id")
        if type(self.server_count) is not int or self.server_count <= 0:
            raise ValueError("server_count must be a positive integer")
        _number(self.communication_round_trip_s, "communication_round_trip_s")
        if not actions or len(set(actions)) != len(actions) or not set(actions).issubset(get_args(ActionID)):
            raise ValueError("Site has unknown or empty eligible_actions")
        object.__setattr__(self, "eligible_actions", actions)


@dataclass(frozen=True, slots=True)
class Reservation:
    """We use this class to represent a server booking over [start_s, end_s)."""

    reservation_id: int
    request_id: int
    action_id: ActionID
    site_id: SiteID
    server_id: int
    created_at_s: float
    start_s: float
    end_s: float


@dataclass(frozen=True, slots=True)
class AttemptRecord:
    """We use this class to represent record of a generated response, before response checking."""

    attempt_id: int
    request_id: int
    attempt_number: int
    action_id: ActionID
    site_id: SiteID
    server_id: int
    reservation_id: int
    inference_start_s: float
    inference_end_s: float
    response_ready_s: float
    active_power_watts: float
    work_units: float
    energy_kwh: float
    emissions_gco2: float


@dataclass(frozen=True, slots=True)
class ControlOperation:
    """We use this class to represent cost of a routing calculation or response check. Failed searches also count."""

    operation_id: int
    request_id: int
    kind: Literal["routing", "checking"]
    site_id: SiteID
    start_s: float
    end_s: float
    active_power_watts: float
    work_units: float
    energy_kwh: float
    emissions_gco2: float
    attempt_id: int | None = None


@dataclass(frozen=True, slots=True)
class CheckObservation:
    """We use this class to represent score and estimated acceptability revealed after a response check."""

    request_id: int
    attempt_id: int
    action_id: ActionID
    completed_at_s: float
    score: float
    estimated_acceptance: float
    passed: bool


@dataclass(frozen=True, slots=True)
class RequestOutcome:
    """We use this class to represent final delivery status. True quality is evaluated separately."""

    request_id: int
    resolved_at_s: float
    status: OutcomeStatus
    final_attempt_id: int | None
    returned_at_s: float | None
    predicted_quality_unmet: bool = False
    reason: str = ""

    def __post_init__(self) -> None:
        _number(self.resolved_at_s, "resolved_at_s")
        if self.status not in get_args(OutcomeStatus):
            raise ValueError("Unknown final status")
        if self.status == "unserved":
            if self.final_attempt_id is not None or self.returned_at_s is not None:
                raise ValueError("Unserved requests have no returned response")
        elif self.final_attempt_id is None or self.returned_at_s != self.resolved_at_s:
            raise ValueError("Returned responses need an attempt and final delivery time")


@dataclass(frozen=True, slots=True)
class RequestProgress:
    """We use this class to represent work spent or reserved, previous attempts and checking results."""

    request_id: int
    spent_work_units: float = 0.0
    earmarked_work_units: float = 0.0
    completed_attempts: tuple[AttemptRecord, ...] = ()
    checks: tuple[CheckObservation, ...] = ()
    pending_reservation_id: int | None = None
    predicted_quality_unmet: bool = False

    def __post_init__(self) -> None:
        if type(self.request_id) is not int or self.request_id < 0:
            raise ValueError("request_id must be a nonnegative integer")
        if type(self.predicted_quality_unmet) is not bool:
            raise TypeError("predicted_quality_unmet must be a bool")
        if self.pending_reservation_id is not None and (type(self.pending_reservation_id) is not int or self.pending_reservation_id < 0):
            raise ValueError("pending_reservation_id must be None or a nonnegative integer")
        _number(self.spent_work_units, "spent_work_units")
        _number(self.earmarked_work_units, "earmarked_work_units")
        for name, record_type in (
            ("completed_attempts", AttemptRecord), ("checks", CheckObservation)
        ):
            values = _record_tuple(getattr(self, name), record_type, name)
            if any(value.request_id != self.request_id for value in values):
                raise ValueError("Progress contains another request's evidence")
            object.__setattr__(self, name, values)


@dataclass(frozen=True, slots=True)
class SiteAvailability:
    site_id: SiteID
    accepting_new_starts: bool
    observed_at_s: float

    def __post_init__(self) -> None:
        if self.site_id not in get_args(SiteID) or type(self.accepting_new_starts) is not bool:
            raise ValueError("Availability needs a valid site and boolean state")
        _number(self.observed_at_s, "availability observed_at_s")


@dataclass(frozen=True, slots=True)
class CarbonForecastBin:
    """We use this class to represent carbon forecast issued before the routing decision."""

    site_id: SiteID
    start_s: float
    end_s: float
    intensity_gco2_per_kwh: float
    issued_at_s: float


@dataclass(frozen=True, slots=True)
class CarbonObservation:
    """We use this class to represent observed carbon intensity for the current interval."""

    site_id: SiteID
    start_s: float
    end_s: float
    intensity_gco2_per_kwh: float
    observed_at_s: float


@dataclass(frozen=True, slots=True)
class SuccessPrediction:
    """We use this class to represent predicted acceptability for one model/effort choice."""

    action_id: ActionID
    probability: float


@dataclass(frozen=True, slots=True)
class PolicyLimits:
    quality_floor: float
    check_threshold: float
    max_attempts: int
    max_work_units: float
    max_lookahead_s: float
    carbon_bin_s: float
    control_site_id: SiteID
    router: ControlProfile
    checker: ControlProfile

    def __post_init__(self) -> None:
        for name in ("quality_floor", "check_threshold"):
            _probability(getattr(self, name), name)
        if type(self.max_attempts) is not int or not 0 < self.max_attempts <= len(get_args(ActionID)):
            raise ValueError("max_attempts must fit the distinct action set")
        for name in ("max_work_units", "max_lookahead_s", "carbon_bin_s"):
            _number(getattr(self, name), name)
            if getattr(self, name) == 0:
                raise ValueError(f"{name} must be positive")
        if self.control_site_id not in get_args(SiteID):
            raise ValueError("Unknown control site")
        if type(self.router) is not ControlProfile or type(self.checker) is not ControlProfile:
            raise TypeError("Control profiles must be ControlProfile records")


@dataclass(frozen=True, slots=True)
class PolicyView:
    """We use this class to represent information available to the router at the time of a decision.
    
    Includes stored predictions and known reservations, but excludes hidden
    outcomes, future arrivals and unobserved disruptions."""

    request: PublicRequest
    now_s: float
    progress: RequestProgress
    limits: PolicyLimits
    actions: tuple[ActionProfile, ...]
    sites: tuple[SiteProfile, ...]
    availability: tuple[SiteAvailability, ...]
    reservations: tuple[Reservation, ...] = ()
    forecasts: tuple[CarbonForecastBin, ...] = ()
    current_carbon: tuple[CarbonObservation, ...] = ()
    predictions: tuple[SuccessPrediction, ...] = ()

    def __post_init__(self) -> None:
        for name, record_type in (
            ("request", PublicRequest), ("progress", RequestProgress),
            ("limits", PolicyLimits),
        ):
            if type(getattr(self, name)) is not record_type:
                raise TypeError(f"{name} must be a {record_type.__name__}")
        for name, record_type in (
            ("actions", ActionProfile), ("sites", SiteProfile),
            ("availability", SiteAvailability), ("reservations", Reservation),
            ("forecasts", CarbonForecastBin), ("current_carbon", CarbonObservation),
            ("predictions", SuccessPrediction),
        ):
            object.__setattr__(self, name, _record_tuple(getattr(self, name), record_type, name))
        _validate_policy_view(self)

    @property
    def remaining_work_units(self) -> float:
        return remaining_work_units(self.progress, self.limits)


def public_profiles_from_config(config: dict) -> tuple[
    tuple[ActionProfile, ...], tuple[SiteProfile, ...], PolicyLimits
]:
    """We extract the model, site and resource information available to the router."""
    actions = tuple(
        ActionProfile(
            action_id, config["actions"][action_id]["model"],
            config["actions"][action_id]["effort"],
            config["actions"][action_id]["work_per_size"],
            config["actions"][action_id]["seconds_per_size"],
            config["resources"]["active_inference_power_watts"],
        )
        for action_id in config["ordering"]["actions"]
    )
    sites = tuple(
        SiteProfile(
            site_id, config["sites"][site_id]["servers"],
            config["sites"][site_id]["communication_round_trip_seconds"],
            tuple(config["sites"][site_id]["eligible_actions"]),
        )
        for site_id in config["ordering"]["sites"]
    )
    controls = {
        kind: ControlProfile(profile["seconds"], profile["watts"], profile["work"])
        for kind in ("router", "checker")
        for profile in (config["resources"][kind],)
    }
    limits = PolicyLimits(
        config["routing"]["predicted_quality_floor"],
        config["routing"]["post_check_threshold"],
        config["routing"]["max_executed_attempts"],
        config["routing"]["max_work_per_request"],
        config["scheduling"]["max_lookahead_seconds"],
        config["environment"]["carbon_bin_seconds"],
        config["resources"]["control_site"], controls["router"], controls["checker"],
    )
    return actions, sites, limits


def _validate_policy_view(view: PolicyView) -> None:
    """We reject premature observations and incorrectly joined runtime evidence."""
    _number(view.now_s, "now_s")
    if view.now_s < view.request.arrival_time_s:
        raise ValueError("The request has not arrived")
    if view.progress.request_id != view.request.request_id:
        raise ValueError("Progress belongs to another request")
    if view.remaining_work_units < 0:
        raise ValueError("Spent/earmarked work exceeds the request budget")

    actions = {action.action_id: action for action in view.actions}
    sites = {site.site_id: site for site in view.sites}
    if not actions or len(actions) != len(view.actions):
        raise ValueError("Action profiles must be nonempty and unique")
    if not sites or len(sites) != len(view.sites):
        raise ValueError("Site profiles must be nonempty and unique")
    if len(view.availability) != len(sites) or {state.site_id for state in view.availability} != set(sites):
        raise ValueError("Exactly one observed availability per site is required")
    for state in view.availability:
        _number(state.observed_at_s, "availability observed_at_s")
        if state.observed_at_s > view.now_s:
            raise ValueError("Future availability observation")

    for reservation in view.reservations:
        for name in ("reservation_id", "request_id", "server_id"):
            if type(getattr(reservation, name)) is not int or getattr(reservation, name) < 0:
                raise ValueError("Reservation IDs must be nonnegative integers")
        if reservation.site_id not in sites or reservation.action_id not in actions:
            raise ValueError("Reservation references an unknown site/action")
        if not 0 <= reservation.server_id < sites[reservation.site_id].server_count:
            raise ValueError("Reservation server_id outside the site capacity")
        if not 0 <= reservation.created_at_s <= min(reservation.start_s, view.now_s) or not reservation.start_s < reservation.end_s:
            raise ValueError("Invalid or not-yet-known reservation")

    for forecast in view.forecasts:
        _number(forecast.intensity_gco2_per_kwh, "forecast intensity")
        if forecast.site_id not in sites or not 0 <= forecast.issued_at_s <= view.now_s or not 0 <= forecast.start_s < forecast.end_s:
            raise ValueError("Invalid or not-yet-issued carbon forecast")
    for observation in view.current_carbon:
        _number(observation.intensity_gco2_per_kwh, "observed carbon intensity")
        if observation.site_id not in sites or not 0 <= observation.start_s <= observation.observed_at_s <= view.now_s < observation.end_s:
            raise ValueError("Carbon observation must be from the current bin")

    prediction_ids = [prediction.action_id for prediction in view.predictions]
    if len(set(prediction_ids)) != len(prediction_ids) or not set(prediction_ids).issubset(actions):
        raise ValueError("Predictions must reference unique available actions")
    for prediction in view.predictions:
        _probability(prediction.probability, "predicted success")

    attempts = {attempt.attempt_id: attempt for attempt in view.progress.completed_attempts}
    if len(attempts) != len(view.progress.completed_attempts) or len(attempts) > view.limits.max_attempts:
        raise ValueError("Duplicate completed attempt or attempt limit exceeded")
    if len({attempt.action_id for attempt in attempts.values()}) != len(attempts):
        raise ValueError("A request cannot execute the same action twice")
    for attempt in attempts.values():
        for name in ("active_power_watts", "work_units", "energy_kwh", "emissions_gco2"):
            _number(getattr(attempt, name), f"attempt {name}")
        if attempt.action_id not in actions or attempt.site_id not in sites or not view.request.arrival_time_s <= attempt.inference_start_s < attempt.inference_end_s <= attempt.response_ready_s <= view.now_s:
            raise ValueError("Invalid or not-yet-completed attempt evidence")
        if any(type(getattr(attempt, name)) is not int or getattr(attempt, name) < 0 for name in ("attempt_id", "reservation_id")) or type(attempt.attempt_number) is not int or attempt.attempt_number < 1:
            raise ValueError("Attempt IDs/numbers must be nonnegative/positive integers")
        if type(attempt.server_id) is not int or not 0 <= attempt.server_id < sites[attempt.site_id].server_count:
            raise ValueError("Completed attempt has an invalid server ID")
    checked_ids = set()
    for check in view.progress.checks:
        attempt = attempts.get(check.attempt_id)
        if attempt is None or check.action_id != attempt.action_id:
            raise ValueError("Check is not associated with an executed response")
        if check.attempt_id in checked_ids or not attempt.response_ready_s <= check.completed_at_s <= view.now_s:
            raise ValueError("Duplicate or not-yet-completed checking evidence")
        _probability(check.score, "checking score")
        _probability(check.estimated_acceptance, "estimated_acceptance")
        if type(check.passed) is not bool or check.passed != (check.estimated_acceptance >= view.limits.check_threshold):
            raise ValueError("Check status disagrees with the declared threshold")
        checked_ids.add(check.attempt_id)


@dataclass(frozen=True, slots=True)
class ActualCarbonBin:
    """We use this class to represent actual carbon intensity, used to calculate emissions after execution."""

    site_id: SiteID
    start_s: float
    end_s: float
    intensity_gco2_per_kwh: float


@dataclass(frozen=True, slots=True)
class MixtureChoice:
    """We use this class to represent random model choice generated once for each request."""

    request_id: int
    action_id: ActionID


@dataclass(frozen=True, slots=True)
class DayEnvironment:
    """We use this class to represent the simulated environment, including information hidden from the router."""

    scenario_id: str
    seed: int
    evaluation_end_s: float
    actual_carbon: tuple[ActualCarbonBin, ...]
    forecasts: tuple[CarbonForecastBin, ...]
    initial_availability: tuple[SiteAvailability, ...]
    mixture_choices: tuple[MixtureChoice, ...]


@dataclass(frozen=True, slots=True)
class ResourceDemand:
    """We use this class to represent pure cost specification; constructing one spends no resources."""

    work_units: float
    duration_s: float
    active_power_watts: float

    def __post_init__(self) -> None:
        for name in ("work_units", "duration_s", "active_power_watts"):
            _number(getattr(self, name), name)

    @property
    def energy_joules(self) -> float:
        return self.active_power_watts * self.duration_s

    @property
    def energy_kwh(self) -> float:
        return joules_to_kwh(self.energy_joules)


@dataclass(frozen=True, slots=True)
class ResourceUsage:
    """We use this class to represent calculated work, electricity and emissions for an operation."""

    work_units: float
    duration_s: float
    active_power_watts: float
    energy_joules: float
    energy_kwh: float
    emissions_gco2: float


@dataclass(frozen=True, slots=True)
class AttemptTiming:
    """We use this class to represent times for generation, communication and response checking."""

    earliest_inference_start_s: float
    inference_start_s: float
    inference_end_s: float
    response_ready_s: float
    final_completion_s: float
    waiting_s: float
    end_to_end_s: float


def joules_to_kwh(energy_joules: float) -> float:
    _number(energy_joules, "energy_joules")
    return energy_joules / 3_600_000


def action_resources(request: PublicRequest, action: ActionProfile) -> ResourceDemand:
    """We scale work and generation time by request size; power stays fixed."""
    return ResourceDemand(action.work_per_size * request.size,
                          action.seconds_per_size * request.size,
                          action.active_power_watts)


def control_resources(limits: PolicyLimits, kind: str) -> ResourceDemand:
    if kind not in ("routing", "checking"):
        raise ValueError("Control kind must be routing or checking")
    profile = limits.router if kind == "routing" else limits.checker
    return ResourceDemand(profile.work_units, profile.duration_s, profile.active_power_watts)


def communication_delays(site: SiteProfile) -> tuple[float, float]:
    """We split round-trip communication delay equally before and after generation."""
    half = site.communication_round_trip_s / 2
    return half, half


def attempt_timing(
    request: PublicRequest, action: ActionProfile, site: SiteProfile, *,
    dispatch_completed_s: float, inference_start_s: float,
    checker: ControlProfile | None = None,
) -> AttemptTiming:
    """We calculate generation, communication and checking times.
    
    Response time starts at the original arrival, including for a second attempt.
    Capacity and deadline limits are checked separately."""
    _number(dispatch_completed_s, "dispatch_completed_s")
    _number(inference_start_s, "inference_start_s")
    if dispatch_completed_s < request.arrival_time_s:
        raise ValueError("Dispatch cannot complete before arrival")
    if action.action_id not in site.eligible_actions:
        raise ValueError("Action is not eligible at this site")
    if checker is not None and type(checker) is not ControlProfile:
        raise TypeError("checker must be a ControlProfile or None")
    outward, inward = communication_delays(site)
    earliest = dispatch_completed_s + outward
    if inference_start_s < earliest:
        raise ValueError("Inference starts before outward communication completes")
    end = inference_start_s + action_resources(request, action).duration_s
    ready = end + inward
    final = ready + (checker.duration_s if checker is not None else 0.0)
    return AttemptTiming(earliest, inference_start_s, end, ready, final,
                         inference_start_s - earliest, final - request.arrival_time_s)


def _carbon_segments(rows: tuple, site_id: SiteID) -> tuple:
    """We check that a site has one consistent forecast without overlapping intervals."""
    if site_id not in get_args(SiteID):
        raise ValueError("Unknown carbon site")
    segments = tuple(sorted((row for row in rows if row.site_id == site_id),
                            key=lambda row: row.start_s))
    previous_end = -1.0
    for row in segments:
        for name in ("start_s", "end_s", "intensity_gco2_per_kwh"):
            _number(getattr(row, name), f"carbon {name}")
        if row.end_s <= row.start_s or row.start_s < previous_end:
            raise ValueError("Carbon bins must have positive lengths and no overlaps")
        previous_end = row.end_s
    return segments


def _integrate_carbon(
    power_watts: float, start_s: float, end_s: float,
    segments: tuple, observation: CarbonObservation | None = None,
) -> float:
    """We calculate emissions across carbon intervals; report missing values as errors."""
    for value, name in ((power_watts, "power_watts"), (start_s, "start_s"), (end_s, "end_s")):
        _number(value, name)
    if end_s < start_s:
        raise ValueError("Operation ends before it starts")
    cursor = start_s
    contributions = []
    # We replace the current interval forecast when an observation is available.
    first = bisect_right(segments, start_s, key=lambda row: row.end_s)
    for index in range(first, len(segments)):
        row = segments[index]
        if cursor >= end_s:
            break
        if row.end_s <= cursor:
            continue
        if row.start_s > cursor:
            raise ValueError("Carbon inputs do not cover the entire operation interval")
        stop = min(end_s, row.end_s)
        boundaries = [cursor, stop]
        if observation is not None:
            boundaries.extend(t for t in (observation.start_s, observation.end_s)
                              if cursor < t < stop)
        boundaries.sort()
        for left, right in zip(boundaries, boundaries[1:]):
            intensity = row.intensity_gco2_per_kwh
            if observation is not None and observation.start_s <= left < observation.end_s:
                intensity = observation.intensity_gco2_per_kwh
            contributions.append(power_watts * (right - left) * intensity / 3_600_000)
        cursor = stop
    if cursor < end_s:
        raise ValueError("Carbon inputs do not cover the entire operation interval")
    return math.fsum(contributions)


def actual_emissions_gco2(
    power_watts: float, start_s: float, end_s: float, *,
    site_id: SiteID, actual_carbon: tuple[ActualCarbonBin, ...],
) -> float:
    """We calculate emissions from actual carbon intensities after execution."""
    rows = _record_tuple(actual_carbon, ActualCarbonBin, "actual_carbon")
    return _integrate_carbon(power_watts, start_s, end_s, _carbon_segments(rows, site_id))


def forecast_emissions_gco2(
    power_watts: float, start_s: float, end_s: float, *, site_id: SiteID,
    now_s: float, forecasts: tuple[CarbonForecastBin, ...],
    current_carbon: tuple[CarbonObservation, ...] = (),
) -> float:
    """We estimate emissions from issued forecasts and current observations.
    
    A current observation replaces that interval only; future intervals retain
    their forecasts. Each site must have a consistent, non-overlapping forecast."""
    _number(now_s, "now_s")
    _number(start_s, "start_s")
    if start_s < now_s:
        raise ValueError("A decision estimate cannot start before the decision time")
    rows = _record_tuple(forecasts, CarbonForecastBin, "forecasts")
    observations = _record_tuple(current_carbon, CarbonObservation, "current_carbon")
    for row in rows:
        _number(row.issued_at_s, "issued_at_s")
        if row.issued_at_s > now_s:
            raise ValueError("Forecast was not yet issued")
    observed_sites = set()
    for row in observations:
        for name in ("start_s", "end_s", "observed_at_s", "intensity_gco2_per_kwh"):
            _number(getattr(row, name), name)
        if (row.site_id not in get_args(SiteID) or row.site_id in observed_sites
                or not row.start_s <= row.observed_at_s <= now_s < row.end_s):
            raise ValueError("Expected at most one current-bin observation per site")
        observed_sites.add(row.site_id)
    observation = next((row for row in observations if row.site_id == site_id), None)
    return _integrate_carbon(power_watts, start_s, end_s,
                             _carbon_segments(rows, site_id), observation)


def _resource_usage(demand: ResourceDemand, emissions_gco2: float) -> ResourceUsage:
    return ResourceUsage(demand.work_units, demand.duration_s, demand.active_power_watts,
                         demand.energy_joules, demand.energy_kwh, emissions_gco2)


def actual_resource_usage(
    demand: ResourceDemand, *, site_id: SiteID, start_s: float,
    actual_carbon: tuple[ActualCarbonBin, ...],
) -> ResourceUsage:
    """We calculate interval costs. The simulator charges them only when the operation runs."""
    return _resource_usage(demand, actual_emissions_gco2(
        demand.active_power_watts, start_s, start_s + demand.duration_s,
        site_id=site_id, actual_carbon=actual_carbon))


def forecast_resource_usage(
    demand: ResourceDemand, *, site_id: SiteID, start_s: float, now_s: float,
    forecasts: tuple[CarbonForecastBin, ...],
    current_carbon: tuple[CarbonObservation, ...] = (),
) -> ResourceUsage:
    return _resource_usage(demand, forecast_emissions_gco2(
        demand.active_power_watts, start_s, start_s + demand.duration_s,
        site_id=site_id, now_s=now_s, forecasts=forecasts, current_carbon=current_carbon))


def actual_control_usage(
    limits: PolicyLimits, kind: str, *, start_s: float,
    actual_carbon: tuple[ActualCarbonBin, ...],
) -> ResourceUsage:
    """We run routing and checking at the configured site, outside inference-server capacity."""
    return actual_resource_usage(control_resources(limits, kind),
                                 site_id=limits.control_site_id, start_s=start_s,
                                 actual_carbon=actual_carbon)


def forecast_control_usage(
    limits: PolicyLimits, kind: str, *, start_s: float, now_s: float,
    forecasts: tuple[CarbonForecastBin, ...],
    current_carbon: tuple[CarbonObservation, ...] = (),
) -> ResourceUsage:
    return forecast_resource_usage(control_resources(limits, kind),
                                   site_id=limits.control_site_id, start_s=start_s,
                                   now_s=now_s, forecasts=forecasts,
                                   current_carbon=current_carbon)


# We allow for rounding in work calculations; this does not add capacity.
_WORK_TOLERANCE = 1e-12


def remaining_work_units(progress: RequestProgress, limits: PolicyLimits) -> float:
    total = math.fsum((progress.spent_work_units, progress.earmarked_work_units))
    if total > limits.max_work_units + _WORK_TOLERANCE:
        raise ValueError("Spent/earmarked work exceeds the request budget")
    remaining = limits.max_work_units - total
    return remaining if remaining > _WORK_TOLERANCE else 0.0


def spend_work(
    progress: RequestProgress, limits: PolicyLimits, work_units: float, *,
    from_earmark: bool = False,
) -> RequestProgress:
    """We record work spent on executed operations, including failed attempts.
    
    Reserved work becomes spent when an operation runs. Other operations can
    use only the unreserved budget."""
    _number(work_units, "work_units")
    if type(from_earmark) is not bool:
        raise TypeError("from_earmark must be a bool")
    available = remaining_work_units(progress, limits)
    if from_earmark:
        available = progress.earmarked_work_units
    if work_units > available + _WORK_TOLERANCE:
        raise ValueError("Operation exceeds available work budget")
    amount = min(work_units, available)
    return replace(progress,
                   spent_work_units=min(limits.max_work_units,
                                        math.fsum((progress.spent_work_units, amount))),
                   earmarked_work_units=(max(0.0, progress.earmarked_work_units - amount)
                                         if from_earmark else progress.earmarked_work_units))


def earmark_work(
    progress: RequestProgress, limits: PolicyLimits, work_units: float, *,
    reservation_id: int,
) -> RequestProgress:
    """We reserve work for the selected generation and response check."""
    _number(work_units, "work_units")
    if type(reservation_id) is not int or reservation_id < 0 or work_units == 0:
        raise ValueError("Earmarking needs a reservation ID and positive work")
    if progress.pending_reservation_id is not None or progress.earmarked_work_units != 0:
        raise ValueError("A request already has earmarked/pending work")
    available = remaining_work_units(progress, limits)
    if work_units > available + _WORK_TOLERANCE:
        raise ValueError("Reservation exceeds available work budget")
    return replace(progress, earmarked_work_units=min(work_units, available),
                   pending_reservation_id=reservation_id)


def release_earmarked_work(progress: RequestProgress, *, reservation_id: int) -> RequestProgress:
    """We release unused reserved work or clear a completed reservation.
    
    Work already spent on routing, generation or checking is not refunded."""
    if type(reservation_id) is not int or reservation_id < 0 or progress.pending_reservation_id != reservation_id:
        raise ValueError("Reservation ID does not match the pending work")
    return replace(progress, earmarked_work_units=0.0, pending_reservation_id=None)


def routing_permitted(
    request: PublicRequest, progress: RequestProgress, limits: PolicyLimits, *, now_s: float,
) -> bool:
    """We check whether enough time and work remain for another routing calculation."""
    _number(now_s, "now_s")
    if request.request_id != progress.request_id or now_s < request.arrival_time_s:
        raise ValueError("Routing needs matching progress and an arrived request")
    return (remaining_work_units(progress, limits) + _WORK_TOLERANCE >= limits.router.work_units
            and now_s + limits.router.duration_s <= request.deadline_s)


class ServerCalendar:
    """We use this class to represent server reservations, sorted by start time.
    
    The calendar contains known bookings. Completed bookings can remain because
    the free-interval search skips them."""

    __slots__ = ("_site_id", "_server_id", "_entries", "_ids", "_latest_created_at_s")

    def __init__(self, site_id: SiteID, server_id: int) -> None:
        if site_id not in get_args(SiteID) or type(server_id) is not int or server_id < 0:
            raise ValueError("Calendar needs a valid site and nonnegative server ID")
        self._site_id = site_id
        self._server_id = server_id
        self._entries: list[Reservation] = []
        self._ids: set[int] = set()
        self._latest_created_at_s = 0.0

    @property
    def site_id(self) -> SiteID:
        return self._site_id

    @property
    def server_id(self) -> int:
        return self._server_id

    @property
    def reservations(self) -> tuple[Reservation, ...]:
        """We return a fixed copy of the current server bookings."""
        return tuple(self._entries)


@dataclass(frozen=True, slots=True)
class Placement:
    """We use this class to represent a possible site, server and start time for one response."""

    request_id: int
    action_id: ActionID
    site_id: SiteID
    server_id: int
    dispatch_completed_s: float
    timing: AttemptTiming


def make_server_calendars(sites: tuple[SiteProfile, ...]) -> tuple[ServerCalendar, ...]:
    """We create one empty calendar per server, following the given site and server order."""
    sites = _record_tuple(sites, SiteProfile, "sites")
    if not sites or len({site.site_id for site in sites}) != len(sites):
        raise ValueError("Calendar sites must be nonempty and unique")
    return tuple(ServerCalendar(site.site_id, server_id)
                 for site in sites for server_id in range(site.server_count))


def find_gap(
    calendar: ServerCalendar, earliest_start: float, duration: float, latest_finish: float,
) -> tuple[float, float] | None:
    """We find the earliest free interval that finishes by the deadline.
    
    Skip completed bookings with a binary search, then scan the remaining
    reservations. Generation times are not rounded to carbon intervals."""
    if type(calendar) is not ServerCalendar:
        raise TypeError("calendar must be a ServerCalendar")
    for value, name in ((earliest_start, "earliest_start"), (duration, "duration"),
                        (latest_finish, "latest_finish")):
        _number(value, name)
    if duration == 0:
        raise ValueError("Gap duration must be positive")
    candidate = earliest_start
    entries = calendar._entries
    index = bisect_right(entries, candidate, key=lambda entry: entry.end_s)
    while candidate + duration <= latest_finish:
        if index == len(entries) or candidate + duration <= entries[index].start_s:
            return candidate, candidate + duration
        candidate = max(candidate, entries[index].end_s)
        index += 1
    return None


def _calendar_map(calendars: tuple[ServerCalendar, ...]) -> dict:
    result = {}
    for calendar in calendars:
        if type(calendar) is not ServerCalendar:
            raise TypeError("Expected ServerCalendar records")
        key = (calendar.site_id, calendar.server_id)
        if key in result:
            raise ValueError("Duplicate calendar for a site/server")
        result[key] = calendar
    return result


def commit_reservation(
    calendars: tuple[ServerCalendar, ...], reservation: Reservation,
) -> None:
    """We book a server interval, rejecting overlapping reservations.
    
    Booking alone does not consume generation energy or reveal a response."""
    if type(reservation) is not Reservation:
        raise TypeError("Expected a Reservation")
    for name in ("reservation_id", "request_id", "server_id"):
        if type(getattr(reservation, name)) is not int or getattr(reservation, name) < 0:
            raise ValueError("Reservation IDs must be nonnegative integers")
    for name in ("created_at_s", "start_s", "end_s"):
        _number(getattr(reservation, name), name)
    if (reservation.action_id not in get_args(ActionID)
            or not reservation.created_at_s <= reservation.start_s < reservation.end_s):
        raise ValueError("Invalid reservation action/timing")
    by_server = _calendar_map(calendars)
    calendar = by_server.get((reservation.site_id, reservation.server_id))
    if calendar is None:
        raise ValueError("Reservation references an unknown site/server")
    if any(reservation.reservation_id in other._ids for other in by_server.values()):
        raise ValueError("Reservation ID has already been committed")
    entries = calendar._entries
    index = bisect_left(entries, reservation.start_s, key=lambda entry: entry.start_s)
    if ((index > 0 and entries[index - 1].end_s > reservation.start_s)
            or (index < len(entries) and reservation.end_s > entries[index].start_s)):
        raise ValueError("Reservation overlaps a committed inference interval")
    entries.insert(index, reservation)
    calendar._ids.add(reservation.reservation_id)
    calendar._latest_created_at_s = max(calendar._latest_created_at_s, reservation.created_at_s)


def earliest_site_placement(
    request: PublicRequest, action: ActionProfile, site: SiteProfile,
    calendars: tuple[ServerCalendar, ...], *, dispatch_completed_s: float,
    availability: SiteAvailability, checker: ControlProfile | None = None,
    not_before_s: float | None = None,
) -> Placement | None:
    """We find the earliest feasible generation at one site.
    
    Use known bookings and current availability. An optional earliest start
    allows later processing; the router compares quality, costs and other sites."""
    _number(dispatch_completed_s, "dispatch_completed_s")
    if dispatch_completed_s < request.arrival_time_s:
        raise ValueError("Dispatch cannot complete before arrival")
    if type(availability) is not SiteAvailability or availability.site_id != site.site_id:
        raise ValueError("Availability does not match the site")
    if availability.observed_at_s > dispatch_completed_s:
        raise ValueError("Availability observation is not yet known")
    if checker is not None and type(checker) is not ControlProfile:
        raise TypeError("checker must be a ControlProfile or None")
    by_server = _calendar_map(calendars)
    server_ids = {server_id for site_id, server_id in by_server if site_id == site.site_id}
    if server_ids != set(range(site.server_count)):
        raise ValueError("Calendars do not match the site's physical servers")
    if not availability.accepting_new_starts or action.action_id not in site.eligible_actions:
        return None
    if any(by_server[(site.site_id, server_id)]._latest_created_at_s > dispatch_completed_s
           for server_id in server_ids):
        raise ValueError("Calendar contains a not-yet-known reservation")
    outward, inward = communication_delays(site)
    if not_before_s is not None:
        _number(not_before_s, "not_before_s")
    earliest = max(dispatch_completed_s + outward, not_before_s or 0.0)
    check_duration = checker.duration_s if checker is not None else 0.0
    duration = action_resources(request, action).duration_s
    if earliest + duration + inward + check_duration > request.deadline_s:
        return None
    choices = []
    for server_id in range(site.server_count):
        # We first limit generation by the deadline, then check the complete timing.
        # This avoids rounding errors from subtracting overhead backwards.
        interval = find_gap(by_server[(site.site_id, server_id)], earliest, duration, request.deadline_s)
        if interval is None:
            continue
        timing = attempt_timing(request, action, site,
                                dispatch_completed_s=dispatch_completed_s,
                                inference_start_s=interval[0], checker=checker)
        if timing.final_completion_s <= request.deadline_s:
            choices.append(Placement(request.request_id, action.action_id, site.site_id,
                                     server_id, dispatch_completed_s, timing))
    return min(choices, key=lambda choice: (choice.timing.final_completion_s, choice.server_id)) if choices else None


def commit_placement(
    calendars: tuple[ServerCalendar, ...], placement: Placement, *, reservation_id: int,
) -> Reservation:
    """We book the chosen processing interval if it is still available."""
    if type(placement) is not Placement:
        raise TypeError("Expected a Placement")
    reservation = Reservation(reservation_id, placement.request_id, placement.action_id,
                              placement.site_id, placement.server_id, placement.dispatch_completed_s,
                              placement.timing.inference_start_s, placement.timing.inference_end_s)
    commit_reservation(calendars, reservation)
    return reservation


def cancel_reservation(
    calendars: tuple[ServerCalendar, ...], reservation_id: int, *, now_s: float,
) -> Reservation:
    """We cancel an unstarted booking while retaining its identifier in the record."""
    _number(now_s, "now_s")
    if type(reservation_id) is not int or reservation_id < 0:
        raise ValueError("Invalid reservation ID")
    for calendar in _calendar_map(calendars).values():
        if reservation_id not in calendar._ids:
            continue
        for index, reservation in enumerate(calendar._entries):
            if reservation.reservation_id == reservation_id:
                if not reservation.created_at_s <= now_s <= reservation.start_s:
                    raise ValueError("Only known unstarted reservations may be cancelled")
                return calendar._entries.pop(index)
    raise ValueError("No active reservation has that ID")


def choose_fixed_placement(
    view: PolicyView, calendars: tuple[ServerCalendar, ...], action_id: ActionID,
) -> Placement | None:
    """We choose the earliest delivery for the prescribed model/effort combination.
    
    Break ties using forecast emissions and fixed identifiers. These strategies
    do not use a predicted-quality target or response checking."""
    actions = {action.action_id: action for action in view.actions}
    if action_id not in actions:
        raise ValueError("Fixed action is not available")
    if view.progress.pending_reservation_id is not None or view.progress.completed_attempts:
        raise ValueError("A fixed request may not launch another/concurrent attempt")
    demand = action_resources(view.request, actions[action_id])
    if demand.work_units > view.remaining_work_units + _WORK_TOLERANCE:
        return None
    availability = {item.site_id: item for item in view.availability}
    choices = []
    for site_index, site in enumerate(view.sites):
        placement = earliest_site_placement(view.request, actions[action_id], site, calendars,
                                            dispatch_completed_s=view.now_s,
                                            availability=availability[site.site_id])
        if placement is not None:
            predicted = forecast_resource_usage(
                demand, site_id=site.site_id, start_s=placement.timing.inference_start_s,
                now_s=view.now_s, forecasts=view.forecasts, current_carbon=view.current_carbon)
            choices.append(((placement.timing.final_completion_s, predicted.emissions_gco2,
                             site_index, placement.server_id, placement.timing.inference_start_s), placement))
    return min(choices, key=lambda item: item[0])[1] if choices else None


@dataclass(frozen=True, slots=True)
class AdaptiveCandidate:
    """We use this class to represent a feasible generation and response check, with predicted costs."""

    placement: Placement
    predicted_success: float
    inference: ResourceUsage
    checking: ResourceUsage
    required_work_units: float = field(init=False)
    predicted_incremental_emissions_gco2: float = field(init=False)

    def __post_init__(self) -> None:
        if type(self.placement) is not Placement:
            raise TypeError("Candidate needs a Placement")
        if self.placement.action_id not in get_args(ActionID) or self.placement.site_id not in get_args(SiteID):
            raise ValueError("Unknown candidate action/site")
        _probability(self.predicted_success, "candidate success probability")
        for usage in (self.inference, self.checking):
            if type(usage) is not ResourceUsage:
                raise TypeError("Candidate resources must be ResourceUsage records")
            for name in ("work_units", "duration_s", "active_power_watts", "energy_joules", "energy_kwh", "emissions_gco2"):
                _number(getattr(usage, name), f"candidate {name}")
        object.__setattr__(self, "required_work_units", math.fsum((self.inference.work_units, self.checking.work_units)))
        object.__setattr__(self, "predicted_incremental_emissions_gco2",
                           math.fsum((self.inference.emissions_gco2, self.checking.emissions_gco2)))


@dataclass(frozen=True, slots=True)
class ActionNomination:
    """We use this class to represent audit of one allowed action, including its alternative site placements."""

    action_id: ActionID
    predicted_success: float
    required_work_units: float
    site_candidates: tuple[AdaptiveCandidate, ...]
    nominee: AdaptiveCandidate | None
    exclusion_reason: str | None = None
    evaluated_candidate_count: int = 0


InitialSelection = Literal["qualified", "best_effort", "infeasible"]


@dataclass(frozen=True, slots=True)
class InitialRoutingDecision:
    """We use this class to represent recorded routing decision before any response is generated."""

    request_id: int
    decision_time_s: float
    quality_floor: float
    remaining_work_units: float
    nominations: tuple[ActionNomination, ...]
    selection: InitialSelection
    chosen: AdaptiveCandidate | None
    predicted_quality_unmet: bool


_EMISSIONS_TIE_TOLERANCE_GCO2 = 1e-10


def _minimum_carbon_ties(rows):
    minimum = min(row.predicted_incremental_emissions_gco2 for row in rows)
    return [row for row in rows if row.predicted_incremental_emissions_gco2 <= minimum + _EMISSIONS_TIE_TOLERANCE_GCO2]


def select_adaptive_candidate(candidates, *, quality_floor: float) -> tuple[AdaptiveCandidate | None, InitialSelection]:
    """We compare feasible model/effort choices using the quality target and fallback rule."""
    rows = _record_tuple(candidates, AdaptiveCandidate, "adaptive candidates")
    _probability(quality_floor, "quality floor")
    if (len({row.placement.action_id for row in rows}) != len(rows)
            or len({row.placement.request_id for row in rows}) > 1):
        raise ValueError("Selection needs unique action nominees for one request")
    if not rows:
        return None, "infeasible"
    action_order = {key: index for index, key in enumerate(get_args(ActionID))}
    site_order = {key: index for index, key in enumerate(get_args(SiteID))}

    def stable_ids(row):
        placement = row.placement
        return (action_order[placement.action_id], site_order[placement.site_id],
                placement.server_id, placement.timing.inference_start_s)

    qualified = [row for row in rows if row.predicted_success >= quality_floor]
    if qualified:
        return min(_minimum_carbon_ties(qualified), key=lambda row: (
                   row.placement.timing.final_completion_s, *stable_ids(row))), "qualified"
    best_probability = max(row.predicted_success for row in rows)
    best = [row for row in rows if row.predicted_success == best_probability]
    earliest = min(row.placement.timing.final_completion_s for row in best)
    best = [row for row in best if row.placement.timing.final_completion_s == earliest]
    return min(_minimum_carbon_ties(best), key=stable_ids), "best_effort"


def choose_initial_action(view: PolicyView, calendars: tuple[ServerCalendar, ...], *,
                          placement_mode: str = "per_action_earliest_completion") -> InitialRoutingDecision:
    """We choose a feasible model, effort, site and start time.
    
    The selected mode determines which locations and times are compared.
    Generation and checking must fit the remaining time and work. The routing
    calculation has already been charged, so it is excluded from this ranking."""
    if type(view) is not PolicyView:
        raise TypeError("Initial routing requires a PolicyView")
    progress, limits = view.progress, view.limits
    if (progress.pending_reservation_id is not None or progress.earmarked_work_units != 0
            or progress.completed_attempts or progress.checks):
        raise ValueError("Initial selection cannot launch another/concurrent attempt")
    return _choose_immediate_action(view, calendars, placement_mode=placement_mode)


def choose_recovery_action(view: PolicyView, calendars: tuple[ServerCalendar, ...], *,
                           placement_mode: str = "per_action_earliest_completion") -> InitialRoutingDecision:
    """We apply the selection rule to unused choices with higher stored predictions."""
    if type(view) is not PolicyView:
        raise TypeError("Recovery requires a PolicyView")
    progress = view.progress
    if (progress.pending_reservation_id is not None or progress.earmarked_work_units != 0
            or len(progress.completed_attempts) != 1 or view.limits.max_attempts != 2
            or len(progress.checks) != 1 or progress.checks[0].passed):
        raise ValueError("Recovery requires exactly one completed response and failed paid check")
    minimum_spent = math.fsum((progress.completed_attempts[0].work_units, view.limits.checker.work_units,
                              2*view.limits.router.work_units))
    if (view.now_s < progress.checks[0].completed_at_s + view.limits.router.duration_s
            or progress.spent_work_units + _WORK_TOLERANCE < minimum_spent):
        raise ValueError("Recovery selection requires its completed paid dispatch")
    return _choose_immediate_action(view, calendars, recovery=True, placement_mode=placement_mode)


def _choose_immediate_action(view: PolicyView, calendars: tuple[ServerCalendar, ...], *, recovery: bool = False,
                             placement_mode: str = "per_action_earliest_completion") -> InitialRoutingDecision:
    if placement_mode not in ("per_action_earliest_completion", "site_earliest_carbon", "flexible_carbon_bins"):
        raise ValueError("Unknown adaptive placement mode")
    progress, limits = view.progress, view.limits
    if (progress.spent_work_units + _WORK_TOLERANCE < limits.router.work_units
            or view.now_s < view.request.arrival_time_s + limits.router.duration_s):
        raise ValueError("Initial selection requires an already-charged completed dispatch")
    actions = {row.action_id: row for row in view.actions}
    sites = {row.site_id: row for row in view.sites}
    predictions = {row.action_id: row.probability for row in view.predictions}
    if set(predictions) != set(actions):
        raise ValueError("Exactly one cached prediction per allowed action is required")
    if set(_calendar_map(calendars)) != {(site.site_id, server) for site in view.sites for server in range(site.server_count)}:
        raise ValueError("Calendars must match the view's physical server inventory")
    availability = {row.site_id: row for row in view.availability}
    site_order = {key: index for index, key in enumerate(get_args(SiteID))}
    # We prepare forecasts once per decision and check coverage for each interval.
    forecast_emissions_gco2(0.0, view.now_s, view.now_s, site_id=limits.control_site_id,
                           now_s=view.now_s, forecasts=view.forecasts, current_carbon=view.current_carbon)
    segments = {site_id: _carbon_segments(view.forecasts, site_id) for site_id in sites}
    observations = {row.site_id: row for row in view.current_carbon}
    checking_demand = control_resources(limits, "checking")

    def price(demand, site_id, start_s):
        return _resource_usage(demand, _integrate_carbon(demand.active_power_watts, start_s,
            start_s + demand.duration_s, segments[site_id], observations.get(site_id)))

    nominations = []
    for action_id in get_args(ActionID):
        if action_id not in actions:
            continue
        demand = action_resources(view.request, actions[action_id])
        required = math.fsum((demand.work_units, limits.checker.work_units))
        if recovery:
            initial_action = progress.completed_attempts[0].action_id
            if action_id == initial_action or predictions[action_id] <= predictions[initial_action]:
                reason = "already_executed_action" if action_id == initial_action else "not_strictly_higher_predicted_quality"
                nominations.append(ActionNomination(action_id, predictions[action_id], required, (), None, reason))
                continue
        if required > view.remaining_work_units + _WORK_TOLERANCE:
            nominations.append(ActionNomination(action_id, predictions[action_id], required, (), None,
                                                 "insufficient_work_for_inference_and_check"))
            continue
        candidates = []
        for site_id in get_args(SiteID):
            if site_id not in sites:
                continue
            last_start = min(view.request.deadline_s, view.now_s + limits.max_lookahead_s)
            anchors = [view.now_s]
            if placement_mode == "flexible_carbon_bins":
                boundary = (math.floor(view.now_s / limits.carbon_bin_s) + 1) * limits.carbon_bin_s
                while boundary <= last_start:
                    anchors.append(boundary)
                    boundary += limits.carbon_bin_s
            seen = set()
            for anchor in anchors:
                placement = earliest_site_placement(view.request, actions[action_id], sites[site_id], calendars,
                                                    dispatch_completed_s=view.now_s,
                                                    availability=availability[site_id], checker=limits.checker,
                                                    not_before_s=anchor)
                if placement is None or placement.timing.inference_start_s > last_start:
                    continue
                key = (placement.server_id, placement.timing.inference_start_s, placement.timing.inference_end_s)
                if key in seen:
                    continue
                seen.add(key)
                inference = price(demand, site_id, placement.timing.inference_start_s)
                checking = price(checking_demand, limits.control_site_id, placement.timing.response_ready_s)
                candidates.append(AdaptiveCandidate(placement, predictions[action_id], inference, checking))
        nominee = None
        if candidates:
            # We treat costs within the tolerance as equal.
            if placement_mode != "per_action_earliest_completion" and predictions[action_id] >= limits.quality_floor:
                tied = _minimum_carbon_ties(candidates)
            else:
                earliest = min(row.placement.timing.final_completion_s for row in candidates)
                tied = _minimum_carbon_ties([row for row in candidates if row.placement.timing.final_completion_s == earliest])
            nominee = min(tied, key=lambda row: (row.placement.timing.final_completion_s,
                site_order[row.placement.site_id], row.placement.server_id, row.placement.timing.inference_start_s))
        nominations.append(ActionNomination(action_id, predictions[action_id], required, tuple(candidates), nominee,
                                             None if nominee is not None else "no_on_time_available_eligible_slot",
                                             len(candidates)))
    chosen, selection = select_adaptive_candidate(
        tuple(row.nominee for row in nominations if row.nominee is not None), quality_floor=limits.quality_floor)
    return InitialRoutingDecision(view.request.request_id, view.now_s, limits.quality_floor,
                                  view.remaining_work_units, tuple(nominations), selection, chosen,
                                  progress.predicted_quality_unmet or selection == "best_effort")


@dataclass(frozen=True, slots=True)
class EventRecord:
    """We use this class to represent a simulation event and its time."""

    time_s: float
    kind: str
    request_id: int | None = None
    state: str | None = None
    operation_id: int | None = None
    reservation_id: int | None = None
    attempt_id: int | None = None
    site_id: SiteID | None = None
    detail: str = ""


@dataclass(frozen=True, slots=True)
class SimulationLogs:
    """We use this class to represent execution records for one strategy. Quality is evaluated afterwards."""

    policy_id: str
    scenario_id: str
    seed: int
    requests: tuple[PublicRequest, ...]
    outcomes: tuple[RequestOutcome, ...]
    attempts: tuple[AttemptRecord, ...]
    controls: tuple[ControlOperation, ...]
    reservations: tuple[Reservation, ...]
    cancelled_reservation_ids: tuple[int, ...]
    events: tuple[EventRecord, ...]
    final_progress: tuple[RequestProgress, ...]
    checks: tuple[CheckObservation, ...] = ()
    decisions: tuple["RoutingDecisionRecord", ...] = ()


@dataclass(frozen=True, slots=True)
class RoutingDecisionRecord:
    operation_id: int
    phase: Literal["initial", "recovery"]
    decision: InitialRoutingDecision


@dataclass(frozen=True, slots=True)
class CheckingSignal:
    """We use this class to represent simulated checking score, without the hidden acceptability label."""

    request_id: int
    action_id: ActionID
    score: float

    def __post_init__(self) -> None:
        if type(self.request_id) is not int or self.request_id < 0 or self.action_id not in get_args(ActionID):
            raise ValueError("Invalid checking signal request/action")
        _probability(self.score, "checking signal")


def checking_signals_from_truth(hidden_bank) -> tuple[CheckingSignal, ...]:
    """We prepare checking scores without exposing hidden labels to the router."""
    rows = _record_tuple(hidden_bank, HiddenRequestTruth, "signal source")
    return tuple(CheckingSignal(row.request_id, outcome.action_id, outcome.checking_score)
                 for row in rows for outcome in row.outcomes)


@dataclass(slots=True)
class _RequestState:
    request: PublicRequest
    progress: RequestProgress
    phase: str = "not_arrived"
    action_id: ActionID | None = None
    placement: Placement | None = None
    operation_id: int | None = None
    routing_start_s: float | None = None
    attempt_id: int | None = None
    attempt: AttemptRecord | None = None
    predictions: tuple[SuccessPrediction, ...] = ()


def simulate_fixed(
    public_requests: tuple[PublicRequest, ...], environment: DayEnvironment,
    policy_id: str, config: dict, *, availability_changes: tuple[SiteAvailability, ...] = (),
) -> SimulationLogs:
    """We run a fixed strategy in continuous time.
    
    The simulator manages arrivals, carbon and outages. The router sees only
    information available at the decision time. During an outage, running jobs
    finish and unstarted bookings are cancelled."""
    return _simulate_policy(public_requests, environment, policy_id, config, availability_changes=availability_changes)


def simulate_adaptive(public_requests, environment, policy_id, config, *, pre_answer, checker,
                      checking_signals, availability_changes=(), retain_candidate_alternatives=True) -> SimulationLogs:
    """We run adaptive routing, revealing each score only after its response check."""
    if type(pre_answer) is not PreAnswerEstimators or type(checker) is not ResponseQualityEstimator:
        raise TypeError("Adaptive execution requires the two frozen fitted estimators")
    return _simulate_policy(public_requests, environment, policy_id, config, availability_changes=availability_changes,
                            pre_answer=pre_answer, checker=checker, checking_signals=checking_signals,
                            retain_candidate_alternatives=retain_candidate_alternatives)


def _simulate_policy(public_requests, environment, policy_id, config, *, availability_changes=(),
                     pre_answer=None, checker=None, checking_signals=(), retain_candidate_alternatives=True) -> SimulationLogs:
    adaptive = pre_answer is not None
    requests = _record_tuple(public_requests, PublicRequest, "public_requests")
    requests = tuple(sorted(requests, key=lambda row: (row.arrival_time_s, row.request_id)))
    if len({row.request_id for row in requests}) != len(requests):
        raise ValueError("Duplicate request ID")
    if type(environment) is not DayEnvironment:
        raise TypeError("Expected a DayEnvironment")
    _number(environment.evaluation_end_s, "evaluation_end_s")
    if any(row.deadline_s > environment.evaluation_end_s for row in requests):
        raise ValueError("Request deadline exceeds the simulated environment")
    policy = config["policies"][policy_id]
    if policy["placement"] not in config["scheduling"]["placement_modes"]:
        raise ValueError("Unknown placement mode")
    if not adaptive and policy["placement"] != "per_action_earliest_completion":
        raise ValueError("Fixed policies require immediate placement")
    if adaptive:
        if (policy["kind"] != "adaptive" or policy["checking"] is not True
                or config["routing"]["max_executed_attempts"] != 2 or config["routing"]["allow_repeated_action"]
                or config["estimators"]["online_refit"] or not config["estimators"]["frozen_during_stress"]):
            raise ValueError("Adaptive execution requires checks, two distinct attempts and frozen estimators")
    elif policy["kind"] not in ("fixed", "fixed_mixture") or policy["checking"]:
        raise ValueError("simulate_fixed supports only unchecked fixed policies")
    if (not config["routing"]["charge_unsuccessful_search"] or config["routing"]["reset_deadline"]
            or config["information_rules"]["fixed_policies_receive_checks"]):
        raise ValueError("Fixed simulation requires charged searches, original deadlines and no fixed-policy checks")
    if policy["kind"] == "fixed_mixture" and not policy["draw_once_per_request"]:
        raise ValueError("Mixture choices must be retained per request")
    actions, sites, limits = public_profiles_from_config(config)
    action_map = {row.action_id: row for row in actions}
    site_map = {row.site_id: row for row in sites}
    signals = _record_tuple(checking_signals, CheckingSignal, "checking_signals")
    signal_map = {(row.request_id, row.action_id): row.score for row in signals}
    if adaptive and (len(signal_map) != len(signals) or set(signal_map) != {
            (row.request_id, action.action_id) for row in requests for action in actions}):
        raise ValueError("Exactly one potential checking signal per request/action is required")
    if policy["kind"] == "fixed" and policy["action"] not in action_map:
        raise ValueError("Unknown prescribed action")
    choices = {row.request_id: row.action_id for row in environment.mixture_choices}
    if policy["kind"] == "fixed_mixture":
        if (len(choices) != len(environment.mixture_choices) or set(choices) != {row.request_id for row in requests}
                or any(action not in policy["action_probabilities"] or action not in action_map
                       for action in choices.values())):
            raise ValueError("Mixture needs one valid pre-generated choice per request")
    availability = {row.site_id: row for row in environment.initial_availability}
    if (len(availability) != len(environment.initial_availability) or set(availability) != set(site_map)
            or any(row.observed_at_s != 0.0 for row in availability.values())):
        raise ValueError("Exactly one midnight initial availability per site is required")
    changes = _record_tuple(availability_changes, SiteAvailability, "availability_changes")
    if (len({(row.site_id, row.observed_at_s) for row in changes}) != len(changes)
            or any(row.site_id not in site_map or row.observed_at_s > environment.evaluation_end_s for row in changes)):
        raise ValueError("Invalid/duplicate availability change")
    # We use the event order defined in config.json for fixed strategies.
    event_groups = ("inference_completions", "carbon_and_availability_changes",
                    "answer_returns_and_check_completions", "routing_completions",
                    "redispatch_triggers_and_arrivals", "inference_starts")
    if tuple(config["ordering"]["event_priority"]) != event_groups:
        raise ValueError("Unsupported event priority convention")
    priorities = {name: index for index, name in enumerate(event_groups)}
    calendars = make_server_calendars(sites)
    states = {row.request_id: _RequestState(row, RequestProgress(row.request_id)) for row in requests}
    current_carbon = {}
    active_reservations = {}
    reservations, attempts, controls, outcomes, cancelled, events, checks, decisions = [], [], [], [], [], [], [], []
    queue = []
    sequence = next_operation_id = next_reservation_id = next_attempt_id = 0
    now = 0.0

    def push(time_s, group, kind, request_id=None, payload=None):
        nonlocal sequence
        _number(time_s, "event time")
        if not now <= time_s <= environment.evaluation_end_s:
            raise ValueError("Event outside current clock/environment horizon")
        request = states[request_id].request if request_id is not None else None
        heapq.heappush(queue, (time_s, priorities[group],
                              request.arrival_time_s if request is not None else -1.0,
                              request_id if request_id is not None else -1,
                              sequence, kind, request_id, payload))
        sequence += 1

    def trace(kind, state=None, **fields):
        events.append(EventRecord(now, kind,
                                  request_id=state.request.request_id if state is not None else None,
                                  state=state.phase if state is not None else None, **fields))

    def finish_unserved(state, reason):
        if state.phase == "finished" or state.progress.pending_reservation_id is not None:
            raise RuntimeError("Invalid/duplicate request finalisation")
        state.phase = "finished"
        outcomes.append(RequestOutcome(state.request.request_id, now, "unserved", None, None,
                                       predicted_quality_unmet=state.progress.predicted_quality_unmet, reason=reason))
        trace("request_unserved", state, detail=reason)

    def finish_response(state, status, reason):
        if not state.progress.completed_attempts or state.progress.pending_reservation_id is not None:
            raise RuntimeError("Cannot finalise a missing/pending response")
        final = state.progress.completed_attempts[-1]
        state.phase = "finished"
        outcomes.append(RequestOutcome(state.request.request_id, now, status, final.attempt_id, now,
                        predicted_quality_unmet=state.progress.predicted_quality_unmet, reason=reason))
        trace("request_finalised", state, attempt_id=final.attempt_id, detail=reason)

    def start_routing(state):
        nonlocal next_operation_id
        if state.phase != "ready":
            raise RuntimeError("Concurrent/duplicate routing trigger")
        if not routing_permitted(state.request, state.progress, limits, now_s=now):
            if adaptive and state.progress.completed_attempts:
                finish_response(state, "flagged", "recovery_routing_guard")
            else:
                finish_unserved(state, "routing_guard")
            return
        state.progress = spend_work(state.progress, limits, limits.router.work_units)
        state.phase = "routing"
        state.operation_id = next_operation_id
        next_operation_id += 1
        state.routing_start_s = now
        trace("routing_started", state, operation_id=state.operation_id)
        push(now + limits.router.duration_s, "routing_completions", "routing_complete",
             state.request.request_id, state.operation_id)

    def cancel_pending(state):
        reservation_id = state.progress.pending_reservation_id
        reservation = cancel_reservation(calendars, reservation_id, now_s=now)
        del active_reservations[reservation_id]
        cancelled.append(reservation_id)
        state.progress = release_earmarked_work(state.progress, reservation_id=reservation_id)
        state.placement = None
        state.phase = "ready"
        trace("reservation_cancelled", state, reservation_id=reservation_id, site_id=reservation.site_id)
        push(now, "redispatch_triggers_and_arrivals", "redispatch", state.request.request_id)

    for row in environment.actual_carbon:
        if type(row) is not ActualCarbonBin or row.site_id not in site_map:
            raise ValueError("Invalid actual carbon record")
        push(row.start_s, "carbon_and_availability_changes", "carbon_change", payload=row)
    for row in changes:
        push(row.observed_at_s, "carbon_and_availability_changes", "availability_change", payload=row)
    for request in requests:
        push(request.arrival_time_s, "redispatch_triggers_and_arrivals", "arrival", request.request_id)

    while queue:
        now, _, _, _, _, kind, request_id, payload = heapq.heappop(queue)
        state = states[request_id] if request_id is not None else None
        if kind == "carbon_change":
            current_carbon[payload.site_id] = CarbonObservation(
                payload.site_id, payload.start_s, payload.end_s, payload.intensity_gco2_per_kwh, now)
            trace("carbon_observed", site_id=payload.site_id)
        elif kind == "availability_change":
            availability[payload.site_id] = payload
            trace("availability_observed", site_id=payload.site_id,
                  detail="available" if payload.accepting_new_starts else "unavailable")
            if not payload.accepting_new_starts:
                affected = [states[row.request_id] for row in active_reservations.values()
                            if row.site_id == payload.site_id and states[row.request_id].phase == "reserved"]
                for affected_state in sorted(affected, key=lambda item: (item.request.arrival_time_s, item.request.request_id)):
                    cancel_pending(affected_state)
        elif kind == "arrival":
            if state.phase != "not_arrived":
                raise RuntimeError("Duplicate arrival")
            state.phase = "ready"
            if adaptive:
                state.predictions = tuple(SuccessPrediction(action.action_id, predict_success(state.request, action.action_id, pre_answer))
                                          for action in actions)
            else:
                state.action_id = policy["action"] if policy["kind"] == "fixed" else choices[request_id]
            trace("request_arrived", state, detail="adaptive" if adaptive else state.action_id)
            start_routing(state)
        elif kind == "redispatch":
            trace("redispatch_triggered", state)
            start_routing(state)
        elif kind == "routing_complete":
            if state.phase != "routing" or state.operation_id != payload:
                raise RuntimeError("Invalid routing completion")
            usage = actual_control_usage(limits, "routing", start_s=state.routing_start_s,
                                         actual_carbon=environment.actual_carbon)
            controls.append(ControlOperation(payload, request_id, "routing", limits.control_site_id,
                                              state.routing_start_s, now, usage.active_power_watts,
                                              usage.work_units, usage.energy_kwh, usage.emissions_gco2))
            trace("routing_completed", state, operation_id=payload)
            view = PolicyView(state.request, now, state.progress, limits, actions, sites,
                              tuple(availability[site.site_id] for site in sites),
                              reservations=tuple(active_reservations.values()),
                              forecasts=tuple(row for row in environment.forecasts if row.issued_at_s <= now < row.end_s),
                              current_carbon=(tuple(current_carbon[site.site_id] for site in sites
                                                    if current_carbon[site.site_id].start_s <= now < current_carbon[site.site_id].end_s)
                                              if config["environment"]["observe_current_bin"] else ()),
                              predictions=state.predictions)
            if adaptive:
                recovery = bool(state.progress.completed_attempts)
                decision = (choose_recovery_action if recovery else choose_initial_action)(
                    view, calendars, placement_mode=policy["placement"])
                recorded_decision = decision if retain_candidate_alternatives else replace(decision,
                    nominations=tuple(replace(n, site_candidates=()) for n in decision.nominations))
                decisions.append(RoutingDecisionRecord(payload, "recovery" if recovery else "initial", recorded_decision))
                state.progress = replace(state.progress, predicted_quality_unmet=decision.predicted_quality_unmet)
                placement = decision.chosen.placement if decision.chosen is not None else None
                if placement is not None:
                    state.action_id = placement.action_id
            else:
                placement = choose_fixed_placement(view, calendars, state.action_id)
            if placement is None:
                if adaptive and state.progress.completed_attempts:
                    finish_response(state, "flagged", "no_feasible_recovery")
                else:
                    finish_unserved(state, "no_feasible_adaptive_action" if adaptive else "no_feasible_fixed_action")
                continue
            demand = action_resources(state.request, action_map[state.action_id])
            required = math.fsum((demand.work_units, limits.checker.work_units)) if adaptive else demand.work_units
            progress = earmark_work(state.progress, limits, required, reservation_id=next_reservation_id)
            reservation = commit_placement(calendars, placement, reservation_id=next_reservation_id)
            next_reservation_id += 1
            reservations.append(reservation)
            active_reservations[reservation.reservation_id] = reservation
            state.progress, state.placement, state.phase = progress, placement, "reserved"
            trace("reservation_committed", state, operation_id=payload,
                  reservation_id=reservation.reservation_id, site_id=reservation.site_id)
            push(reservation.start_s, "inference_starts", "inference_start", request_id, reservation.reservation_id)
        elif kind == "inference_start":
            if state.phase != "reserved" or state.progress.pending_reservation_id != payload:
                if payload not in cancelled:
                    raise RuntimeError("Invalid inference start")
                trace("cancelled_start_skipped", state, reservation_id=payload)
                continue
            placement = state.placement
            if not availability[placement.site_id].accepting_new_starts:
                cancel_pending(state)
                continue
            if not adaptive and state.attempt_id is not None:
                raise RuntimeError("Fixed policy cannot execute a second attempt")
            if adaptive and (len(state.progress.completed_attempts) >= 2 or state.action_id in {
                    row.action_id for row in state.progress.completed_attempts}):
                raise RuntimeError("Adaptive attempts must be at most two distinct actions")
            demand = action_resources(state.request, action_map[state.action_id])
            state.progress = spend_work(state.progress, limits, demand.work_units, from_earmark=True)
            state.phase, state.attempt_id = "running", next_attempt_id
            next_attempt_id += 1
            trace("inference_started", state, reservation_id=payload,
                  attempt_id=state.attempt_id, site_id=placement.site_id)
            push(placement.timing.inference_end_s, "inference_completions", "inference_complete", request_id, payload)
        elif kind == "inference_complete":
            if state.phase != "running" or state.progress.pending_reservation_id != payload:
                raise RuntimeError("Invalid inference completion")
            placement = state.placement
            demand = action_resources(state.request, action_map[state.action_id])
            usage = actual_resource_usage(demand, site_id=placement.site_id,
                                          start_s=placement.timing.inference_start_s,
                                          actual_carbon=environment.actual_carbon)
            state.attempt = AttemptRecord(
                state.attempt_id, request_id, len(state.progress.completed_attempts)+1, state.action_id, placement.site_id, placement.server_id,
                payload, placement.timing.inference_start_s, placement.timing.inference_end_s,
                placement.timing.response_ready_s, usage.active_power_watts, usage.work_units,
                usage.energy_kwh, usage.emissions_gco2)
            del active_reservations[payload]
            state.phase = "returning"
            trace("inference_completed", state, reservation_id=payload,
                  attempt_id=state.attempt_id, site_id=placement.site_id)
            push(placement.timing.response_ready_s, "answer_returns_and_check_completions", "answer_return", request_id)
        elif kind == "answer_return":
            if state.phase != "returning":
                raise RuntimeError("Invalid/duplicate answer return")
            attempts.append(state.attempt)
            state.progress = replace(state.progress, completed_attempts=state.progress.completed_attempts+(state.attempt,))
            if adaptive:
                state.progress = spend_work(state.progress, limits, limits.checker.work_units, from_earmark=True)
                state.phase = "checking"
                state.operation_id = next_operation_id
                next_operation_id += 1
                state.routing_start_s = now
                trace("checking_started", state, operation_id=state.operation_id, attempt_id=state.attempt_id)
                push(now+limits.checker.duration_s, "answer_returns_and_check_completions", "check_complete",
                     request_id, state.operation_id)
                continue
            state.progress = release_earmarked_work(state.progress,
                                                    reservation_id=state.progress.pending_reservation_id)
            state.phase = "finished"
            outcomes.append(RequestOutcome(request_id, now, "unchecked", state.attempt_id, now,
                                            reason="fixed_response"))
            trace("answer_returned", state, attempt_id=state.attempt_id)
        elif kind == "check_complete":
            if not adaptive or state.phase != "checking" or state.operation_id != payload:
                raise RuntimeError("Invalid checking completion")
            usage = actual_control_usage(limits, "checking", start_s=state.routing_start_s,
                                         actual_carbon=environment.actual_carbon)
            controls.append(ControlOperation(payload, request_id, "checking", limits.control_site_id,
                            state.routing_start_s, now, usage.active_power_watts, usage.work_units,
                            usage.energy_kwh, usage.emissions_gco2, attempt_id=state.attempt_id))
            # We reveal the score when response checking finishes.
            score = signal_map[request_id, state.action_id]
            q_post = estimate_response_quality(state.request, state.action_id, score, checker)
            observation = CheckObservation(request_id, state.attempt_id, state.action_id, now,
                                           score, q_post, q_post >= limits.check_threshold)
            checks.append(observation)
            state.progress = replace(state.progress, checks=state.progress.checks+(observation,))
            state.progress = release_earmarked_work(state.progress, reservation_id=state.progress.pending_reservation_id)
            trace("checking_completed", state, operation_id=payload, attempt_id=state.attempt_id)
            if observation.passed:
                finish_response(state, "accepted", "check_passed")
            elif len(state.progress.completed_attempts) == 2:
                finish_response(state, "flagged", "attempt_limit")
            else:
                state.phase = "ready"
                start_routing(state)
        else:
            raise RuntimeError(f"Unknown event: {kind}")
    if (len(outcomes) != len(requests) or any(state.phase != "finished" for state in states.values())
            or active_reservations or any(state.progress.pending_reservation_id is not None
                                         or state.progress.earmarked_work_units != 0 for state in states.values())):
        raise RuntimeError("Simulation ended with unresolved/duplicate request state")
    return SimulationLogs(policy_id, environment.scenario_id, environment.seed, requests,
                           tuple(sorted(outcomes, key=lambda row: row.request_id)),
                           tuple(sorted(attempts, key=lambda row: row.attempt_id)),
                           tuple(sorted(controls, key=lambda row: row.operation_id)), tuple(reservations),
                           tuple(cancelled), tuple(events),
                           tuple(states[key].progress for key in sorted(states)), tuple(checks), tuple(decisions))


@dataclass(frozen=True, slots=True)
class RequestEvaluation:
    """We use this class to represent final quality, response time and incurred costs for one request."""

    request_id: int
    task_type: TaskType
    status: OutcomeStatus
    final_attempt_id: int | None
    final_action_id: ActionID | None
    returned: bool
    final_acceptable: bool | None
    returned_on_time: bool
    acceptable_on_time: bool
    response_latency_s: float | None
    resolution_delay_s: float
    attempt_count: int
    routing_operation_count: int
    checking_operation_count: int
    predicted_quality_unmet: bool
    inference_work_units: float
    control_work_units: float
    work_units: float
    inference_energy_kwh: float
    control_energy_kwh: float
    energy_kwh: float
    inference_emissions_gco2: float
    control_emissions_gco2: float
    emissions_gco2: float


@dataclass(frozen=True, slots=True)
class MetricSummary:
    """We use this class to represent rates name their denominator; undefined ratios/latencies are None."""

    task_type: str
    arrival_count: int
    returned_count: int
    unserved_count: int
    acceptable_count: int
    on_time_count: int
    acceptable_on_time_count: int
    deadline_failure_count: int
    coverage: float | None
    acceptable_completion_rate: float | None
    acceptable_on_time_completion_rate: float | None
    deadline_service_failure_rate: float | None
    conditional_response_quality: float | None
    mean_latency_s: float | None
    median_latency_s: float | None
    tail_latency_quantile: float
    tail_latency_s: float | None
    first_attempt_request_count: int
    second_attempt_request_count: int
    escalation_rate: float | None
    inference_attempt_count: int
    routing_operation_count: int
    checking_operation_count: int
    accepted_count: int
    flagged_count: int
    unchecked_count: int
    predicted_quality_unmet_count: int
    inference_work_units: float
    control_work_units: float
    work_units: float
    inference_energy_kwh: float
    control_energy_kwh: float
    energy_kwh: float
    inference_emissions_gco2: float
    control_emissions_gco2: float
    emissions_gco2: float
    emissions_per_arrival_gco2: float | None
    emissions_per_acceptable_on_time_gco2: float | None


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    overall: MetricSummary
    by_task: tuple[MetricSummary, ...]
    requests: tuple[RequestEvaluation, ...]


def summarise(
    logs: SimulationLogs, public_requests: tuple[PublicRequest, ...],
    hidden_bank: tuple[HiddenRequestTruth, ...], *, tail_quantile: float = 0.95,
    quantile_method: str = "linear", task_order: tuple[TaskType, ...] = get_args(TaskType),
) -> EvaluationSummary:
    """We evaluate final responses and costs after the simulation.
    
    Match each final attempt to its hidden outcome. Count all arrivals and
    executed operations, including unsuccessful service. Evaluate the final
    response even if an earlier attempt was better.
    """
    if type(logs) is not SimulationLogs:
        raise TypeError("Expected completed SimulationLogs")
    _probability(tail_quantile, "tail_quantile")
    if quantile_method != "linear":
        raise ValueError("The implemented study uses linear-interpolation quantiles")
    task_order = tuple(task_order)
    if len(task_order) != len(get_args(TaskType)) or set(task_order) != set(get_args(TaskType)):
        raise ValueError("Task order must contain each declared category exactly once")

    def indexed(records, record_type, key, name):
        records = _record_tuple(records, record_type, name)
        result = {getattr(row, key): row for row in records}
        if len(result) != len(records):
            raise ValueError(f"Duplicate {key} in {name}")
        return result

    public = indexed(public_requests, PublicRequest, "request_id", "public_requests")
    recorded = indexed(logs.requests, PublicRequest, "request_id", "logged requests")
    truth = indexed(hidden_bank, HiddenRequestTruth, "request_id", "hidden_bank")
    outcomes = indexed(logs.outcomes, RequestOutcome, "request_id", "outcomes")
    progress = indexed(logs.final_progress, RequestProgress, "request_id", "final_progress")
    if recorded != public or any(set(table) != set(public) for table in (truth, outcomes, progress)):
        raise ValueError("Public requests, logged requests, truth, outcomes and final progress must match by ID")
    attempts = indexed(logs.attempts, AttemptRecord, "attempt_id", "attempts")
    controls = indexed(logs.controls, ControlOperation, "operation_id", "controls")
    observed_checks = indexed(logs.checks, CheckObservation, "attempt_id", "checks")
    checking_operations = [row for row in controls.values() if row.kind == "checking"]
    check_controls = {row.attempt_id: row for row in checking_operations}
    if len(check_controls) != len(checking_operations) or set(check_controls) != set(observed_checks):
        raise ValueError("Each observed check needs exactly one charged checking operation")
    for attempt_id, check in observed_checks.items():
        attempt, operation = attempts.get(attempt_id), check_controls[attempt_id]
        if (attempt is None or check.request_id != attempt.request_id or check.action_id != attempt.action_id
                or operation.request_id != check.request_id or operation.start_s != attempt.response_ready_s
                or operation.end_s != check.completed_at_s):
            raise ValueError("Checking evidence must follow this executed response's paid operation")
        _probability(check.score, "observed check score")
        _probability(check.estimated_acceptance, "observed check probability")
    attempts_by_request = {key: [] for key in public}
    controls_by_request = {key: [] for key in public}
    for attempt in attempts.values():
        if attempt.request_id not in public:
            raise ValueError("Attempt references an unknown request")
        if type(attempt.attempt_id) is not int or attempt.attempt_id < 0 or type(attempt.attempt_number) is not int:
            raise ValueError("Invalid attempt ID/number")
        request = public[attempt.request_id]
        for name in ("inference_start_s", "inference_end_s", "response_ready_s", "active_power_watts",
                     "work_units", "energy_kwh", "emissions_gco2"):
            _number(getattr(attempt, name), f"attempt {name}")
        if (attempt.action_id not in get_args(ActionID)
                or not request.arrival_time_s <= attempt.inference_start_s < attempt.inference_end_s <= attempt.response_ready_s):
            raise ValueError("Invalid attempt identity/timing")
        attempts_by_request[attempt.request_id].append(attempt)
    for operation in controls.values():
        if operation.request_id not in public or operation.kind not in ("routing", "checking"):
            raise ValueError("Invalid control operation request/kind")
        if type(operation.operation_id) is not int or operation.operation_id < 0:
            raise ValueError("Invalid control operation ID")
        for name in ("start_s", "end_s", "active_power_watts", "work_units", "energy_kwh", "emissions_gco2"):
            _number(getattr(operation, name), f"control {name}")
        if not public[operation.request_id].arrival_time_s <= operation.start_s < operation.end_s:
            raise ValueError("Invalid control operation timing")
        controls_by_request[operation.request_id].append(operation)

    evaluated = []
    for request_id in sorted(public):
        request, outcome, final_progress = public[request_id], outcomes[request_id], progress[request_id]
        history = sorted(attempts_by_request[request_id], key=lambda row: row.attempt_number)
        operations = controls_by_request[request_id]
        if ([row.attempt_number for row in history] != list(range(1, len(history) + 1))
                or len({row.action_id for row in history}) != len(history)):
            raise ValueError("Executed attempts must be distinct actions numbered from one")
        if any(left.response_ready_s > right.inference_start_s for left, right in zip(history, history[1:])):
            raise ValueError("A request has concurrent attempts")
        if (outcome.resolved_at_s < request.arrival_time_s
                or any(row.response_ready_s > outcome.resolved_at_s for row in history)
                or any(row.end_s > outcome.resolved_at_s for row in operations)):
            raise ValueError("Request finalised before its recorded operations completed")
        returned = outcome.returned_at_s is not None
        final_attempt = attempts.get(outcome.final_attempt_id) if returned else None
        if returned and (final_attempt is None or final_attempt.request_id != request_id
                         or not history or history[-1].attempt_id != final_attempt.attempt_id):
            raise ValueError("Final response must reference this request's latest executed attempt")
        acceptable = (next(row.acceptable for row in truth[request_id].outcomes
                           if row.action_id == final_attempt.action_id) if returned else None)
        on_time = returned and outcome.returned_at_s <= request.deadline_s
        parts = {}
        for attribute in ("work_units", "energy_kwh", "emissions_gco2"):
            parts[f"inference_{attribute}"] = math.fsum(getattr(row, attribute) for row in history)
            parts[f"control_{attribute}"] = math.fsum(getattr(row, attribute) for row in operations)
            parts[attribute] = math.fsum((parts[f"inference_{attribute}"], parts[f"control_{attribute}"]))
        if (final_progress.pending_reservation_id is not None or final_progress.earmarked_work_units != 0
                or not math.isclose(final_progress.spent_work_units, parts["work_units"], rel_tol=0.0, abs_tol=1e-10)
                or indexed(final_progress.completed_attempts, AttemptRecord, "attempt_id", "progress attempts")
                != {row.attempt_id: row for row in history}):
            raise ValueError("Final progress does not reconcile with completed operation logs")
        if {row.attempt_id: row for row in final_progress.checks} != {
                key: row for key, row in observed_checks.items() if row.request_id == request_id}:
            raise ValueError("Final progress checks differ from paid observed checks")
        if returned and final_attempt.attempt_id in observed_checks:
            expected_status = "accepted" if observed_checks[final_attempt.attempt_id].passed else "flagged"
            if outcome.status != expected_status:
                raise ValueError("Final response status disagrees with its check")
        evaluated.append(RequestEvaluation(
            request_id, request.task_type, outcome.status, outcome.final_attempt_id,
            final_attempt.action_id if returned else None, returned, acceptable, on_time,
            bool(acceptable and on_time),
            outcome.returned_at_s - request.arrival_time_s if returned else None,
            outcome.resolved_at_s - request.arrival_time_s, len(history),
            sum(row.kind == "routing" for row in operations), sum(row.kind == "checking" for row in operations),
            outcome.predicted_quality_unmet, **parts))

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    def aggregate(rows, task_type):
        count = len(rows)
        returned = sum(row.returned for row in rows)
        acceptable = sum(row.final_acceptable is True for row in rows)
        on_time = sum(row.returned_on_time for row in rows)
        acceptable_on_time = sum(row.acceptable_on_time for row in rows)
        latencies = [row.response_latency_s for row in rows if row.returned]
        first = sum(row.attempt_count > 0 for row in rows)
        second = sum(row.attempt_count > 1 for row in rows)
        totals = {name: math.fsum(getattr(row, name) for row in rows) for name in (
            "inference_work_units", "control_work_units", "work_units", "inference_energy_kwh",
            "control_energy_kwh", "energy_kwh", "inference_emissions_gco2", "control_emissions_gco2", "emissions_gco2")}
        return MetricSummary(
            task_type, count, returned, count - returned, acceptable, on_time, acceptable_on_time,
            count - on_time, ratio(returned, count), ratio(acceptable, count),
            ratio(acceptable_on_time, count), ratio(count - on_time, count), ratio(acceptable, returned),
            math.fsum(latencies) / len(latencies) if latencies else None,
            float(np.quantile(latencies, 0.5, method=quantile_method)) if latencies else None,
            float(tail_quantile), float(np.quantile(latencies, tail_quantile, method=quantile_method)) if latencies else None,
            first, second, ratio(second, first), sum(row.attempt_count for row in rows),
            sum(row.routing_operation_count for row in rows), sum(row.checking_operation_count for row in rows),
            sum(row.status == "accepted" for row in rows), sum(row.status == "flagged" for row in rows),
            sum(row.status == "unchecked" for row in rows), sum(row.predicted_quality_unmet for row in rows),
            **totals, emissions_per_arrival_gco2=ratio(totals["emissions_gco2"], count),
            emissions_per_acceptable_on_time_gco2=ratio(totals["emissions_gco2"], acceptable_on_time))

    evaluated = tuple(evaluated)
    return EvaluationSummary(aggregate(evaluated, "all"),
                              tuple(aggregate(tuple(row for row in evaluated if row.task_type == task), task)
                                    for task in task_order), evaluated)


PRE_ANSWER_FEATURES = ("observed_difficulty", "size", "task_reasoning", "task_open_ended")


def pre_answer_features(request: PublicRequest) -> tuple[float, ...]:
    """We use observable request features, with routine tasks as the reference category."""
    if type(request) is not PublicRequest:
        raise TypeError("Prediction features require a PublicRequest")
    return (request.observed_difficulty, request.size,
            float(request.task_type == "reasoning"), float(request.task_type == "open_ended"))


@dataclass(frozen=True, slots=True)
class FeatureScaling:
    feature_names: tuple[str, ...]
    mean: tuple[float, ...]
    standard_deviation: tuple[float, ...]

    def __post_init__(self) -> None:
        for name in ("feature_names", "mean", "standard_deviation"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not self.feature_names or len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("Scaling needs distinct feature names")
        if len(self.mean) != len(self.feature_names) or len(self.standard_deviation) != len(self.mean):
            raise ValueError("Scaling dimensions differ")
        if not all(math.isfinite(value) for value in self.mean):
            raise ValueError("Scaling means must be finite")
        for value in self.standard_deviation:
            _number(value, "feature standard deviation")

    def transform(self, values) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        if values.ndim not in (1, 2) or values.shape[-1] != len(self.mean) or not np.isfinite(values).all():
            raise ValueError("Invalid feature matrix")
        # We use a divisor of one for constant features to avoid division by zero.
        scale = np.where(np.asarray(self.standard_deviation) > 0, self.standard_deviation, 1.0)
        return (values - self.mean) / scale


@dataclass(frozen=True, slots=True)
class FittedSuccessModel:
    action_id: ActionID
    coefficients: tuple[float, ...]
    intercept: float
    n_iter: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "coefficients", tuple(self.coefficients))
        if self.action_id not in get_args(ActionID) or len(self.coefficients) != len(PRE_ANSWER_FEATURES):
            raise ValueError("Invalid pre-answer model action/dimensions")
        if not all(math.isfinite(value) for value in (*self.coefficients, self.intercept)):
            raise ValueError("Model coefficients must be finite")
        if type(self.n_iter) is not int or self.n_iter <= 0:
            raise ValueError("Fitted iteration count must be positive")


@dataclass(frozen=True, slots=True)
class PreAnswerEstimators:
    scaling: FeatureScaling
    models: tuple[FittedSuccessModel, ...]
    fit_ids: tuple[int, ...]
    validation_ids: tuple[int, ...]
    schema_version: int = 1

    def __post_init__(self) -> None:
        if self.schema_version != 1 or type(self.scaling) is not FeatureScaling:
            raise ValueError("Unsupported pre-answer estimator schema/scaling")
        if self.scaling.feature_names != PRE_ANSWER_FEATURES:
            raise ValueError("Unexpected pre-answer feature order")
        object.__setattr__(self, "models", _record_tuple(self.models, FittedSuccessModel, "models"))
        if tuple(row.action_id for row in self.models) != get_args(ActionID):
            raise ValueError("Exactly four pre-answer models in action order are required")
        for name in ("fit_ids", "validation_ids"):
            values = tuple(getattr(self, name))
            if not values or len(set(values)) != len(values) or any(type(value) is not int or value < 0 for value in values):
                raise ValueError("Fit/validation IDs must be nonempty, unique nonnegative integers")
            object.__setattr__(self, name, values)
        if set(self.fit_ids) & set(self.validation_ids):
            raise ValueError("Fitting and validation requests overlap")


def pre_answer_estimators_from_dict(payload: dict) -> PreAnswerEstimators:
    """We load the saved prediction coefficients and scaling values from JSON."""
    return PreAnswerEstimators(**{**payload, "scaling": FeatureScaling(**payload["scaling"]),
                                "models": tuple(FittedSuccessModel(**row) for row in payload["models"])})


def _history_maps(public_requests, hidden_bank) -> tuple[dict, dict]:
    public = _record_tuple(public_requests, PublicRequest, "history public requests")
    hidden = _record_tuple(hidden_bank, HiddenRequestTruth, "history labels")
    requests = {row.request_id: row for row in public}
    labels = {row.request_id: row for row in hidden}
    if len(requests) != len(public) or len(labels) != len(hidden) or set(requests) != set(labels):
        raise ValueError("Historical public/label IDs must match uniquely")
    return requests, labels


def fit_pre_answer(history_public, history_labels, fit_ids, validation_ids, *, estimator_config: dict) -> PreAnswerEstimators:
    """We fit four regressions using training requests only."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    requests, labels = _history_maps(history_public, history_labels)
    fit_ids, validation_ids = tuple(fit_ids), tuple(validation_ids)
    if (not fit_ids or not validation_ids or len(set(fit_ids + validation_ids)) != len(fit_ids + validation_ids)
            or set(fit_ids + validation_ids) != set(requests)
            or any(type(value) is not int or value < 0 for value in fit_ids + validation_ids)):
        raise ValueError("Whole-request split must cover history exactly, without overlap")
    settings = estimator_config["pre_answer"]
    if (tuple(settings["features"]) != PRE_ANSWER_FEATURES or settings["task_reference"] != "routine"
            or settings["one_estimator_per_action"] is not True):
        raise ValueError("Unsupported pre-answer feature specification")
    if estimator_config["scaling"] != {"kind": "standard", "fit_on": "fitting requests only",
                                      "ddof": 0, "constant_feature": "zero after centring"}:
        raise ValueError("Unsupported feature scaling specification")
    x_fit = np.asarray([pre_answer_features(requests[key]) for key in fit_ids], dtype=float)
    scaling = FeatureScaling(PRE_ANSWER_FEATURES, tuple(x_fit.mean(axis=0)), tuple(x_fit.std(axis=0, ddof=0)))
    x_scaled = scaling.transform(x_fit)
    models = []
    for action_id in get_args(ActionID):
        y_fit = np.asarray([next(row.acceptable for row in labels[key].outcomes if row.action_id == action_id)
                            for key in fit_ids], dtype=int)
        if np.unique(y_fit).size != 2:
            raise ValueError(f"{action_id}: fitting labels need both classes; inspect history/split")
        estimator = LogisticRegression(**estimator_config["logistic_params"])
        # We save a predictor only if fitting converged.
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            try:
                estimator.fit(x_scaled, y_fit)
            except ConvergenceWarning as error:
                raise ValueError(f"{action_id}: logistic fit did not converge: {error}") from error
        if tuple(estimator.classes_) != (0, 1):
            raise ValueError("Unexpected fitted class order")
        models.append(FittedSuccessModel(action_id, tuple(float(value) for value in estimator.coef_[0]),
                                        float(estimator.intercept_[0]), int(estimator.n_iter_[0])))
    return PreAnswerEstimators(scaling, tuple(models), fit_ids, validation_ids)


def predict_success(public_request: PublicRequest, action_id: ActionID, estimators: PreAnswerEstimators) -> float:
    """We estimate acceptability before generation using observable request features."""
    if type(estimators) is not PreAnswerEstimators:
        raise TypeError("Expected frozen pre-answer estimators")
    if action_id not in get_args(ActionID):
        raise ValueError("Unknown prediction action")
    fitted = next(row for row in estimators.models if row.action_id == action_id)
    scaled = estimators.scaling.transform(pre_answer_features(public_request))
    log_odds = fitted.intercept + float(np.dot(scaled, fitted.coefficients))
    if log_odds >= 0:
        return 1.0 / (1.0 + math.exp(-log_odds))
    exp_value = math.exp(log_odds)
    return exp_value / (1.0 + exp_value)


@dataclass(frozen=True, slots=True)
class ValidationPrediction:
    request_id: int
    action_id: ActionID
    probability: float
    acceptable: bool


@dataclass(frozen=True, slots=True)
class ProbabilityMetrics:
    action_id: ActionID | Literal["all"]
    count: int
    brier_score: float | None
    mean_prediction: float | None
    observed_acceptance_rate: float | None


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    action_id: ActionID | Literal["all"]
    bin_index: int
    lower_probability: float
    upper_probability: float
    count: int
    mean_prediction: float | None
    observed_acceptance_rate: float | None


def _validation_rows(predictions) -> tuple[ValidationPrediction, ...]:
    rows = _record_tuple(predictions, ValidationPrediction, "validation predictions")
    if len({(row.request_id, row.action_id) for row in rows}) != len(rows):
        raise ValueError("Duplicate request/action validation prediction")
    for row in rows:
        if row.action_id not in get_args(ActionID) or type(row.acceptable) is not bool:
            raise ValueError("Invalid validation action/label")
        if type(row.request_id) is not int or row.request_id < 0:
            raise ValueError("Invalid validation request ID")
        _probability(row.probability, "validation probability")
    return rows


def probability_diagnostics(predictions, *, bins: int = 10, include_overall: bool = False) -> tuple[tuple[ProbabilityMetrics, ...], tuple[CalibrationBin, ...]]:
    """We calculate Brier loss and calibration bins, including probability 1 in the last bin."""
    if type(bins) is not int or bins <= 0:
        raise ValueError("Calibration bin count must be positive")
    rows = _validation_rows(predictions)
    metrics, calibration = [], []
    edges = np.linspace(0.0, 1.0, bins + 1)
    for action_id in (*get_args(ActionID), *(("all",) if include_overall else ())):
        action_rows = [row for row in rows if action_id == "all" or row.action_id == action_id]
        p = np.asarray([row.probability for row in action_rows])
        y = np.asarray([row.acceptable for row in action_rows], dtype=float)
        metrics.append(ProbabilityMetrics(action_id, len(p), float(np.mean((p-y)**2)) if len(p) else None,
                                          float(p.mean()) if len(p) else None, float(y.mean()) if len(p) else None))
        bin_ids = np.minimum(np.searchsorted(edges, p, side="right") - 1, bins - 1)
        for index in range(bins):
            mask = bin_ids == index
            count = int(mask.sum())
            calibration.append(CalibrationBin(action_id, index, float(edges[index]), float(edges[index+1]), count,
                                               float(p[mask].mean()) if count else None,
                                               float(y[mask].mean()) if count else None))
    return tuple(metrics), tuple(calibration)


def validate_pre_answer(history_public, history_labels, estimators: PreAnswerEstimators, *, bins: int = 10):
    """We evaluate the fixed predictors on held-out historical requests."""
    requests, labels = _history_maps(history_public, history_labels)
    if set(estimators.fit_ids + estimators.validation_ids) != set(requests):
        raise ValueError("Validation history differs from recorded split")
    predictions = tuple(ValidationPrediction(key, model.action_id,
                        predict_success(requests[key], model.action_id, estimators),
                        next(row.acceptable for row in labels[key].outcomes if row.action_id == model.action_id))
                        for key in estimators.validation_ids for model in estimators.models)
    metrics, calibration = probability_diagnostics(predictions, bins=bins)
    return predictions, metrics, calibration


POST_ANSWER_ACTIONS = get_args(ActionID)[1:]
POST_ANSWER_INTERACTIONS = ("observed_difficulty", "task_reasoning", "task_open_ended")
POST_ANSWER_FEATURES = (
    *PRE_ANSWER_FEATURES, *(f"action_{action}" for action in POST_ANSWER_ACTIONS),
    *(f"{action}:{feature}" for action in POST_ANSWER_ACTIONS for feature in POST_ANSWER_INTERACTIONS),
    "logit_checking_score",
)


def post_answer_features(request: PublicRequest, action_id: ActionID, observed_score: float, *, score_clip_epsilon: float) -> tuple[float, ...]:
    """We combine request features, model/effort choice and the revealed checking score."""
    base = pre_answer_features(request)
    if action_id not in get_args(ActionID):
        raise ValueError("Unknown checked action")
    _probability(observed_score, "observed checking score")
    _number(score_clip_epsilon, "score clip epsilon")
    if not 0 < score_clip_epsilon < 0.5:
        raise ValueError("Score clip epsilon must lie strictly between zero and 0.5")
    indicators = tuple(float(action_id == action) for action in POST_ANSWER_ACTIONS)
    interactions = tuple(indicator * base[index] for indicator in indicators for index in (0, 2, 3))
    clipped = min(max(observed_score, score_clip_epsilon), 1 - score_clip_epsilon)
    return (*base, *indicators, *interactions, math.log(clipped) - math.log1p(-clipped))


@dataclass(frozen=True, slots=True)
class ResponseQualityEstimator:
    scaling: FeatureScaling
    coefficients: tuple[float, ...]
    intercept: float
    score_clip_epsilon: float
    fit_ids: tuple[int, ...]
    validation_ids: tuple[int, ...]
    n_iter: int
    schema_version: int = 1

    def __post_init__(self) -> None:
        if self.schema_version != 1 or type(self.scaling) is not FeatureScaling:
            raise ValueError("Unsupported response checker schema/scaling")
        if self.scaling.feature_names != POST_ANSWER_FEATURES:
            raise ValueError("Unexpected response checker feature order")
        object.__setattr__(self, "coefficients", tuple(self.coefficients))
        if len(self.coefficients) != len(POST_ANSWER_FEATURES) or not all(
                math.isfinite(value) for value in (*self.coefficients, self.intercept)):
            raise ValueError("Invalid response checker coefficients")
        if type(self.n_iter) is not int or self.n_iter <= 0:
            raise ValueError("Fitted iteration count must be positive")
        for name in ("fit_ids", "validation_ids"):
            values = tuple(getattr(self, name))
            if not values or len(set(values)) != len(values) or any(type(value) is not int or value < 0 for value in values):
                raise ValueError("Checker split IDs must be nonempty unique nonnegative integers")
            object.__setattr__(self, name, values)
        if set(self.fit_ids) & set(self.validation_ids):
            raise ValueError("Checker fitting/validation requests overlap")
        _number(self.score_clip_epsilon, "score clip epsilon")
        if not 0 < self.score_clip_epsilon < 0.5:
            raise ValueError("Score clip epsilon must lie strictly between zero and 0.5")


def response_quality_estimator_from_dict(payload: dict) -> ResponseQualityEstimator:
    """We restore only numerical checker state; no history, labels or pickle."""
    return ResponseQualityEstimator(**{**payload, "scaling": FeatureScaling(**payload["scaling"])})


def fit_response_quality(history_public, history_labels, fit_ids, validation_ids, *, estimator_config: dict) -> ResponseQualityEstimator:
    """We fit the 17-feature checker using the four outcomes of each training request."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    requests, labels = _history_maps(history_public, history_labels)
    fit_ids, validation_ids = tuple(fit_ids), tuple(validation_ids)
    if (not fit_ids or not validation_ids or len(set(fit_ids + validation_ids)) != len(fit_ids + validation_ids)
            or set(fit_ids + validation_ids) != set(requests)
            or any(type(value) is not int or value < 0 for value in fit_ids + validation_ids)):
        raise ValueError("Checker whole-request split must cover history exactly, without overlap")
    settings = estimator_config["post_answer"]
    if (settings["pooled"] is not True or tuple(settings["base_features"]) != PRE_ANSWER_FEATURES
            or settings["action_reference"] != "A_standard"
            or tuple(settings["action_indicators"]) != POST_ANSWER_ACTIONS
            or tuple(settings["action_interaction_features"]) != POST_ANSWER_INTERACTIONS
            or settings["score_transform"] != "logit"):
        raise ValueError("Unsupported response checker feature specification")
    if estimator_config["scaling"] != {"kind": "standard", "fit_on": "fitting requests only",
                                      "ddof": 0, "constant_feature": "zero after centring"}:
        raise ValueError("Unsupported checker scaling specification")
    x_rows, y_rows = [], []
    for key in fit_ids:
        outcomes = {row.action_id: row for row in labels[key].outcomes}
        for action in get_args(ActionID):
            outcome = outcomes[action]
            x_rows.append(post_answer_features(requests[key], action, outcome.checking_score,
                                              score_clip_epsilon=settings["score_clip_epsilon"]))
            y_rows.append(outcome.acceptable)
    x_fit, y_fit = np.asarray(x_rows), np.asarray(y_rows, dtype=int)
    if np.unique(y_fit).size != 2:
        raise ValueError("Response checker fitting labels need both classes; inspect history/split")
    scaling = FeatureScaling(POST_ANSWER_FEATURES, tuple(x_fit.mean(axis=0)), tuple(x_fit.std(axis=0, ddof=0)))
    estimator = LogisticRegression(**estimator_config["logistic_params"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            estimator.fit(scaling.transform(x_fit), y_fit)
        except ConvergenceWarning as error:
            raise ValueError(f"Response checker fit did not converge: {error}") from error
    if tuple(estimator.classes_) != (0, 1):
        raise ValueError("Unexpected checker fitted class order")
    return ResponseQualityEstimator(scaling, tuple(float(value) for value in estimator.coef_[0]),
                                    float(estimator.intercept_[0]), settings["score_clip_epsilon"],
                                    fit_ids, validation_ids, int(estimator.n_iter_[0]))


def estimate_response_quality(public_request: PublicRequest, action_id: ActionID, observed_score: float, checker: ResponseQualityEstimator) -> float:
    """We estimate acceptability from response evidence after checking is complete."""
    if type(checker) is not ResponseQualityEstimator:
        raise TypeError("Expected a frozen response quality estimator")
    features = post_answer_features(public_request, action_id, observed_score,
                                    score_clip_epsilon=checker.score_clip_epsilon)
    log_odds = checker.intercept + float(np.dot(checker.scaling.transform(features), checker.coefficients))
    if log_odds >= 0:
        return 1 / (1 + math.exp(-log_odds))
    exp_value = math.exp(log_odds)
    return exp_value / (1 + exp_value)


@dataclass(frozen=True, slots=True)
class CheckerValidationPrediction:
    request_id: int
    action_id: ActionID
    checking_score: float
    probability: float
    acceptable: bool
    passed: bool


@dataclass(frozen=True, slots=True)
class CheckerErrorMetrics:
    action_id: ActionID | Literal["all"]
    threshold: float
    count: int
    acceptable_count: int
    unacceptable_count: int
    passed_count: int
    rejected_count: int
    true_acceptance_count: int
    false_acceptance_count: int
    true_rejection_count: int
    false_rejection_count: int
    false_acceptance_rate: float | None
    false_rejection_rate: float | None
    unacceptable_among_accepted_rate: float | None


def checker_error_metrics(predictions, *, threshold: float) -> tuple[CheckerErrorMetrics, ...]:
    """We calculate false-acceptance, false-rejection and unacceptable-among-passed rates."""
    _probability(threshold, "checker threshold")
    rows = _validation_rows(predictions)
    result = []
    for action in (*get_args(ActionID), "all"):
        group = [row for row in rows if action == "all" or row.action_id == action]
        tp = sum(row.acceptable and row.probability >= threshold for row in group)
        fp = sum(not row.acceptable and row.probability >= threshold for row in group)
        tn = sum(not row.acceptable and row.probability < threshold for row in group)
        fn = sum(row.acceptable and row.probability < threshold for row in group)
        result.append(CheckerErrorMetrics(action, threshold, len(group), tp+fn, fp+tn, tp+fp, tn+fn,
                                          tp, fp, tn, fn, fp/(fp+tn) if fp+tn else None,
                                          fn/(tp+fn) if tp+fn else None, fp/(tp+fp) if tp+fp else None))
    return tuple(result)


def validate_response_quality(history_public, history_labels, checker: ResponseQualityEstimator, *, threshold: float, bins: int = 10):
    """We evaluate the checker on all four outcomes of each validation request."""
    _probability(threshold, "checker threshold")
    requests, labels = _history_maps(history_public, history_labels)
    if set(checker.fit_ids + checker.validation_ids) != set(requests):
        raise ValueError("Checker validation history differs from recorded split")
    predictions = []
    for key in checker.validation_ids:
        outcomes = {row.action_id: row for row in labels[key].outcomes}
        for action in get_args(ActionID):
            outcome = outcomes[action]
            probability = estimate_response_quality(requests[key], action, outcome.checking_score, checker)
            predictions.append(CheckerValidationPrediction(key, action, outcome.checking_score, probability,
                                                           outcome.acceptable, probability >= threshold))
    simple_rows = tuple(ValidationPrediction(row.request_id, row.action_id, row.probability, row.acceptable) for row in predictions)
    metrics, calibration = probability_diagnostics(simple_rows, bins=bins, include_overall=True)
    return tuple(predictions), metrics, calibration, checker_error_metrics(simple_rows, threshold=threshold)


def _rng(config: dict, seed: int, stream: str, *, burst: bool = False) -> np.random.Generator:
    if type(seed) is not int or seed < 0:
        raise ValueError("Generator seed must be a nonnegative integer")
    keys = [seed]
    if burst:
        keys.append(config["randomness"]["burst_population_key"])
    keys.append(config["randomness"]["stream_ids"][stream])
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(keys)))


def _draw_distribution(spec: dict, count: int, rng: np.random.Generator) -> np.ndarray:
    if spec["distribution"] == "uniform":
        low, high = spec["low"], spec["high"]
        if not math.isfinite(low) or not math.isfinite(high) or low > high:
            raise ValueError("Invalid uniform bounds")
        return rng.uniform(low, high, size=count)
    if spec["distribution"] == "beta":
        alpha, beta = spec["alpha"], spec["beta"]
        if not math.isfinite(alpha) or not math.isfinite(beta) or alpha <= 0 or beta <= 0:
            raise ValueError("Beta shape parameters must be finite and positive")
        return rng.beta(alpha, beta, size=count)
    raise ValueError(f"Unsupported distribution: {spec['distribution']}")


def _scenario_inputs(config: dict, scenario: str) -> tuple[dict, dict, dict]:
    """We apply scenario changes to a copy of the baseline settings."""
    if scenario not in config["scenarios"]:
        raise ValueError(f"Unknown scenario: {scenario}")
    changes = deepcopy(config["scenarios"][scenario]["changes"])
    supported = {
        "all_site_carbon", "urgent_probability", "hidden_difficulty",
        "difficulty_noise_std", "checking_score_acceptable", "checking_score_unacceptable",
        "actual_carbon_time_shift_seconds", "forecast_unchanged",
        "burst_start_seconds", "burst_duration_seconds", "total_rate_multiplier",
    }
    if set(changes) - supported:
        raise ValueError(f"Unsupported scenario changes: {sorted(set(changes) - supported)}")
    if not changes.get("forecast_unchanged", True):
        raise ValueError("Changing the forecast in the carbon-error case is not implemented")
    requests, quality = deepcopy(config["requests"]), deepcopy(config["quality_generator"])
    if "hidden_difficulty" in changes:
        requests["hidden_difficulty"] = changes["hidden_difficulty"]
    if "urgent_probability" in changes:
        requests["urgency"]["urgent_probability"] = changes["urgent_probability"]
    if "difficulty_noise_std" in changes:
        requests["observed_difficulty"]["noise_std"] = changes["difficulty_noise_std"]
    for outcome in ("acceptable", "unacceptable"):
        key = f"checking_score_{outcome}"
        if key in changes:
            quality["checking_score"][outcome] = changes[key]
    return requests, quality, changes


def _generate_population(
    config: dict, requests: dict, quality: dict, seed: int,
    arrivals: np.ndarray, *, first_id: int = 0, burst: bool = False,
) -> tuple[tuple[PublicRequest, ...], tuple[HiddenRequestTruth, ...], tuple[MixtureChoice, ...]]:
    """We generate one bank in request-ID/action order, independent of policies."""
    count = len(arrivals)
    stream = lambda name: _rng(config, seed, name, burst=burst)
    tasks, actions = config["ordering"]["tasks"], config["ordering"]["actions"]
    task_index = stream("categories").choice(
        len(tasks), size=count, p=[requests["task_probabilities"][task] for task in tasks]
    )
    difficulty = _draw_distribution(requests["hidden_difficulty"], count, stream("hidden_difficulty"))
    noise = requests["observed_difficulty"]
    if noise["noise_distribution"] != "normal":
        raise ValueError("Only normal difficulty noise is implemented")
    _number(noise["noise_std"], "difficulty noise standard deviation")
    if not math.isfinite(noise["noise_mean"]) or not 0 <= noise["clip_low"] < noise["clip_high"] <= 1:
        raise ValueError("Invalid difficulty-noise mean or clipping range")
    observed = np.clip(
        difficulty + noise["noise_mean"] + noise["noise_std"] * stream("difficulty_noise").standard_normal(count),
        noise["clip_low"], noise["clip_high"],
    )
    size = _draw_distribution(requests["size"], count, stream("size"))
    urgency = requests["urgency"]
    _probability(urgency["urgent_probability"], "urgent probability")
    urgent = stream("urgency").random(count) < urgency["urgent_probability"]
    deadlines = arrivals + np.where(urgent, urgency["urgent_deadline_seconds"], urgency["deferrable_deadline_seconds"])
    if np.any(deadlines > requests["evaluation_seconds"]):
        raise ValueError("Request deadlines exceed the carbon/evaluation horizon; increase evaluation_seconds")

    if quality["outcome_distribution"] != "bernoulli":
        raise ValueError("Only Bernoulli response outcomes are implemented")
    strength = np.array([
        [quality["alpha"][config["actions"][action]["model"]][task] for action in actions]
        for task in tasks
    ], dtype=float)
    effort = np.array([quality["effort_gain"][config["actions"][action]["effort"]] for action in actions])
    logits = strength[task_index] - quality["difficulty_coefficient"] * difficulty[:, None] + effort
    if not np.isfinite(logits).all():
        raise ValueError("Quality-generator logits must be finite")
    probabilities = np.exp(-np.logaddexp(0.0, -logits))
    accepted = stream("outcome_uniforms").random((count, len(actions))) < probabilities
    check_specs = quality["checking_score"]
    for spec in check_specs.values():
        if spec["distribution"] != "beta":
            raise ValueError("Only beta checking scores are implemented")
        for shape in ("alpha", "beta"):
            _number(spec[shape], f"checking-score {shape}")
            if spec[shape] == 0:
                raise ValueError("Checking-score beta shapes must be positive")
    scores = stream("checking_scores").beta(
        np.where(accepted, check_specs["acceptable"]["alpha"], check_specs["unacceptable"]["alpha"]),
        np.where(accepted, check_specs["acceptable"]["beta"], check_specs["unacceptable"]["beta"]),
    )
    mixture = config["policies"]["fixed_mixture"]["action_probabilities"]
    mixture_ids = [action for action in actions if action in mixture]
    weights = [mixture[action] for action in mixture_ids]
    if set(mixture) - set(actions) or not weights or any(not math.isfinite(p) or p < 0 for p in weights) or not math.isclose(sum(weights), 1.0):
        raise ValueError("Fixed-mixture probabilities must name known actions and sum to one")
    mixture_indices = stream("mixture_choices").choice(len(mixture_ids), size=count, p=weights)

    public, hidden, choices = [], [], []
    for row in range(count):
        request_id = first_id + row
        public.append(PublicRequest(
            request_id, tasks[int(task_index[row])], float(arrivals[row]),
            float(size[row]), float(observed[row]), bool(urgent[row]), float(deadlines[row]),
        ))
        hidden.append(HiddenRequestTruth(request_id, float(difficulty[row]), tuple(
            HiddenOutcome(action, float(probabilities[row, column]), bool(accepted[row, column]), float(scores[row, column]))
            for column, action in enumerate(actions)
        )))
        choices.append(MixtureChoice(request_id, mixture_ids[int(mixture_indices[row])]))
    return tuple(public), tuple(hidden), tuple(choices)


def generate_history(config: dict, seed: int | None = None) -> tuple[
    tuple[PublicRequest, ...], tuple[HiddenRequestTruth, ...]
]:
    """We generate independent historical requests for training and validation."""
    seed = config["randomness"]["history_seed"] if seed is None else seed
    window = config["requests"]["arrivals"]
    arrivals = np.sort(_rng(config, seed, "arrivals").uniform(
        window["window_start_seconds"], window["window_end_seconds"],
        size=config["history"]["request_count"],
    ))
    public, hidden, _ = _generate_population(
        config, config["requests"], config["quality_generator"], seed, arrivals,
    )
    return public, hidden


def history_split(config: dict) -> dict[str, tuple[int, ...]]:
    """We split whole requests between training and validation."""
    history = config["history"]
    if history["fit_count"] + history["validation_count"] != history["request_count"]:
        raise ValueError("History split counts do not sum to request_count")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([config["randomness"]["split_seed"]])))
    ids = rng.permutation(history["request_count"])
    split = history["fit_count"]
    return {"fit_ids": tuple(int(value) for value in ids[:split]),
            "validation_ids": tuple(int(value) for value in ids[split:])}


def _carbon_value(profile: dict, time_s: float) -> float:
    if profile["kind"] == "constant":
        value = profile["value"]
    elif profile["kind"] == "cosine":
        if profile["period_seconds"] <= 0:
            raise ValueError("Carbon period must be positive")
        value = profile["offset"] + profile["amplitude"] * math.cos(
            2 * math.pi * (time_s - profile["time_shift_seconds"]) / profile["period_seconds"]
        )
    else:
        raise ValueError(f"Unsupported carbon profile: {profile['kind']}")
    _number(value, "generated carbon intensity")
    return float(value)


def _generate_environment(
    config: dict, scenario: str, seed: int, changes: dict, choices: tuple[MixtureChoice, ...]
) -> DayEnvironment:
    actual, forecasts = [], []
    end_s, bin_s = config["requests"]["evaluation_seconds"], config["environment"]["carbon_bin_seconds"]
    if bin_s <= 0 or end_s <= 0:
        raise ValueError("Carbon bin duration and evaluation horizon must be positive")
    shifts = changes.get("actual_carbon_time_shift_seconds", {})
    if set(shifts) - set(config["sites"]):
        raise ValueError("Carbon shift references an unknown site")
    for site in config["ordering"]["sites"]:
        forecast_profile = deepcopy(changes.get("all_site_carbon", config["sites"][site]["carbon_profile"]))
        actual_profile = deepcopy(forecast_profile)
        if site in shifts:
            if actual_profile["kind"] != "cosine" or not math.isfinite(shifts[site]):
                raise ValueError("Actual time shift needs a finite shift and cosine profile")
            actual_profile["time_shift_seconds"] += shifts[site]
        for index in range(math.ceil(end_s / bin_s)):
            start, end = float(index * bin_s), float(min((index + 1) * bin_s, end_s))
            actual.append(ActualCarbonBin(site, start, end, _carbon_value(actual_profile, start)))
            forecasts.append(CarbonForecastBin(site, start, end, _carbon_value(forecast_profile, start), 0.0))
    return DayEnvironment(
        scenario, seed, float(end_s), tuple(actual), tuple(forecasts),
        tuple(SiteAvailability(site, True, 0.0) for site in config["ordering"]["sites"]), choices,
    )


def generate_day(config: dict, scenario: str, seed: int) -> tuple[
    tuple[PublicRequest, ...], tuple[HiddenRequestTruth, ...], DayEnvironment
]:
    """We generate shared requests, potential outcomes and site conditions for one day."""
    requests, quality, changes = _scenario_inputs(config, scenario)
    window = requests["arrivals"]
    rng = _rng(config, seed, "arrivals")
    count = int(rng.poisson(window["expected_count"]))
    arrivals = np.sort(rng.uniform(window["window_start_seconds"], window["window_end_seconds"], size=count))
    public, hidden, choices = _generate_population(config, requests, quality, seed, arrivals)
    burst_keys = {"burst_start_seconds", "burst_duration_seconds", "total_rate_multiplier"}
    if burst_keys & set(changes):
        if not burst_keys.issubset(changes):
            raise ValueError("Burst scenario needs start, duration and total-rate multiplier")
        start, duration, multiplier = (changes[key] for key in ("burst_start_seconds", "burst_duration_seconds", "total_rate_multiplier"))
        if not 0 <= start < start + duration <= requests["evaluation_seconds"] or not math.isfinite(multiplier) or multiplier < 1:
            raise ValueError("Invalid burst interval or multiplier")
        extra_mean = window["expected_count"] / (window["window_end_seconds"] - window["window_start_seconds"]) * (multiplier - 1) * duration
        extra_rng = _rng(config, seed, "arrivals", burst=True)
        extra_count = int(extra_rng.poisson(extra_mean))
        extra_arrivals = np.sort(extra_rng.uniform(start, start + duration, size=extra_count))
        extra_public, extra_hidden, extra_choices = _generate_population(
            config, requests, quality, seed, extra_arrivals, first_id=count, burst=True,
        )
        public = tuple(sorted(public + extra_public, key=lambda row: (row.arrival_time_s, row.request_id)))
        hidden += extra_hidden
        choices += extra_choices
    return public, hidden, _generate_environment(config, scenario, seed, changes, choices)

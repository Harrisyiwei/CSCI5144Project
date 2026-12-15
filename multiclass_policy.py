"""Causal, cost-aware multi-class storage placement research prototype.

This module adds MANUALLY SELECTED AWS-like classes Standard, Standard-IA, and
Glacier Instant Retrieval. Intelligent-Tiering is a distinct managed class and
remains an independent baseline from simulator.py; the internal IT archive tier
is not something we can directly select as a regular S3 storage class.

The original four policies, their prices and outputs, are unchanged. Rates and
operations here are an ILLUSTRATIVE approximation, not validated AWS billing.
The decision for day d only uses requests observed on days < d.
"""
from collections import defaultdict
from dataclasses import dataclass, field, fields
import math

from simulator import GIB, MIN_SIZE, Object, Prices
from access_prediction import AccessHistory, MODELS, observe_day, predict_rate

STANDARD = 'standard'
IA = 'standard_ia'
GLACIER_IR = 'glacier_instant_retrieval'
CLASSES = (STANDARD, IA, GLACIER_IR)


@dataclass(frozen=True)
class MultiPrices:
    """Underlying midterm cost model plus explicit Glacier IR assumptions.

    All storage rates are USD/GiB per 30-day month; retrieval is USD/GiB;
    GET, transition, and PUT are USD/request. The base model's `aia` rate is
    reused for Glacier Instant Retrieval storage, but these are NOT the same
    storage class: Glacier IR has retrieval charges and minimum duration.
    """
    base: Prices = field(default_factory=Prices)
    glacier_storage: float = 0.004
    glacier_get: float = 0.01 / 1000
    glacier_retrieval: float = 0.03
    glacier_transition: float = 0.02 / 1000


@dataclass(frozen=True)
class MultiConfig:
    forecast_days: int = 90
    ewma_alpha: float = 0.2
    prediction_model: str = 'ewma'
    slow_ewma_alpha: float = 0.02
    slow_weight: float = 1.0
    min_idle_ia: int = 7
    min_idle_glacier: int = 30
    min_ia_residence_before_glacier: int = 30
    min_gap_between_moves: int = 7
    minimum_predicted_savings: float = 0.10
    allow_glacier: bool = True
    controller_cost_per_object_month: float = 0.0


@dataclass
class TierState:
    tier: str = STANDARD
    entered: int = 0
    last_move: int = -10**9
    access: AccessHistory = field(default_factory=AccessHistory)


def _rate(tier, prices):
    return {STANDARD: prices.base.standard, IA: prices.base.ia,
            GLACIER_IR: prices.glacier_storage}[tier]


def _request_cost(tier, size_gib, prices):
    if tier == STANDARD:
        return prices.base.get_standard
    if tier == IA:
        return prices.base.get_ia + size_gib * prices.base.retrieve
    return prices.glacier_get + size_gib * prices.glacier_retrieval


def _minimum_days(tier):
    return {STANDARD: 0, IA: 30, GLACIER_IR: 90}[tier]


def _size_billed(tier, size_gib):
    return size_gib if tier == STANDARD else max(size_gib, MIN_SIZE / GIB)


def _unmet_minimum(tier, entered, now, size_gib, prices):
    return max(0, _minimum_days(tier) - (now - entered)) * (
        _size_billed(tier, size_gib) * _rate(tier, prices) / 30
    )


def _migration_cost(source, target, size_gib, prices):
    """Modeled request cost for one move between ordinary storage classes.

    Standard -> IA/Glacier IR and IA -> Glacier IR use S3 Lifecycle-like
    transitions with a destination request charge. IA/Glacier -> Standard,
    and Glacier -> IA use copy-based changes with source retrieval + PUT.
    Real-world automation may require tag/rule updates and extra request fees;
    these are not captured, so treat results as illustrative.
    """
    if source == target:
        return 0.0
    if target == GLACIER_IR and source in (STANDARD, IA):
        return prices.glacier_transition * prices.base.migration_multiplier
    if source == STANDARD and target == IA:
        return prices.base.transition * prices.base.migration_multiplier
    retrieval = (prices.base.retrieve if source == IA
                 else prices.glacier_retrieval)
    return (size_gib * retrieval + prices.base.put) * prices.base.migration_multiplier


def _validate(objects, reads, prices, config, mode):
    if mode not in ('multiclass', 'multiclass_no_glacier', 'fixed_glacier30', 'fixed_glacier90'):
        raise ValueError('unknown policy mode')
    if not objects or not reads:
        raise ValueError('empty workload')
    if len({o.id for o in objects}) != len(objects):
        raise ValueError('duplicate object IDs')
    if any(not isinstance(o.size_bytes, int) or o.size_bytes < 0 for o in objects):
        raise ValueError('invalid object size')
    if any(len(row) != len(objects) or
           any(not isinstance(x, (int, float)) or not math.isfinite(x) or
               x < 0 or int(x) != x for x in row) for row in reads):
        raise ValueError('invalid daily access counts')
    if (not 0 < config.ewma_alpha <= 1 or config.forecast_days < 1
        or config.prediction_model not in MODELS
        or not 0 < config.slow_ewma_alpha <= 1
        or not 0 <= config.slow_weight <= 1):
        raise ValueError('invalid forecast settings')
    if (config.min_idle_ia < 0 or config.min_idle_glacier < 0 or
        config.min_gap_between_moves < 0 or
        config.min_ia_residence_before_glacier < 0 or
        not 0 <= config.minimum_predicted_savings < 1 or
        config.controller_cost_per_object_month < 0):
        raise ValueError('invalid config')
    for obj in (prices.base, prices):
        for f in fields(obj):
            if f.name == 'base':
                continue
            val = getattr(obj, f.name)
            if not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
                raise ValueError(f'invalid rate {f.name}')


def _expected_cost(tier, obj, s, day, expected_reads, prices, config):
    """Forecast cost of holding tier for forecast_days, incl. switching costs.

    Uses fixed forward horizon and *never* actual future reads. The experiment
    may end sooner than this planning horizon; realized minimum-duration fees
    are settled independently by the simulator at expiration.
    """
    gb = obj.size_bytes / GIB
    span = config.forecast_days
    projected = _size_billed(tier, gb) * _rate(tier, prices) * span / 30
    projected += expected_reads * _request_cost(tier, gb, prices)
    if tier != s.tier:
        projected += _unmet_minimum(s.tier, s.entered, day, gb, prices)
        projected += _migration_cost(s.tier, tier, gb, prices)
        # If the planning horizon is short, include committed billable days.
        projected += max(0, _minimum_days(tier) - span) * (
            _size_billed(tier, gb) * _rate(tier, prices) / 30
        )
    return projected


def simulate_multiclass(objects, reads, *, mode='multiclass',
                        prices=None, config=None, forecast_rates=None):
    """Simulate adaptive three-class placement, two-class ablation, or fixed rule.

    Returns same high-level keys as simulator.simulate; `transition_counts` and
    `object_days` provide mechanism and tradeoff diagnostics.
    """
    if prices is None:
        prices = MultiPrices()
    if config is None:
        config = MultiConfig()
    _validate(objects, reads, prices, config, mode)
    if forecast_rates is not None:
        if len(forecast_rates) != len(reads) or any(
            len(row) != len(objects) or any(
                not isinstance(x, (int, float)) and not hasattr(x, '__float__')
                or not math.isfinite(float(x)) or float(x) < 0
                for x in row
            ) for row in forecast_rates
        ):
            raise ValueError('forecast_rates shape/value mismatch')
    states = [TierState() for _ in objects]
    cost = defaultdict(float, initial_put=len(objects) * prices.base.put)
    transitions = defaultdict(int)
    occupancy = defaultdict(int)
    daily = []

    for day, counts in enumerate(reads):
        for index, (obj, state, count) in enumerate(zip(objects, states, counts)):
            gb = obj.size_bytes / GIB
            eligible = obj.size_bytes >= MIN_SIZE
            target = state.tier
            if eligible and mode in ('fixed_glacier30', 'fixed_glacier90'):
                deadline = 30 if mode == 'fixed_glacier30' else 90
                if day >= deadline and state.tier == STANDARD:
                    target = GLACIER_IR
            elif eligible and mode in ('multiclass', 'multiclass_no_glacier'):
                if day - state.last_move >= config.min_gap_between_moves:
                    candidates = [state.tier]
                    idle = day - state.access.last_access
                    if state.tier != STANDARD:
                        candidates.append(STANDARD)
                    if idle >= config.min_idle_ia and state.tier != IA:
                        candidates.append(IA)
                    if (idle >= config.min_idle_glacier and state.tier != GLACIER_IR
                        and mode == 'multiclass' and config.allow_glacier
                        and (state.tier != IA or
                             day - state.entered >= config.min_ia_residence_before_glacier)):
                        candidates.append(GLACIER_IR)
                    rate = (predict_rate(state.access, config.prediction_model,
                                         config.slow_weight) if forecast_rates is None
                            else float(forecast_rates[day][index]))
                    expected_reads = rate * config.forecast_days
                    staying = _expected_cost(state.tier, obj, state, day,
                                             expected_reads, prices, config)
                    best_cost = staying * (1 - config.minimum_predicted_savings)
                    # Costs are expected, not hindsight. Equal-cost ties stay put.
                    for candidate in candidates[1:]:
                        predicted = _expected_cost(candidate, obj, state, day,
                                                   expected_reads, prices, config)
                        if predicted < best_cost:
                            target, best_cost = candidate, predicted

            if target != state.tier:
                cost['minimum_duration'] += _unmet_minimum(
                    state.tier, state.entered, day, gb, prices
                )
                cost['migration'] += _migration_cost(state.tier, target, gb, prices)
                transitions[f'{state.tier}->{target}'] += 1
                state.tier = target
                state.entered = day
                state.last_move = day

            cost['get'] += count * {
                STANDARD: prices.base.get_standard,
                IA: prices.base.get_ia,
                GLACIER_IR: prices.glacier_get,
            }[state.tier]
            if state.tier in (IA, GLACIER_IR):
                retrieval_rate = (prices.base.retrieve if state.tier == IA
                                  else prices.glacier_retrieval)
                cost['retrieval'] += count * gb * retrieval_rate
            observe_day(state.access, day, count, config.ewma_alpha,
                        config.slow_ewma_alpha)
            cost['storage'] += (_size_billed(state.tier, gb)
                                * _rate(state.tier, prices) / 30)
            if mode.startswith('multiclass'):
                cost['controller'] += config.controller_cost_per_object_month / 30
            occupancy[state.tier] += 1
        daily.append({'day': day, 'cumulative_usd': sum(cost.values())})

    # Modeled end-of-horizon deletion: settle unmet minimum storage durations.
    horizon = len(reads)
    for obj, state in zip(objects, states):
        cost['minimum_duration'] += _unmet_minimum(
            state.tier, state.entered, horizon, obj.size_bytes / GIB, prices
        )
    daily[-1]['cumulative_usd'] = sum(cost.values())
    return {
        'policy': mode,
        'total_usd': sum(cost.values()),
        'costs': dict(cost),
        'moves': sum(transitions.values()),
        'transition_counts': dict(transitions),
        'object_days': dict(occupancy),
        'daily': daily,
    }

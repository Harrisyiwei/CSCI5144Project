"""Online, causal access-frequency estimators for the tiering simulator.

Three choices:
- ewma: original fast EWMA with alpha=0.20.
- dual_ewma: max of fast EWMA and a 0.02-alpha slow EWMA.
- burst_aware: use the slow EWMA only after observing at least two
  separate high-activity episodes. A high-activity episode is two or more
  reads within its first seven days; episodes are separated by >10 quiet
  days. These are explicit research heuristics, not machine learning.

All rate estimates are calculated BEFORE observing the current day's reads.
"""
from dataclasses import dataclass

MODELS = ('ewma', 'dual_ewma', 'burst_aware')


@dataclass
class AccessHistory:
    fast: float = 0.0
    slow: float = 0.0
    last_access: int = 0
    burst_episodes: int = 0
    episode_started: int = -1
    episode_reads: int = 0
    episode_marked: bool = False


def predict_rate(state, model='ewma', slow_weight=1.0):
    """Forecast daily access frequency from past observations alone."""
    if model not in MODELS:
        raise ValueError('Unknown prediction model')
    if not 0 <= slow_weight <= 1:
        raise ValueError('Slow EWMA weight must be in [0, 1]')
    rate = state.fast
    if model == 'dual_ewma' or (model == 'burst_aware' and state.burst_episodes >= 2):
        rate = max(rate, slow_weight * state.slow)
    return rate


def observe_day(state, day, count, fast_alpha=.2, slow_alpha=.02):
    """Update state AFTER day is served; no future information is consumed."""
    if day < 0 or not isinstance(count, (int, float)) or count < 0 or int(count) != count:
        raise ValueError('Invalid day or observed count')
    if not 0 < fast_alpha <= 1 or not 0 < slow_alpha <= 1:
        raise ValueError('Invalid smoothing factor')
    if count:
        if state.episode_started < 0 or day - state.last_access > 10:
            state.episode_started = day
            state.episode_reads = 0
            state.episode_marked = False
        if not state.episode_marked and day - state.episode_started <= 7:
            state.episode_reads += count
            if state.episode_reads >= 2:
                state.burst_episodes += 1
                state.episode_marked = True
        state.last_access = day
    state.fast = fast_alpha * count + (1 - fast_alpha) * state.fast
    state.slow = slow_alpha * count + (1 - slow_alpha) * state.slow

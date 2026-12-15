"""Causal access-history features and a trained Random Forest read-rate predictor.

The training target is accesses per day over the NEXT 90 calendar days. Future
accesses are used only to label historical training examples; validation and
policy decisions receive only features formed from previous completed days.
"""
from collections import deque
from dataclasses import dataclass
import numpy as np

FEATURE_NAMES = (
    'fast_ewma', 'slow_ewma', 'reads_last_7', 'reads_last_30',
    'reads_last_60', 'reads_last_90', 'reads_prior_30',
    'reads_last_7_prior', 'days_since_access_capped_90',
    'active_days_last_30', 'historical_reads_per_day', 'observation_days',
)


class OnlineFeatures:
    """Feature vectors for the start of each day, BEFORE observing today's reads."""
    def __init__(self, n_objects):
        if n_objects <= 0:
            raise ValueError('n_objects must be positive')
        self.n = n_objects
        self.history = deque(maxlen=90)
        self.fast = np.zeros(n_objects, dtype=np.float64)
        self.slow = np.zeros(n_objects, dtype=np.float64)
        self.last_seen = np.full(n_objects, -10000, dtype=np.int32)
        self.last_day = -1
        self.s7 = np.zeros(n_objects, dtype=np.float64)
        self.s14 = np.zeros(n_objects, dtype=np.float64)
        self.s30 = np.zeros(n_objects, dtype=np.float64)
        self.s60 = np.zeros(n_objects, dtype=np.float64)
        self.s90 = np.zeros(n_objects, dtype=np.float64)
        self.active30 = np.zeros(n_objects, dtype=np.float64)
        self.total = np.zeros(n_objects, dtype=np.float64)

    def snapshot(self, day):
        if day != self.last_day + 1:
            raise ValueError('snapshot must be taken once per day in order')
        elapsed = max(1, day)
        last_gap = np.where(self.last_seen < 0, 90, day - self.last_seen)
        return np.column_stack((
            self.fast, self.slow, self.s7, self.s30, self.s60,
            self.s90, self.s60 - self.s30, self.s14 - self.s7,
            np.clip(last_gap, 0, 90), self.active30,
            self.total / elapsed, np.full(self.n, day),
        ))

    def observe(self, day, counts):
        if day != self.last_day + 1:
            raise ValueError('day must be strictly chronological')
        current = np.asarray(counts, dtype=np.float64)
        if current.shape != (self.n,) or not np.all(np.isfinite(current)) or np.any(current < 0):
            raise ValueError('invalid count vector')
        for window in (7, 14, 30, 60, 90):
            existing = getattr(self, f's{window}')
            expired = self.history[-window] if len(self.history) >= window else 0.0
            existing += current - expired
        old30 = self.history[-30] if len(self.history) >= 30 else 0.0
        self.active30 += (current > 0).astype(np.float64) - np.asarray(old30 > 0, dtype=np.float64)
        self.fast = 0.2 * current + 0.8 * self.fast
        self.slow = 0.02 * current + 0.98 * self.slow
        self.total += current
        self.last_seen[current > 0] = day
        self.history.append(current.copy())
        self.last_day = day


def build_training_examples(reads, *, horizon=90, start_day=30, stride=15,
                            max_objects_per_anchor=None, seed=5144):
    """Construct past-only X, historical future labels y, and anchor timestamps.

    All labels are fully contained inside the training calendar period.
    Multiple snapshots may represent one object; split by TIME, not random rows.
    """
    seq = np.asarray(reads, dtype=np.float64)
    if seq.ndim != 2 or len(seq) < horizon + start_day:
        raise ValueError('not enough observations for labeled history')
    if not np.all(np.isfinite(seq)) or np.any(seq < 0):
        raise ValueError('invalid access counts')
    if horizon < 1 or stride < 1:
        raise ValueError('invalid horizon or stride')
    online = OnlineFeatures(seq.shape[1])
    selected_days = set(range(start_day, len(seq) - horizon + 1, stride))
    rng = np.random.default_rng(seed)
    blocks_x, blocks_y, blocks_day = [], [], []
    prefix = np.concatenate([np.zeros((1, seq.shape[1])), np.cumsum(seq, axis=0)], axis=0)
    for day, row in enumerate(seq):
        if day in selected_days:
            feature = online.snapshot(day)
            # Training labels ARE allowed to look forward, exclusively inside
            # the earlier TRAIN period; online feature creation does not.
            target = (prefix[day + horizon] - prefix[day]) / horizon
            if max_objects_per_anchor is not None and len(target) > max_objects_per_anchor:
                idx = np.sort(rng.choice(len(target), max_objects_per_anchor, replace=False))
                feature, target = feature[idx], target[idx]
            blocks_x.append(feature)
            blocks_y.append(target)
            blocks_day.append(np.full(len(target), day, dtype=np.int32))
        online.observe(day, row)
    return np.vstack(blocks_x), np.concatenate(blocks_y), np.concatenate(blocks_day)


def fit_forest(reads, *, random_state=5144, n_estimators=50,
               max_depth=9, min_samples_leaf=12, horizon=90):
    """Fit an offline RF. No policy validation or future evaluation rows used."""
    from sklearn.ensemble import RandomForestRegressor
    X, y, anchors = build_training_examples(reads, horizon=horizon)
    model = RandomForestRegressor(
        n_estimators=n_estimators, max_depth=max_depth,
        min_samples_leaf=min_samples_leaf, n_jobs=-1,
        random_state=random_state,
    )
    model.fit(X, y)
    return model, {'train_rows': len(y), 'training_anchors': sorted(set(anchors.tolist())),
                   'train_mean_daily_reads': float(y.mean()),
                   'train_nonzero_future_pct': 100 * float(np.mean(y > 0))}


def online_forecast_rates(reads, model, *, chunk_days=20):
    """Causal inference, batched only for speed (future labels never enter X).

    Each feature row is constructed before that day's accesses are observed.
    Batching model.predict calls does not give the model later observations:
    each snapshot is an immutable copy of the features available on that day.
    """
    seq = np.asarray(reads, dtype=np.float64)
    if seq.ndim != 2 or not len(seq) or chunk_days < 1:
        raise ValueError('expected daily counts matrix / positive chunk_days')
    online = OnlineFeatures(seq.shape[1])
    rates = np.empty_like(seq, dtype=np.float64)
    pending = []
    chunk_start = 0
    for day, row in enumerate(seq):
        pending.append(online.snapshot(day))
        online.observe(day, row)
        if len(pending) == chunk_days or day == len(seq)-1:
            X = np.concatenate(pending, axis=0)
            predicted = model.predict(X).reshape(len(pending), seq.shape[1])
            rates[chunk_start:day+1] = np.maximum(0., predicted)
            pending = []
            chunk_start = day + 1
    return rates


def scored_forecasts(reads, model, *, horizon=90, anchor_start=30, anchor_step=30):
    """Evaluate rate accuracy at complete future windows; no score leakage."""
    seq = np.asarray(reads, dtype=np.float64)
    if seq.ndim != 2 or len(seq) < horizon + anchor_start:
        raise ValueError('not enough evaluation days')
    online = OnlineFeatures(seq.shape[1])
    cum = np.concatenate([np.zeros((1, seq.shape[1])), np.cumsum(seq, axis=0)], axis=0)
    anchors = set(range(anchor_start, len(seq) - horizon + 1, anchor_step))
    absolute = square = under = over = 0.
    n = 0
    for day, row in enumerate(seq):
        if day in anchors:
            p = np.maximum(0., model.predict(online.snapshot(day))) * horizon
            truth = cum[day + horizon] - cum[day]
            err = p - truth
            absolute += float(np.abs(err).sum())
            square += float(np.square(err).sum())
            under += float(np.maximum(-err, 0).sum())
            over += float(np.maximum(err, 0).sum())
            n += len(err)
        online.observe(day, row)
    return {'mae_accesses': absolute/n, 'rmse_accesses': (square/n)**0.5,
            'underpredicted_reads': under/n, 'overpredicted_reads': over/n,
            'n_forecasts': n, 'n_anchors': len(anchors),
            'forecast_horizon_days': horizon}

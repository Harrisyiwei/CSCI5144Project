import unittest
import numpy as np
from ml_access import OnlineFeatures, build_training_examples, fit_forest, online_forecast_rates
from multiclass_policy import simulate_multiclass
from simulator import GIB, Object


class MLFeatureTests(unittest.TestCase):
    def test_online_windows_are_past_only_and_correct(self):
        on = OnlineFeatures(1)
        counts = [1, 2] + [0] * 32 + [3] + [0] * 70
        for d, count in enumerate(counts):
            x = on.snapshot(d)[0]
            self.assertEqual(x[2], sum(counts[max(0, d-7):d]))
            self.assertEqual(x[3], sum(counts[max(0, d-30):d]))
            self.assertEqual(x[4], sum(counts[max(0, d-60):d]))
            self.assertEqual(x[5], sum(counts[max(0, d-90):d]))
            self.assertEqual(x[9], sum(c>0 for c in counts[max(0, d-30):d]))
            on.observe(d,[count])

    def test_future_changes_do_not_affect_features_or_predictions(self):
        past = [[int(d%5 == 0)] for d in range(120)]
        future = [[int(d%5 == 0) if d<60 else 7] for d in range(120)]
        a = OnlineFeatures(1); b = OnlineFeatures(1)
        for d in range(60):
            np.testing.assert_array_equal(a.snapshot(d), b.snapshot(d))
            a.observe(d, past[d]); b.observe(d, future[d])

    def test_labels_future_only_for_training(self):
        reads = [[0]]*30 + [[2]]*90
        X, y, a = build_training_examples(reads, horizon=90)
        self.assertEqual(y.tolist(), [2.])
        self.assertEqual(X[0,2], 0)
        self.assertEqual(a.tolist(), [30])

    def test_inference_rate_and_external_policy(self):
        train=[[int(d%8 == 0)] for d in range(180)]
        model, m=fit_forest(train, n_estimators=6)
        rates=online_forecast_rates(train,model)
        self.assertEqual(rates.shape, (180,1))
        self.assertTrue(np.isfinite(rates).all())
        self.assertTrue((rates>=0).all())
        obj=[Object('a',GIB)]
        a=simulate_multiclass(obj,train,forecast_rates=rates)
        self.assertGreater(a['total_usd'],0)
        with self.assertRaises(ValueError):
            simulate_multiclass(obj,train,forecast_rates=rates[:-1])


if __name__=='__main__': unittest.main()

class MLDecisionIntegrationTests(unittest.TestCase):
    def test_completed_past_determines_predictions(self):
        train = [[int(d % 11 == 0)] for d in range(180)]
        model, _ = fit_forest(train, n_estimators=6)
        a = [[int(d % 9 == 0)] for d in range(120)]
        b = a[:60] + [[5]] * 60
        pa = online_forecast_rates(a, model)
        pb = online_forecast_rates(b, model)
        np.testing.assert_array_equal(pa[:61], pb[:61])

    def test_identical_ewma_precomputed_stream_preserves_cost(self):
        from access_prediction import AccessHistory, predict_rate, observe_day
        counts = [[int(d in (0, 1, 55, 100))] for d in range(140)]
        state = AccessHistory()
        rates = []
        for d, row in enumerate(counts):
            rates.append([predict_rate(state)])
            observe_day(state, d, row[0])
        obj = [Object('a', GIB)]
        original = simulate_multiclass(obj, counts)
        injected = simulate_multiclass(obj, counts, forecast_rates=rates)
        self.assertEqual(original, injected)

    def test_ml_rates_invalid_values_rejected(self):
        obj=[Object('a',GIB)]
        seq=[[0]]*3
        with self.assertRaises(ValueError):
            simulate_multiclass(obj,seq,forecast_rates=[[0],[-1],[0]])
        with self.assertRaises(ValueError):
            simulate_multiclass(obj,seq,forecast_rates=[[0],[np.nan],[0]])
        with self.assertRaises(ValueError):
            simulate_multiclass(obj,seq,forecast_rates=[[0],[0],[np.inf]])

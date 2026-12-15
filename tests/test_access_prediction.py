import unittest
from access_prediction import AccessHistory, observe_day, predict_rate
from multiclass_policy import MultiConfig, simulate_multiclass
from evaluate_predictors import score_predictions
from simulator import GIB, Object


class PredictorTests(unittest.TestCase):
    def test_fast_ewma_matches_midterm_formula(self):
        s = AccessHistory()
        observe_day(s, 0, 1)
        self.assertAlmostEqual(predict_rate(s), 0.2)
        observe_day(s, 1, 0)
        self.assertAlmostEqual(predict_rate(s), 0.16)

    def test_dual_ewma_has_long_memory(self):
        s = AccessHistory()
        observe_day(s, 0, 4)
        for day in range(1, 31):
            observe_day(s, day, 0)
        self.assertGreater(predict_rate(s, 'dual_ewma'), predict_rate(s, 'ewma'))
        self.assertEqual(predict_rate(s, 'burst_aware'), predict_rate(s, 'ewma'))

    def test_isolated_access_does_not_count_as_burst(self):
        s = AccessHistory()
        for day in range(121):
            observe_day(s, day, int(day in (0, 40, 80, 120)))
        self.assertEqual(s.burst_episodes, 0)

    def test_second_separated_burst_activates_slow_memory(self):
        s = AccessHistory()
        events = {0:1, 1:1, 42:1, 43:1}
        for day in range(50):
            observe_day(s, day, events.get(day, 0))
        self.assertEqual(s.burst_episodes, 2)
        self.assertEqual(predict_rate(s, 'burst_aware'),
                         predict_rate(s, 'dual_ewma'))

    def test_no_double_count_within_episode(self):
        s = AccessHistory()
        for day in range(10):
            observe_day(s, day, 1)
        self.assertEqual(s.burst_episodes, 1)

    def test_burst_detection_only_uses_completed_days(self):
        objs = [Object('a', GIB)]
        before = [[1],[1]] + [[0]]*68
        after = [[1],[1]] + [[0]]*39 + [[1],[1]] + [[0]]*27
        a=simulate_multiclass(objs, before,
                              config=MultiConfig(prediction_model='burst_aware'))
        b=simulate_multiclass(objs, after,
                              config=MultiConfig(prediction_model='burst_aware'))
        self.assertEqual(a['daily'][:40],b['daily'][:40])

    def test_default_policy_matches_explicit_ewma(self):
        obj=[Object('a',GIB)]
        reads=[[int(d in (0,1,43,44,86,87))] for d in range(180)]
        a=simulate_multiclass(obj,reads)
        b=simulate_multiclass(obj,reads,
            config=MultiConfig(prediction_model='ewma'))
        self.assertEqual(a,b)

    def test_held_future_does_not_affect_first_prediction(self):
        r1=[[1] if d in (0,1) else [0] for d in range(90)]
        r2=[[1] if d in (0,1,60,61) else [0] for d in range(90)]
        # First quality anchor uses only the shared days 0..29.
        self.assertEqual(score_predictions(r1)[0]['n_forecasts'],2)
        # Compare directly the forecast state, not future labels.
        s1,s2=AccessHistory(),AccessHistory()
        for d in range(30):
            observe_day(s1,d,r1[d][0])
            observe_day(s2,d,r2[d][0])
        for model in ('ewma','dual_ewma','burst_aware'):
            self.assertEqual(predict_rate(s1,model),predict_rate(s2,model))

    def test_all_zero_trace_has_zero_forecast_error(self):
        metrics=score_predictions([[0,0]]*90)
        for row in metrics:
            self.assertAlmostEqual(row['mae_accesses'],0)
            self.assertEqual(row['n_forecasts'],4)

    def test_60_days_is_valid_one_anchor(self):
        metrics=score_predictions([[0]]*60)
        self.assertTrue(all(r['n_anchors']==1 for r in metrics))

    def test_dual_ewma_is_causal(self):
        objects=[Object('x',GIB)]
        first=[[0]]*180
        second=[[0]]*120+[[2]]*60
        config=MultiConfig(prediction_model='dual_ewma')
        a=simulate_multiclass(objects,first,config=config)
        b=simulate_multiclass(objects,second,config=config)
        self.assertEqual(a['daily'][:120],b['daily'][:120])

    def test_invalid_model_alpha_weight(self):
        s=AccessHistory()
        with self.assertRaises(ValueError):
            predict_rate(s,'unknown')
        with self.assertRaises(ValueError):
            predict_rate(s,slow_weight=1.5)
        with self.assertRaises(ValueError):
            observe_day(s,0,-1)
        with self.assertRaises(ValueError):
            simulate_multiclass([Object('a',GIB)],[[0]],
                config=MultiConfig(prediction_model='unknown'))


if __name__ == '__main__':
    unittest.main()

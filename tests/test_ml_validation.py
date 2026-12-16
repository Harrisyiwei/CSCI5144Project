import unittest
from datetime import date
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from validate_ml_generalization import (WINDOWS, checked_windows,
    measured_rf_forecast, measured_vectorized_ewma, TimedModel)
from ml_access import fit_forest, online_forecast_rates

class GeneralizationValidationTests(unittest.TestCase):
    def test_nonoverlapping_windows(self):
        self.assertEqual(len(checked_windows(WINDOWS)), 7)
        with self.assertRaises(ValueError):
            checked_windows(('2020-01-01','2020-03-01'))
        with self.assertRaises(ValueError):
            checked_windows(('2022-07-01',))
        with self.assertRaises(ValueError):
            checked_windows(('2020-01-01','2020-01-01'))

    def test_timed_wrapping_preserves_model_prediction(self):
        reads=[[int(d%7==0)] for d in range(180)]
        rf,_=fit_forest(reads,n_estimators=6)
        timed, profile=measured_rf_forecast(reads,rf)
        np.testing.assert_allclose(timed,online_forecast_rates(reads,rf))
        self.assertEqual(profile['prediction_rows'],180)
        self.assertGreaterEqual(profile['forecast_seconds'], profile['predict_seconds'])
        self.assertGreater(profile['predict_calls'],0)

    def test_causality_in_new_timing_wrapper(self):
        reads_a=[[int(d%11 == 0)] for d in range(180)]
        reads_b=reads_a[:60]+[[5] for _ in range(120)]
        rf,_=fit_forest(reads_a,n_estimators=6)
        a,_=measured_rf_forecast(reads_a,rf)
        b,_=measured_rf_forecast(reads_b,rf)
        np.testing.assert_array_equal(a[:61],b[:61])
        self.assertGreaterEqual(measured_vectorized_ewma(reads_a),0.)

if __name__=='__main__':unittest.main()

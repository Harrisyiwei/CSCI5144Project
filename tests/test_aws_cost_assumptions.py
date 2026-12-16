import unittest
from dataclasses import replace
from multiclass_policy import MultiConfig, MultiPrices, _minimum_days, _size_billed, GLACIER_IR, IA, STANDARD
from simulator import MIN_SIZE, GIB, Prices

class CostAssumptionsTests(unittest.TestCase):
    def test_duration_and_minimums(self):
        self.assertEqual(_minimum_days(IA), 30)
        self.assertEqual(_minimum_days(GLACIER_IR), 90)
        self.assertEqual(_minimum_days(STANDARD), 0)
        self.assertAlmostEqual(_size_billed(IA, 1e-8), MIN_SIZE/GIB)
        self.assertAlmostEqual(_size_billed(GLACIER_IR, 1e-8), MIN_SIZE/GIB)

    def test_reference_rate_values_and_zero_controller(self):
        self.assertAlmostEqual(Prices().ia, .0125)
        self.assertAlmostEqual(MultiPrices().glacier_storage, .004)
        self.assertAlmostEqual(MultiPrices().glacier_retrieval, .03)
        self.assertEqual(MultiConfig().controller_cost_per_object_month, 0.)

if __name__ == '__main__': unittest.main()

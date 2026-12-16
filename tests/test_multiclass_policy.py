import unittest
from dataclasses import replace

from simulator import GIB, Object, Prices, simulate
from multiclass_policy import (IA, GLACIER_IR, STANDARD, MultiConfig,
                               MultiPrices, simulate_multiclass)


class MultiClassPolicyTests(unittest.TestCase):
    def run_one(self, days=180, events=None, size=GIB, **kwargs):
        reads = [[(events or {}).get(d, 0)] for d in range(days)]
        return simulate_multiclass([Object('file', size)], reads, **kwargs)

    def test_no_moves_for_short_window(self):
        a = self.run_one(days=5)
        b = simulate([Object('file', GIB)], [[0]] * 5, 'standard')
        self.assertAlmostEqual(a['total_usd'], b['total_usd'])
        self.assertEqual(a['moves'], 0)

    def test_glacier_cold_object(self):
        a = self.run_one(days=180)
        b = self.run_one(days=180, mode='multiclass_no_glacier')
        self.assertGreater(a['object_days'].get(GLACIER_IR, 0), 0)
        self.assertLess(a['total_usd'], b['total_usd'])

    def test_small_objects_stay_standard(self):
        a = self.run_one(days=180, size=64 * 1024)
        self.assertEqual(a['moves'], 0)
        self.assertEqual(a['object_days'], {STANDARD: 180})

    def test_128k_objects_eligible(self):
        a = self.run_one(
            days=180, size=128 * 1024,
            prices=MultiPrices(base=Prices(standard=1.0, ia=0.01, transition=0),
                               glacier_transition=0),
        )
        self.assertGreater(a['moves'], 0)

    def test_conservative_ia_residence_guard(self):
        before = self.run_one(days=37)
        after = self.run_one(days=38)
        self.assertEqual(before['object_days'].get(GLACIER_IR, 0), 0)
        self.assertEqual(after['object_days'].get(GLACIER_IR, 0), 1)

    def test_fixed_30_day_archive_control(self):
        result = self.run_one(days=31, mode='fixed_glacier30')
        self.assertEqual(result['object_days'].get(GLACIER_IR, 0), 1)
        self.assertAlmostEqual(result['costs']['minimum_duration'], 89 * .004 / 30)

    def test_glacier_90_day_end_penalty(self):
        a = self.run_one(days=91, mode='fixed_glacier90')
        self.assertEqual(a['object_days'].get(GLACIER_IR, 0), 1)
        self.assertAlmostEqual(a['costs']['minimum_duration'], 89 * .004 / 30)
        self.assertEqual(a['transition_counts'], {'standard->glacier_instant_retrieval': 1})

    def test_glacier_get_and_retrieval(self):
        a = self.run_one(days=110, events={100: 1}, mode='fixed_glacier90')
        self.assertAlmostEqual(a['costs']['retrieval'], .03)
        self.assertAlmostEqual(a['costs']['get'], .01 / 1000)

    def test_glacier_price_sensitivity(self):
        base = MultiPrices()
        a = self.run_one(days=110, events={100: 1}, mode='fixed_glacier90', prices=base)
        b = self.run_one(days=110, events={100: 1}, mode='fixed_glacier90',
                         prices=replace(base, glacier_retrieval=.06))
        self.assertAlmostEqual(b['total_usd'] - a['total_usd'], .03)

    def test_no_glacier_ablation(self):
        r = self.run_one(days=180, mode='multiclass_no_glacier')
        s = self.run_one(days=180, config=MultiConfig(allow_glacier=False))
        self.assertAlmostEqual(r['total_usd'], s['total_usd'])
        self.assertNotIn(GLACIER_IR, r['object_days'])

    def test_causality(self):
        o = [Object('file', GIB)]
        a = simulate_multiclass(o, [[0]] * 100)
        b = simulate_multiclass(o, [[0]] * 50 + [[1]] * 50)
        self.assertEqual(a['daily'][:50], b['daily'][:50])

    def test_no_input_mutation(self):
        obj = [Object('file', GIB)]
        r = [[0] for _ in range(180)]
        before = [row.copy() for row in r]
        simulate_multiclass(obj, r)
        self.assertEqual(r, before)

    def test_sum_of_costs_and_object_days(self):
        objs = [Object('a', GIB), Object('b', GIB)]
        reads = [[int(d % 10 == 0), 0] for d in range(180)]
        x = simulate_multiclass(objs, reads)
        self.assertAlmostEqual(x['total_usd'], sum(x['costs'].values()))
        self.assertAlmostEqual(x['total_usd'], x['daily'][-1]['cumulative_usd'])
        self.assertEqual(sum(x['object_days'].values()), len(objs) * len(reads))
        self.assertEqual(x['moves'], sum(x['transition_counts'].values()))

    def test_controller_overhead(self):
        a = self.run_one(days=30)
        b = self.run_one(days=30, config=MultiConfig(controller_cost_per_object_month=.10))
        self.assertAlmostEqual(b['total_usd'] - a['total_usd'], .10)

    def test_invalid_inputs(self):
        o = [Object('file', GIB)]
        with self.assertRaises(ValueError):
            simulate_multiclass(o, [[-1]])
        with self.assertRaises(ValueError):
            simulate_multiclass(o, [[0]], config=MultiConfig(forecast_days=0))
        with self.assertRaises(ValueError):
            simulate_multiclass(o, [[0]], prices=MultiPrices(glacier_storage=-.01))
        with self.assertRaises(ValueError):
            simulate_multiclass(o, [[0]], mode='unknown')

    def test_reproducible(self):
        self.assertEqual(self.run_one(days=180), self.run_one(days=180))


if __name__ == '__main__':
    unittest.main()

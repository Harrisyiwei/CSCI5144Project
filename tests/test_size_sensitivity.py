import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from validate_ibm_size_seeds import aggregate, seed_aggregate, SEEDS

class SizeSensitivityTests(unittest.TestCase):
    def test_seeds_are_unique(self):
        self.assertEqual(len(SEEDS), len(set(SEEDS)))
        self.assertIn(5144, SEEDS)

    def test_aggregation_keeps_sign(self):
        from validate_ml_generalization import WINDOWS
        rows = []
        for window in WINDOWS:
            for seed in SEEDS:
                rows.append(dict(window=window, seed=seed,
                                 rf_saving_vs_ewma_pct=10, rf_cheaper_than_ewma=True,
                                 rf_cheaper_than_it=False, rf_cheaper_than_fixed=True,
                                 fraction_eligible=.3,
                                 ewma_usd=2, random_forest_usd=1.8,
                                 intelligent_usd=1.5, fixed_glacier30_usd=2))
        bywin = aggregate(rows)
        byseed = seed_aggregate(rows)
        self.assertEqual(bywin[0]['rf_beats_ewma_in_seeds'], len(SEEDS))
        self.assertAlmostEqual(byseed[0]['rf_saving_vs_ewma_pct'], 10)
        self.assertEqual(bywin[0]['rf_beats_it_in_seeds'], 0)

if __name__ == '__main__': unittest.main()

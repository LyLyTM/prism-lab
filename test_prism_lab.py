import unittest
from fractions import Fraction
import prism_lab as P


class TestPrism(unittest.TestCase):
    def test_residual_share(self):
        self.assertEqual(P.residual_gap_share(P.RECOVERY_HIGH), Fraction(47, 5))
        self.assertEqual(P.residual_gap_share(P.RECOVERY_LOW), Fraction(12))

    def test_residual_points(self):
        self.assertEqual(P.residual_points(Fraction(5), P.RECOVERY_LOW),
                         Fraction(3, 5))
        self.assertEqual(P.residual_points(Fraction(10), P.RECOVERY_HIGH),
                         Fraction(47, 50))

    def test_efficiency(self):
        self.assertEqual(P.recovery_per_budget_point(P.RECOVERY_LOW),
                         Fraction(88, 5))
        self.assertEqual(P.recovery_per_budget_point(P.RECOVERY_HIGH),
                         Fraction(453, 25))

    def test_marginal_rest(self):
        self.assertEqual(P.marginal_rest_per_point(P.RECOVERY_HIGH),
                         Fraction(47, 475))
        self.assertEqual(P.marginal_rest_per_point(P.RECOVERY_LOW),
                         Fraction(12, 95))

    def test_diminishing(self):
        self.assertEqual(P.diminishing_ratio(P.RECOVERY_LOW), Fraction(418, 3))
        self.assertEqual(P.diminishing_ratio(P.RECOVERY_HIGH),
                         Fraction(8607, 47))

    def test_avg_bits_vit(self):
        self.assertEqual(P.avg_bits(Fraction(5, 100)), Fraction(23, 5))
        self.assertEqual(P.size_ratio_vs_bf16(Fraction(5, 100)),
                         Fraction(23, 80))

    def test_avg_bits_convnext(self):
        self.assertEqual(P.avg_bits(Fraction(2, 100)), Fraction(106, 25))
        self.assertEqual(P.size_ratio_vs_bf16(Fraction(2, 100)),
                         Fraction(53, 200))

    def test_avg_bits_8bit_restore(self):
        self.assertEqual(P.avg_bits(Fraction(5, 100), 4, 8), Fraction(21, 5))

    def test_breakeven_w8(self):
        self.assertEqual(P.breakeven_fraction_vs_w8(), Fraction(1, 3))
        self.assertEqual(P.avg_bits(Fraction(1, 3)), Fraction(8))

    def test_budget_ratio(self):
        self.assertEqual(P.VIT_CHANNEL_PCT / P.CONVNEXT_CHANNEL_PCT,
                         Fraction(5, 2))

    def test_memory_remaining(self):
        self.assertEqual(100 - P.MEMORY_SAVING_PCT, Fraction(32))
        # observed remaining exceeds pure bit arithmetic at 5% BF16 restore
        self.assertGreater(Fraction(32, 100),
                           P.size_ratio_vs_bf16(Fraction(5, 100)))

    def test_throughput_time(self):
        self.assertEqual(P.time_reduction_from_throughput(), Fraction(8, 33))

    def test_images_for_pp(self):
        self.assertEqual(P.images_for_pp(50000), Fraction(70))
        self.assertEqual(P.images_for_pp(5000), Fraction(7))

    def test_se_illustrative(self):
        self.assertAlmostEqual(P.accuracy_se_pp(50000, 0.85), 0.1597, places=3)
        self.assertGreater(P.accuracy_se_pp(50000, 0.85), 0.14)

    def test_rounding(self):
        lo, hi = P.rounding_interval(P.NVFP4_WITHIN_PP, 2)
        self.assertEqual((lo, hi), (Fraction("0.135"), Fraction("0.145")))
        lo, hi = P.rounding_interval(P.MEMORY_SAVING_PCT, 0)
        self.assertEqual((lo, hi), (Fraction("67.5"), Fraction("68.5")))

    def test_census_counts(self):
        self.assertEqual(len(P.GRANULARITIES), 5)
        self.assertEqual(len(P.MODELS), 2)


if __name__ == "__main__":
    unittest.main()

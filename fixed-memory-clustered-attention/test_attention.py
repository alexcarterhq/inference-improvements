"""Regression tests for the fixed-memory stream processor."""
import math
import unittest

from constant_attention import FixedAttention, dense, overflow_test, regression_checks


class StreamingAttentionTests(unittest.TestCase):
    def test_stream_accounting_and_bounds(self):
        regression_checks()

    def test_fixed_budget_across_long_stream(self):
        cache = FixedAttention([[-1.0], [1.0]], dv=2, window=16, exceptions=4, sinks=2)
        for n in range(1, 100_001):
            key = (-1.0 if n % 2 else 1.0) + 0.01 * (n % 7)
            cache.push([key], [key, 1.0])
            if n in (100, 1_000, 10_000, 100_000):
                sizes = (len(cache.sinks), len(cache.recent), len(cache.keep), len(cache.buckets))
                self.assertEqual(sizes, (2, 16, 4, 2))
                self.assertEqual(sum(b.n for b in cache.buckets), n - 22)
                y, bound = cache.read([0.5])
                self.assertTrue(all(math.isfinite(x) for x in (*y, bound)))
                self.assertAlmostEqual(y[1], 1.0, places=10)

    def test_constant_keys_keep_the_value_mean(self):
        cache = FixedAttention([[1.0, 0.0]], dv=1, window=0, exceptions=0)
        data = [([1.0, 0.0], [v]) for v in (2.0, 1.0, -6.0)]
        for key, value in data:
            cache.push(key, value)
        q = [-2.0, 1.0]
        y, bound = cache.read(q)
        self.assertAlmostEqual(y[0], dense(data, q)[0])
        self.assertEqual(bound, 0.0)

    def test_no_history(self):
        cache = FixedAttention([[0.0]], dv=1, window=1, exceptions=0)
        with self.assertRaises(ValueError):
            cache.read([1.0])

    def test_two_score_recovery_and_three_score_counterexample(self):
        overflow_test()


if __name__ == "__main__":
    unittest.main()

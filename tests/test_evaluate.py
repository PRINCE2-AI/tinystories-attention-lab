import unittest

from src.tinyattn.evaluate import fixed_starts


class FixedValidationWindowTests(unittest.TestCase):
    def test_fixed_starts_are_reproducible_and_in_bounds(self) -> None:
        starts = fixed_starts(1000, 32, 4, 5, seed=7)
        repeated = fixed_starts(1000, 32, 4, 5, seed=7)
        self.assertTrue((starts == repeated).all().item())
        self.assertGreaterEqual(starts.min().item(), 0)
        self.assertLess(starts.max().item(), 1000 - 32)

    def test_rejects_too_short_data(self) -> None:
        with self.assertRaisesRegex(ValueError, "needs more than"):
            fixed_starts(32, 32, 1, 1, seed=7)


if __name__ == "__main__":
    unittest.main()

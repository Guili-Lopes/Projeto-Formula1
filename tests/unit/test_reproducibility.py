from __future__ import annotations

import unittest

from src.f1_prediction.experiments.reproducibility import derive_seed, set_global_seed


class ReproducibilityTests(unittest.TestCase):
    def test_derived_seed_is_repeatable_and_race_specific(self) -> None:
        first = derive_seed(42, 2024, "Bahrain")
        second = derive_seed(42, 2024, "Bahrain")
        other = derive_seed(42, 2024, "Australia")

        self.assertEqual(first, second)
        self.assertNotEqual(first, other)

    def test_global_seed_audit(self) -> None:
        audit = set_global_seed(42)

        self.assertTrue(audit["python_random"])
        self.assertTrue(audit["numpy"])
        self.assertFalse(audit["torch"])


if __name__ == "__main__":
    unittest.main()

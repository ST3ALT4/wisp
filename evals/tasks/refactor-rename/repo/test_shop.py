import unittest

from shop.pricing import calc


class PricingTest(unittest.TestCase):
    def test_calc(self):
        self.assertEqual(calc(120, 0.2), 100)


if __name__ == "__main__":
    unittest.main()

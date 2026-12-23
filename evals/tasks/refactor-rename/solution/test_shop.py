import unittest

from shop.pricing import net_price


class PricingTest(unittest.TestCase):
    def test_net_price(self):
        self.assertEqual(net_price(120, 0.2), 100)


if __name__ == "__main__":
    unittest.main()

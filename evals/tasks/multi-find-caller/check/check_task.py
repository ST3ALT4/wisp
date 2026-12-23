import unittest
from app.cart import Cart
from app.checkout import total_cents
from app.shipping import shipping_fee


class T(unittest.TestCase):
    def total(self, *lines):
        cart = Cart()
        for line in lines:
            cart.add(*line)
        return total_cents(cart)

    def test_totals(self):
        self.assertEqual(self.total((6000, 1), (6000, 1)), 12000)
        self.assertEqual(self.total((2000, 6)), 12000)
        self.assertEqual(self.total((1000, 1), (1000, 1)), 2700)
        self.assertEqual(self.total((10000, 1)), 10700)

    def test_shipping_units(self):
        self.assertEqual((shipping_fee(101), shipping_fee(100)), (0, 7))


unittest.main()

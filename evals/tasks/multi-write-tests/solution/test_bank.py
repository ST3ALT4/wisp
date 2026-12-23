import unittest

from bank import Account


class AccountTest(unittest.TestCase):
    def test_deposit_and_withdraw(self):
        a = Account(10)
        a.deposit(5)
        self.assertEqual(a.balance, 15)
        a.withdraw(15)
        self.assertEqual(a.balance, 0)

    def test_errors(self):
        self.assertRaises(ValueError, Account, -1)
        a = Account(10)
        for amount in (0, -1):
            self.assertRaises(ValueError, a.deposit, amount)
            self.assertRaises(ValueError, a.withdraw, amount)
        self.assertRaises(ValueError, a.withdraw, 11)
        self.assertEqual(a.balance, 10)


if __name__ == "__main__":
    unittest.main()

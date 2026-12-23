import unittest
import subprocess
import sys

from shop import export, invoice, pricing


class T(unittest.TestCase):
    def test_works(self):
        self.assertEqual(pricing.net_price(120, 0.2), 100)
        self.assertEqual(invoice.invoice([("a", 120)], 0.2), [("a", 100)])
        self.assertEqual(export.row("a", 120, 0.2), "a;100.00")
        self.assertEqual(export.HEADER, "name;calculated")

    def test_old_name_gone(self):
        self.assertFalse(hasattr(pricing, "calc"))

    def test_project_tests_pass(self):
        subprocess.run([sys.executable, "test_shop.py"], check=True, capture_output=True)


unittest.main()

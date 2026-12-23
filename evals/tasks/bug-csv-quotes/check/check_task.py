import unittest
import subprocess
import sys


class T(unittest.TestCase):
    def total(self, path):
        return subprocess.check_output([sys.executable, "report.py", path], text=True).strip()

    def test_given_file(self):
        self.assertEqual(self.total("sales.csv"), "40.00")

    def test_other_file(self):
        with open("other.csv", "w") as f:
            f.write('date,customer,amount\n2024-01-01,"a, b, c",1.00\n2024-01-01,d,2.00\n')
        self.assertEqual(self.total("other.csv"), "3.00")


unittest.main()

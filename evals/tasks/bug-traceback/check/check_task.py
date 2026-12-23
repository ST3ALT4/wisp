import unittest
import json
import subprocess
import sys


class T(unittest.TestCase):
    def test_output(self):
        out = subprocess.check_output([sys.executable, "main.py"], text=True)
        self.assertEqual(out, "Ann <ann@example.com>\nBob <>\nCy <>\n")

    def test_data_untouched(self):
        with open("users.json") as f:
            self.assertEqual(json.load(f)["users"][1], {"name": "Bob"})


unittest.main()

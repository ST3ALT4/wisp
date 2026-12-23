import unittest
import json
import subprocess
import sys


class T(unittest.TestCase):
    def run_wc(self, *args):
        with open("in.txt", "w") as f:
            f.write("a b\nc\n")
        return subprocess.check_output([sys.executable, "wc.py", *args], text=True)

    def test_json(self):
        self.assertEqual(json.loads(self.run_wc("--json", "in.txt")), {"lines": 2, "words": 3, "chars": 6})

    def test_text(self):
        self.assertEqual(self.run_wc("in.txt"), "2 3 6 in.txt\n")


unittest.main()

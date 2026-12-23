import unittest
from unittest import mock

import logs

LINES = ["d ERROR x\n", "\n", "d error\n", "junk\n", "d INFO a b c\n"]


class T(unittest.TestCase):
    def test_lines(self):
        self.assertEqual(logs.count_levels(iter(LINES)), {"ERROR": 2, "INFO": 1})

    def test_file(self):
        with open("x.log", "w") as f:
            f.writelines(LINES)
        self.assertEqual(logs.summarize("x.log"), {"ERROR": 2, "INFO": 1})

    def test_summarize_uses_it(self):
        with mock.patch.object(logs, "count_levels", return_value="used"):
            self.assertEqual(logs.summarize("check_task.py"), "used")


unittest.main()

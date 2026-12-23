import unittest
from duration import parse_duration


class T(unittest.TestCase):
    def test_good(self):
        for text, want in [("1h30m", 5400), ("45s", 45), ("2d", 172800), ("1d1h1m1s", 90061), ("0s", 0), ("90m", 5400)]:
            self.assertEqual(parse_duration(text), want, text)

    def test_bad(self):
        for text in ["", " ", "5", "h", "1m1h", "1h1h", "1.5h", "-1s", "1h 30m", "1x", "1hm"]:
            with self.assertRaises(ValueError, msg=repr(text)):
                parse_duration(text)


unittest.main()

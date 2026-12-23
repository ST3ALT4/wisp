import unittest
from roman import from_roman, to_roman


class T(unittest.TestCase):
    def test_known(self):
        self.assertEqual([to_roman(n) for n in (4, 9, 14, 1994, 3999)], ["IV", "IX", "XIV", "MCMXCIV", "MMMCMXCIX"])

    def test_round_trip(self):
        for n in range(1, 4000):
            self.assertEqual(from_roman(to_roman(n)), n)

    def test_bad(self):
        for n in (0, -1, 4000):
            self.assertRaises(ValueError, to_roman, n)
        for s in ("", "IIII", "IC", "VX", "ABC", "MMMM"):
            self.assertRaises(ValueError, from_roman, s)


unittest.main()

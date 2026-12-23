import unittest
from stats import mean, median


class T(unittest.TestCase):
    def test_values(self):
        self.assertEqual(median([3, 1, 2]), 2)
        self.assertEqual(median([4, 1, 3, 2]), 2.5)
        self.assertEqual(mean([1, 2, 3]), 2)

    def test_input_untouched(self):
        data = [3, 1, 2]
        median(data)
        self.assertEqual(data, [3, 1, 2])

    def test_empty(self):
        with self.assertRaises(ValueError):
            median([])


unittest.main()

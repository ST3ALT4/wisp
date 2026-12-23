import unittest
from intervals import merge, total_length


class T(unittest.TestCase):
    def check(self, given, want):
        self.assertEqual([tuple(i) for i in merge(given)], want)

    def test_merge(self):
        self.check([], [])
        self.check([(3, 5), (1, 3)], [(1, 5)])
        self.check([(1, 10), (2, 3), (4, 5)], [(1, 10)])
        self.check([(5, 6), (1, 2)], [(1, 2), (5, 6)])

    def test_input_untouched(self):
        data = [(3, 5), (1, 3)]
        merge(data)
        self.assertEqual(data, [(3, 5), (1, 3)])

    def test_total(self):
        self.assertEqual(total_length([(0, 2), (1, 4), (10, 11)]), 5)


unittest.main()

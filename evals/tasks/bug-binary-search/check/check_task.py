import unittest
import signal

from search import find


class Counting(list):
    reads = 0

    def __getitem__(self, i):
        Counting.reads += 1
        return super().__getitem__(i)

    def __iter__(self):
        raise AssertionError("must not scan the list")


class T(unittest.TestCase):
    def setUp(self):
        signal.alarm(10)

    def test_find(self):
        self.assertEqual([find([1, 3, 5], v) for v in (0, 1, 2, 3, 5, 6)], [-1, 0, -1, 1, 2, -1])
        self.assertEqual((find([], 1), find([1], 1), find([2, 2, 2, 2], 2), find([1, 2, 2, 3], 2)), (-1, 0, 0, 1))

    def test_is_binary(self):
        self.assertEqual(find(Counting(range(100000)), 777), 777)
        self.assertLess(Counting.reads, 100)


unittest.main()

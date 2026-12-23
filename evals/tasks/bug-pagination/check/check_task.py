import unittest
from paging import page, page_count


class T(unittest.TestCase):
    def test_counts(self):
        self.assertEqual([page_count(n, 3) for n in (0, 1, 3, 4, 6, 7)], [0, 1, 1, 2, 2, 3])

    def test_pages(self):
        items = list(range(7))
        self.assertEqual(page(items, 3, 3), [6])
        self.assertEqual(page(items, 1, 3), [0, 1, 2])
        self.assertEqual(page(items, 4, 3), [])
        self.assertEqual(page(items, 0, 3), [])


unittest.main()

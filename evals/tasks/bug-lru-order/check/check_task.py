import unittest
from lru import LRU


class T(unittest.TestCase):
    def test_read_counts(self):
        c = LRU(2)
        c.put("a", 1)
        c.put("b", 2)
        self.assertEqual(c.get("a"), 1)
        c.put("c", 3)
        self.assertEqual((c.get("a"), c.get("b"), c.get("c")), (1, None, 3))

    def test_overwrite_counts(self):
        c = LRU(2)
        c.put("a", 1)
        c.put("b", 2)
        c.put("a", 9)
        c.put("c", 3)
        self.assertEqual((c.get("a"), c.get("b")), (9, None))

    def test_stored_none_and_default(self):
        c = LRU(2)
        c.put("a", None)
        self.assertIsNone(c.get("a", 5))
        self.assertEqual(c.get("zz", 5), 5)


unittest.main()

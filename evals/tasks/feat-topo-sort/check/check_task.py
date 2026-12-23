import unittest
from toposort import toposort


class T(unittest.TestCase):
    def test_orders(self):
        self.assertEqual(list(toposort({})), [])
        self.assertEqual(list(toposort({"app": ["lib", "core"], "lib": ["core"]})), ["core", "lib", "app"])
        self.assertEqual(list(toposort({"b": [], "a": [], "c": ["b"]})), ["a", "b", "c"])
        self.assertEqual(list(toposort({"a": ["z"], "b": []})), ["b", "z", "a"])
        self.assertEqual(list(toposort({"a": ["b", "b"]})), ["b", "a"])

    def test_cycle(self):
        for deps in ({"a": ["a"]}, {"a": ["b"], "b": ["a"], "c": []}):
            self.assertRaises(ValueError, toposort, deps)


unittest.main()

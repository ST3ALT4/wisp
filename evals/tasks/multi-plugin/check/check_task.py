import unittest
from exporters import export


class T(unittest.TestCase):
    def test_yaml(self):
        self.assertEqual(export("yaml", {"b": 1, "a": "x"}).rstrip("\n"), "b: 1\na: x")

    def test_others(self):
        self.assertEqual(export("csv", {"a": 1}), "a,1")
        self.assertEqual(export("json", {"a": 1}), '{"a": 1}')
        self.assertRaises(ValueError, export, "xml", {})


unittest.main()

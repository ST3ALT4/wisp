import unittest
from notes import Note


class T(unittest.TestCase):
    def test_independent(self):
        a, b = Note("a").tag("x"), Note("b")
        self.assertEqual((a.tags, b.tags), (["x"], []))

    def test_given_tags_and_dedup(self):
        self.assertEqual(Note("a", ["x"]).tag("y").tag("x").tags, ["x", "y"])


unittest.main()

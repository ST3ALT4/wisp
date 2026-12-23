import unittest
import json

from todo.store import Store
from todo.view import render


class T(unittest.TestCase):
    def test_round_trip(self):
        s = Store()
        s.add("a")
        s.add("b", due="2024-05-01").done = True
        s.save("t.json")
        got = Store.load("t.json").items
        self.assertEqual([(i.title, i.done, i.due) for i in got], [("a", False, None), ("b", True, "2024-05-01")])
        self.assertEqual([render(i) for i in got], ["[ ] a", "[x] b (due 2024-05-01)"])

    def test_old_file(self):
        with open("old.json", "w") as f:
            json.dump([{"title": "a", "done": True}], f)
        self.assertEqual(render(Store.load("old.json").items[0]), "[x] a")


unittest.main()

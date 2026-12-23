import unittest
from retry import retry


class T(unittest.TestCase):
    def calls(self, fail, **kw):
        seen = []

        def fn():
            seen.append(1)
            if len(seen) <= fail:
                raise KeyError(len(seen))
            return "ok"

        try:
            return retry(fn, **kw), len(seen)
        except KeyError as e:
            return e.args[0], len(seen)

    def test_counts(self):
        self.assertEqual(self.calls(0), ("ok", 1))
        self.assertEqual(self.calls(2), ("ok", 3))
        self.assertEqual(self.calls(9), (3, 3))
        self.assertEqual(self.calls(9, attempts=1), (1, 1))

    def test_other_errors_pass_through_at_once(self):
        self.assertEqual(self.calls(9, errors=(ValueError,)), (1, 1))


unittest.main()

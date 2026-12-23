import unittest
from textutil import slugify, truncate


class T(unittest.TestCase):
    def test_slugify(self):
        for text, want in [("Hello, World!", "hello-world"), ("  a__b  ", "a-b"), ("", ""), ("!!!", ""), ("C3 PO", "c3-po")]:
            self.assertEqual(slugify(text), want)

    def test_old_function_kept(self):
        self.assertEqual(truncate("abcdefgh", 6), "abc...")


unittest.main()

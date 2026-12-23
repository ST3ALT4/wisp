import unittest
import shapes_report as s
from formatting import format_row


class T(unittest.TestCase):
    def test_output(self):
        self.assertEqual(s.area_row(" big box ", 1234.5), "Big Box   |    1,234.50 m2")
        self.assertEqual(s.perimeter_row("a", 1), "A         |        1.00 m")
        self.assertEqual(s.volume_row("a", 1), "A         |        1.00 m3")
        self.assertEqual(format_row("a", 1, "kg"), "A         |        1.00 kg")

    def test_no_copies_left(self):
        with open("shapes_report.py") as f:
            text = f.read()
        self.assertNotIn("rjust", text)
        self.assertGreaterEqual(text.count("format_row("), 3)


unittest.main()

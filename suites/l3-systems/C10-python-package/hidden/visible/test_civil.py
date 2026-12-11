import unittest

from cadence.civil import (Date, DateTime, days_in_month, is_leap, nth_weekday_of_month,
                           parse_date, parse_datetime, week_start)
from cadence.errors import ParseError


class LeapAndLengthTests(unittest.TestCase):
    def test_leap_years(self):
        self.assertTrue(is_leap(2024))
        self.assertTrue(is_leap(2000))
        self.assertFalse(is_leap(1900))
        self.assertFalse(is_leap(2023))

    def test_days_in_month(self):
        self.assertEqual(days_in_month(2024, 2), 29)
        self.assertEqual(days_in_month(2023, 2), 28)
        self.assertEqual(days_in_month(2023, 4), 30)
        self.assertEqual(days_in_month(2023, 12), 31)


class DateTests(unittest.TestCase):
    def test_ordinal_round_trip(self):
        for n in range(1, 3_000_000, 4999):
            self.assertEqual(Date.from_ordinal(n).ordinal(), n)

    def test_known_weekdays(self):
        self.assertEqual(Date(1, 1, 1).weekday(), 0)
        self.assertEqual(Date(2024, 1, 1).weekday(), 0)
        self.assertEqual(Date(2024, 2, 29).weekday(), 3)
        self.assertEqual(Date(2000, 1, 1).weekday(), 5)

    def test_add_days_crosses_years(self):
        self.assertEqual(Date(2023, 12, 31).add_days(1), Date(2024, 1, 1))
        self.assertEqual(Date(2024, 3, 1).add_days(-1), Date(2024, 2, 29))

    def test_add_months_clamps(self):
        self.assertEqual(Date(2024, 1, 31).add_months(1), Date(2024, 2, 29))
        self.assertEqual(Date(2023, 1, 31).add_months(1), Date(2023, 2, 28))
        self.assertEqual(Date(2024, 3, 31).add_months(-1), Date(2024, 2, 29))
        self.assertEqual(Date(2024, 11, 15).add_months(3), Date(2025, 2, 15))

    def test_invalid_dates_rejected(self):
        with self.assertRaises(ValueError):
            Date(2023, 2, 29)
        with self.assertRaises(ValueError):
            Date(2023, 13, 1)

    def test_immutable_and_hashable(self):
        d = Date(2024, 5, 6)
        with self.assertRaises(AttributeError):
            d.day = 7
        self.assertEqual(len({d, Date(2024, 5, 6)}), 1)

    def test_ordering(self):
        self.assertLess(Date(2024, 1, 1), Date(2024, 1, 2))
        self.assertGreater(Date(2025, 1, 1), Date(2024, 12, 31))


class DateTimeTests(unittest.TestCase):
    def test_minute_arithmetic(self):
        dt = DateTime(2024, 12, 31, 23, 30)
        self.assertEqual(dt.add_minutes(45), DateTime(2025, 1, 1, 0, 15))
        self.assertEqual(dt.add_hours(-24), DateTime(2024, 12, 30, 23, 30))

    def test_add_months_keeps_time(self):
        self.assertEqual(DateTime(2024, 1, 31, 7, 5).add_months(1), DateTime(2024, 2, 29, 7, 5))

    def test_formatting(self):
        dt = DateTime(2024, 3, 9, 8, 5)
        self.assertEqual(dt.isoformat(), "2024-03-09T08:05")
        self.assertEqual(dt.compact(), "20240309T0805")

    def test_replace(self):
        self.assertEqual(DateTime(2024, 3, 9, 8, 5).replace(hour=10), DateTime(2024, 3, 9, 10, 5))


class ParsingTests(unittest.TestCase):
    def test_parse_date_forms(self):
        self.assertEqual(parse_date("2024-02-29"), Date(2024, 2, 29))
        self.assertEqual(parse_date("20240229"), Date(2024, 2, 29))

    def test_parse_datetime_forms(self):
        self.assertEqual(parse_datetime("20240229T1305"), DateTime(2024, 2, 29, 13, 5))
        self.assertEqual(parse_datetime("2024-02-29T13:05"), DateTime(2024, 2, 29, 13, 5))
        self.assertEqual(parse_datetime("2024-02-29"), DateTime(2024, 2, 29, 0, 0))

    def test_parse_errors(self):
        for bad in ("2023-02-29", "2024-1-1", "20240101T25", "20240101T2400", "x"):
            with self.assertRaises(ParseError, msg=bad):
                parse_datetime(bad)


class HelperTests(unittest.TestCase):
    def test_week_start(self):
        self.assertEqual(week_start(Date(2024, 1, 4)), Date(2024, 1, 1))
        self.assertEqual(week_start(Date(2024, 1, 4), wkst=6), Date(2023, 12, 31))

    def test_nth_weekday(self):
        self.assertEqual(nth_weekday_of_month(2024, 11, 3, 4), Date(2024, 11, 28))
        self.assertEqual(nth_weekday_of_month(2024, 5, 0, -1), Date(2024, 5, 27))
        self.assertIsNone(nth_weekday_of_month(2024, 2, 0, 5))


if __name__ == "__main__":
    unittest.main()

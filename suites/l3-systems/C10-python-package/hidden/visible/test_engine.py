"""Occurrence generation, holiday calendars and descriptions."""

import unittest

from cadence import (CalendarRegistry, Date, DateTime, HolidayCalendar, ParseError, Schedule,
                     ScheduleError, ValidationError, describe, parse_rule)

US_TEXT = """
# a small, made-up subset
fixed 01-01 observed
fixed 07-04 observed
fixed 12-25 observed
nth 11 TH 4
nth 05 MO -1
date 2024-11-29
"""


def us_registry():
    return CalendarRegistry([HolidayCalendar.from_text("us", US_TEXT)])


def dts(*items):
    return [DateTime(*item) for item in items]


class HolidayTests(unittest.TestCase):
    def setUp(self):
        self.cal = HolidayCalendar.from_text("us", US_TEXT)

    def test_holidays_in_2024(self):
        self.assertEqual(self.cal.holidays_in(2024), [
            Date(2024, 1, 1), Date(2024, 5, 27), Date(2024, 7, 4), Date(2024, 11, 28),
            Date(2024, 11, 29), Date(2024, 12, 25)])

    def test_observed_shifts(self):
        # 2026-07-04 is a Saturday, 2027-12-25 a Saturday, 2022-01-01 a Saturday.
        self.assertTrue(self.cal.is_holiday(Date(2026, 7, 3)))
        self.assertFalse(self.cal.is_holiday(Date(2026, 7, 4)))
        self.assertTrue(self.cal.is_holiday(Date(2027, 12, 24)))
        self.assertTrue(self.cal.is_holiday(Date(2021, 12, 31)))
        self.assertIn(Date(2021, 12, 31), self.cal.holidays_in(2021))
        self.assertNotIn(Date(2022, 1, 1), self.cal.holidays_in(2022))

    def test_unobserved_fixed(self):
        cal = HolidayCalendar("x").add_fixed(7, 4)
        self.assertTrue(cal.is_holiday(Date(2026, 7, 4)))
        self.assertFalse(cal.is_holiday(Date(2026, 7, 3)))

    def test_text_errors(self):
        for text in ("fixed 13-01", "nth 11 XX 4", "bogus", "fixed 07-04 maybe",
                     "date 2024-02-30"):
            with self.assertRaises(ParseError, msg=text):
                HolidayCalendar.from_text("bad", text)

    def test_registry(self):
        registry = us_registry()
        self.assertIn("us", registry)
        self.assertEqual(registry.names(), ["us"])
        with self.assertRaises(ScheduleError):
            registry.get("uk")
        with self.assertRaises(ScheduleError):
            registry.register(HolidayCalendar("us"))


class FrequencyTests(unittest.TestCase):
    def take(self, text, n=10, registry=None):
        return Schedule.parse(text, registry).take(n)

    def test_daily_count(self):
        self.assertEqual(self.take("DTSTART=20240130T0800;FREQ=DAILY;COUNT=3"),
                         dts((2024, 1, 30, 8, 0), (2024, 1, 31, 8, 0), (2024, 2, 1, 8, 0)))

    def test_daily_with_filters_and_times(self):
        got = self.take("DTSTART=20240101T0000;FREQ=DAILY;BYDAY=SA,SU;BYHOUR=10,14;COUNT=4")
        self.assertEqual(got, dts((2024, 1, 6, 10, 0), (2024, 1, 6, 14, 0),
                                  (2024, 1, 7, 10, 0), (2024, 1, 7, 14, 0)))

    def test_weekly_interval(self):
        got = self.take("DTSTART=20240105T0900;FREQ=WEEKLY;INTERVAL=2;BYDAY=MO,FR;COUNT=6")
        self.assertEqual(got, dts((2024, 1, 5, 9, 0), (2024, 1, 15, 9, 0), (2024, 1, 19, 9, 0),
                                  (2024, 1, 29, 9, 0), (2024, 2, 2, 9, 0), (2024, 2, 12, 9, 0)))

    def test_weekly_wkst_matters(self):
        mo = self.take("DTSTART=20240102T0900;FREQ=WEEKLY;INTERVAL=2;BYDAY=TU,SU;COUNT=4")
        su = self.take("DTSTART=20240102T0900;FREQ=WEEKLY;INTERVAL=2;BYDAY=TU,SU;WKST=SU;"
                       "COUNT=4")
        self.assertEqual(mo, dts((2024, 1, 2, 9, 0), (2024, 1, 7, 9, 0),
                                 (2024, 1, 16, 9, 0), (2024, 1, 21, 9, 0)))
        self.assertEqual(su, dts((2024, 1, 2, 9, 0), (2024, 1, 14, 9, 0),
                                 (2024, 1, 16, 9, 0), (2024, 1, 28, 9, 0)))

    def test_weekly_default_weekday(self):
        got = self.take("DTSTART=20240103T1200;FREQ=WEEKLY;COUNT=3")
        self.assertEqual(got, dts((2024, 1, 3, 12, 0), (2024, 1, 10, 12, 0),
                                  (2024, 1, 17, 12, 0)))

    def test_monthly_default_day(self):
        got = self.take("DTSTART=20240115T0930;FREQ=MONTHLY;COUNT=3")
        self.assertEqual(got, dts((2024, 1, 15, 9, 30), (2024, 2, 15, 9, 30),
                                  (2024, 3, 15, 9, 30)))

    def test_monthly_monthday_skips_short_months(self):
        got = self.take("DTSTART=20240101T0000;FREQ=MONTHLY;BYMONTHDAY=31;COUNT=4")
        self.assertEqual(got, dts((2024, 1, 31, 0, 0), (2024, 3, 31, 0, 0),
                                  (2024, 5, 31, 0, 0), (2024, 7, 31, 0, 0)))

    def test_monthly_negative_monthday(self):
        got = self.take("DTSTART=20240101T0000;FREQ=MONTHLY;BYMONTHDAY=-1;COUNT=3")
        self.assertEqual(got, dts((2024, 1, 31, 0, 0), (2024, 2, 29, 0, 0),
                                  (2024, 3, 31, 0, 0)))

    def test_monthly_last_friday(self):
        got = self.take("DTSTART=20240101T0000;FREQ=MONTHLY;BYDAY=-1FR;BYHOUR=17;COUNT=3")
        self.assertEqual(got, dts((2024, 1, 26, 17, 0), (2024, 2, 23, 17, 0),
                                  (2024, 3, 29, 17, 0)))

    def test_monthly_friday_13th(self):
        got = self.take("DTSTART=20240101T0000;FREQ=MONTHLY;BYDAY=FR;BYMONTHDAY=13;COUNT=3")
        self.assertEqual(got, dts((2024, 9, 13, 0, 0), (2024, 12, 13, 0, 0),
                                  (2025, 6, 13, 0, 0)))

    def test_yearly_thanksgiving(self):
        got = self.take("DTSTART=20240101T0000;FREQ=YEARLY;BYMONTH=11;BYDAY=4TH;COUNT=3")
        self.assertEqual(got, dts((2024, 11, 28, 0, 0), (2025, 11, 27, 0, 0),
                                  (2026, 11, 26, 0, 0)))

    def test_yearly_default(self):
        got = self.take("DTSTART=20230710T0600;FREQ=YEARLY;INTERVAL=2;COUNT=3")
        self.assertEqual(got, dts((2023, 7, 10, 6, 0), (2025, 7, 10, 6, 0),
                                  (2027, 7, 10, 6, 0)))

    def test_hourly(self):
        got = self.take("DTSTART=20240101T2215;FREQ=HOURLY;INTERVAL=2;COUNT=3")
        self.assertEqual(got, dts((2024, 1, 1, 22, 15), (2024, 1, 2, 0, 15),
                                  (2024, 1, 2, 2, 15)))

    def test_hourly_byminute(self):
        got = self.take("DTSTART=20240101T0010;FREQ=HOURLY;BYMINUTE=0,30;COUNT=3")
        self.assertEqual(got, dts((2024, 1, 1, 0, 30), (2024, 1, 1, 1, 0),
                                  (2024, 1, 1, 1, 30)))

    def test_until_inclusive(self):
        got = self.take("DTSTART=20240101T0900;FREQ=DAILY;UNTIL=20240103T0900", 10)
        self.assertEqual(len(got), 3)
        got = self.take("DTSTART=20240101T0900;FREQ=DAILY;UNTIL=20240103T0859", 10)
        self.assertEqual(len(got), 2)

    def test_dtstart_not_matching_is_skipped(self):
        got = self.take("DTSTART=20240101T0900;FREQ=WEEKLY;BYDAY=WE;COUNT=1")
        self.assertEqual(got, dts((2024, 1, 3, 9, 0)))

    def test_impossible_rule_terminates(self):
        got = self.take("DTSTART=20240101T0000;FREQ=MONTHLY;BYMONTH=2;BYMONTHDAY=30", 3)
        self.assertEqual(got, [])

    def test_invalid_rule_rejected(self):
        with self.assertRaises(ValidationError):
            Schedule.parse("DTSTART=20240101;FREQ=DAILY;BYHOUR=25")


class CalendarExclusionTests(unittest.TestCase):
    def test_excluded_dates_do_not_count(self):
        s = Schedule.parse("DTSTART=20241125T0900;FREQ=DAILY;BYDAY=MO,TU,WE,TH,FR;"
                           "EXCAL=us;COUNT=5", us_registry())
        self.assertEqual(s.take(10), dts((2024, 11, 25, 9, 0), (2024, 11, 26, 9, 0),
                                         (2024, 11, 27, 9, 0), (2024, 12, 2, 9, 0),
                                         (2024, 12, 3, 9, 0)))

    def test_requires_registry(self):
        with self.assertRaises(ScheduleError):
            Schedule.parse("DTSTART=20240101;FREQ=DAILY;EXCAL=us")


class QueryTests(unittest.TestCase):
    def test_next_after_and_between_infinite(self):
        s = Schedule.parse("DTSTART=20240101T0900;FREQ=WEEKLY;BYDAY=MO,TH")
        self.assertEqual(s.next_after(DateTime(2030, 6, 5, 12, 0)), DateTime(2030, 6, 6, 9, 0))
        self.assertEqual(s.next_after(DateTime(2030, 6, 6, 9, 0)), DateTime(2030, 6, 10, 9, 0))
        self.assertEqual(s.between(DateTime(2030, 6, 1), DateTime(2030, 6, 11)),
                         dts((2030, 6, 3, 9, 0), (2030, 6, 6, 9, 0), (2030, 6, 10, 9, 0)))

    def test_next_after_before_start(self):
        s = Schedule.parse("DTSTART=20240101T0900;FREQ=DAILY")
        self.assertEqual(s.next_after(DateTime(2000, 1, 1)), DateTime(2024, 1, 1, 9, 0))

    def test_count_respected_by_queries(self):
        s = Schedule.parse("DTSTART=20240101T0900;FREQ=DAILY;COUNT=3")
        self.assertIsNone(s.next_after(DateTime(2024, 1, 3, 9, 0)))
        self.assertEqual(len(s.between(DateTime(2024, 1, 1), DateTime(2025, 1, 1))), 3)

    def test_between_half_open(self):
        s = Schedule.parse("DTSTART=20240101T0900;FREQ=DAILY")
        got = s.between(DateTime(2024, 1, 2, 9, 0), DateTime(2024, 1, 4, 9, 0))
        self.assertEqual(got, dts((2024, 1, 2, 9, 0), (2024, 1, 3, 9, 0)))
        self.assertEqual(s.between(DateTime(2024, 1, 4), DateTime(2024, 1, 2)), [])

    def test_seek_matches_iteration(self):
        texts = [
            "DTSTART=20240101T0900;FREQ=WEEKLY;INTERVAL=3;BYDAY=MO,SA",
            "DTSTART=20240110T0700;FREQ=DAILY;INTERVAL=4",
            "DTSTART=20240101T0005;FREQ=HOURLY;INTERVAL=7",
            "DTSTART=20240105T0000;FREQ=MONTHLY;INTERVAL=2;BYDAY=1MO,-1FR",
            "DTSTART=20240301T1200;FREQ=YEARLY;BYMONTH=3,9;BYMONTHDAY=1,15",
        ]
        for text in texts:
            s = Schedule.parse(text)
            series = s.take(60)
            for i in range(1, len(series)):
                probe = series[i - 1]
                self.assertEqual(s.next_after(probe), series[i], text)
            window = s.between(series[10], series[40])
            self.assertEqual(window, series[10:40], text)


class DescribeTests(unittest.TestCase):
    def d(self, text):
        return describe(parse_rule(text))

    def test_examples(self):
        self.assertEqual(self.d("DTSTART=20240101T0900;FREQ=DAILY"),
                         "every day at 09:00, starting 2024-01-01T09:00")
        self.assertEqual(
            self.d("DTSTART=20240101T0830;FREQ=WEEKLY;INTERVAL=2;BYDAY=FR,MO;COUNT=6"),
            "every 2 weeks on Monday and Friday at 08:30, starting 2024-01-01T08:30, 6 times")
        self.assertEqual(
            self.d("DTSTART=20240126T1700;FREQ=MONTHLY;BYDAY=-1FR"),
            "every month on the last Friday at 17:00, starting 2024-01-26T17:00")
        self.assertEqual(
            self.d("DTSTART=20240301T0000;FREQ=YEARLY;BYMONTH=6,3;BYMONTHDAY=1;"
                   "UNTIL=20301231T0000;EXCAL=us"),
            "every year in March and June on day 1 at 00:00, starting 2024-03-01T00:00, "
            "until 2030-12-31T00:00, excluding holidays in 'us'")

    def test_defaults_and_hourly(self):
        self.assertEqual(self.d("DTSTART=20240131T0700;FREQ=MONTHLY;COUNT=1"),
                         "every month on day 31 at 07:00, starting 2024-01-31T07:00, once")
        self.assertEqual(self.d("DTSTART=20240101T0015;FREQ=HOURLY;INTERVAL=5;BYHOUR=0,5"),
                         "every 5 hours at minute 15 during hour 0 and 5, "
                         "starting 2024-01-01T00:15")
        self.assertEqual(self.d("DTSTART=20240103T0900;FREQ=WEEKLY;BYHOUR=9,18;BYMINUTE=30"),
                         "every week on Wednesday at 09:30 and 18:30, "
                         "starting 2024-01-03T09:00")


if __name__ == "__main__":
    unittest.main()

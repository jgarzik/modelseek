"""Hidden tests: MONTHLY/YEARLY default day must be DTSTART's day, clamped per month."""

import unittest

from tests.ms_safe import SafeTestCase
from cadence import DateTime, Schedule, Scheduler


def dts(*items):
    return [DateTime(*item) for item in items]


class MonthlyAnchorTests(SafeTestCase):
    def test_monthly_31st_iteration(self):
        s = Schedule.parse("DTSTART=20240131T0900;FREQ=MONTHLY;COUNT=7")
        self.assertEqual(s.take(10), dts(
            (2024, 1, 31, 9, 0), (2024, 2, 29, 9, 0), (2024, 3, 31, 9, 0),
            (2024, 4, 30, 9, 0), (2024, 5, 31, 9, 0), (2024, 6, 30, 9, 0),
            (2024, 7, 31, 9, 0)))

    def test_monthly_interval_two(self):
        s = Schedule.parse("DTSTART=20230831T0600;FREQ=MONTHLY;INTERVAL=2;COUNT=7")
        self.assertEqual(s.take(10), dts(
            (2023, 8, 31, 6, 0), (2023, 10, 31, 6, 0), (2023, 12, 31, 6, 0),
            (2024, 2, 29, 6, 0), (2024, 4, 30, 6, 0), (2024, 6, 30, 6, 0),
            (2024, 8, 31, 6, 0)))

    def test_monthly_with_bymonth(self):
        s = Schedule.parse("DTSTART=20240131T0900;FREQ=MONTHLY;BYMONTH=1,3,5")
        self.assertEqual(s.take(4), dts(
            (2024, 1, 31, 9, 0), (2024, 3, 31, 9, 0), (2024, 5, 31, 9, 0),
            (2025, 1, 31, 9, 0)))

    def test_monthly_queries_agree_with_iteration(self):
        s = Schedule.parse("DTSTART=20240131T0900;FREQ=MONTHLY")
        series = s.take(30)
        self.assertEqual(series[2], DateTime(2024, 3, 31, 9, 0))
        for i in range(1, len(series)):
            self.assertEqual(s.next_after(series[i - 1]), series[i])
        self.assertEqual(s.next_after(DateTime(2024, 3, 1)), DateTime(2024, 3, 31, 9, 0))
        self.assertEqual(s.between(DateTime(2024, 3, 1), DateTime(2024, 9, 1)), dts(
            (2024, 3, 31, 9, 0), (2024, 4, 30, 9, 0), (2024, 5, 31, 9, 0),
            (2024, 6, 30, 9, 0), (2024, 7, 31, 9, 0), (2024, 8, 31, 9, 0)))
        self.assertEqual(s.between(series[5], series[25]), series[5:25])

    def test_monthly_30th(self):
        s = Schedule.parse("DTSTART=20240130T1200;FREQ=MONTHLY;COUNT=3")
        self.assertEqual(s.take(3), dts((2024, 1, 30, 12, 0), (2024, 2, 29, 12, 0),
                                        (2024, 3, 30, 12, 0)))


class YearlyAnchorTests(SafeTestCase):
    def test_yearly_feb29(self):
        s = Schedule.parse("DTSTART=20240229T0800;FREQ=YEARLY")
        self.assertEqual(s.take(6), dts(
            (2024, 2, 29, 8, 0), (2025, 2, 28, 8, 0), (2026, 2, 28, 8, 0),
            (2027, 2, 28, 8, 0), (2028, 2, 29, 8, 0), (2029, 2, 28, 8, 0)))
        self.assertEqual(s.next_after(DateTime(2027, 3, 1)), DateTime(2028, 2, 29, 8, 0))
        self.assertEqual(s.next_after(DateTime(2027, 2, 28, 8, 0)),
                         DateTime(2028, 2, 29, 8, 0))

    def test_yearly_bymonth_uses_anchor_day(self):
        s = Schedule.parse("DTSTART=20240229T0800;FREQ=YEARLY;BYMONTH=2,8;COUNT=6")
        self.assertEqual(s.take(6), dts(
            (2024, 2, 29, 8, 0), (2024, 8, 29, 8, 0), (2025, 2, 28, 8, 0),
            (2025, 8, 29, 8, 0), (2026, 2, 28, 8, 0), (2026, 8, 29, 8, 0)))

    def test_yearly_queries_agree(self):
        s = Schedule.parse("DTSTART=20240229T0800;FREQ=YEARLY;INTERVAL=4")
        series = s.take(6)
        self.assertEqual(series, dts(
            (2024, 2, 29, 8, 0), (2028, 2, 29, 8, 0), (2032, 2, 29, 8, 0),
            (2036, 2, 29, 8, 0), (2040, 2, 29, 8, 0), (2044, 2, 29, 8, 0)))
        s2 = Schedule.parse("DTSTART=20240229T0800;FREQ=YEARLY;INTERVAL=3")
        self.assertEqual(s2.take(4), dts(
            (2024, 2, 29, 8, 0), (2027, 2, 28, 8, 0), (2030, 2, 28, 8, 0),
            (2033, 2, 28, 8, 0)))
        self.assertEqual(s2.between(DateTime(2030, 1, 1), DateTime(2040, 1, 1)), dts(
            (2030, 2, 28, 8, 0), (2033, 2, 28, 8, 0), (2036, 2, 29, 8, 0),
            (2039, 2, 28, 8, 0)))


class SchedulerAnchorTests(SafeTestCase):
    def test_scheduler_fires_on_clamped_anchor(self):
        sched = Scheduler()
        sched.add("eom", "DTSTART=20240131T0900;FREQ=MONTHLY")
        fired = sched.tick(DateTime(2024, 6, 1))
        self.assertEqual([when for _, when in fired], dts(
            (2024, 1, 31, 9, 0), (2024, 2, 29, 9, 0), (2024, 3, 31, 9, 0),
            (2024, 4, 30, 9, 0), (2024, 5, 31, 9, 0)))

    def test_restored_scheduler(self):
        sched = Scheduler()
        sched.add("eom", "DTSTART=20240131T0900;FREQ=MONTHLY")
        sched.tick(DateTime(2024, 3, 1))
        restored = Scheduler.load(sched.dump())
        self.assertEqual(restored.job("eom").next_run, DateTime(2024, 3, 31, 9, 0))
        self.assertEqual(restored.job("eom").upcoming(3), dts(
            (2024, 3, 31, 9, 0), (2024, 4, 30, 9, 0), (2024, 5, 31, 9, 0)))


if __name__ == "__main__":
    unittest.main()

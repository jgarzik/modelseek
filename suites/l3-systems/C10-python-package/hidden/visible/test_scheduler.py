import io
import json
import os
import tempfile
import unittest

from cadence import (CalendarRegistry, DateTime, HolidayCalendar, ScheduleError, Scheduler)
from cadence.cli import main


class SchedulerTests(unittest.TestCase):
    def test_tick_fires_in_order(self):
        s = Scheduler()
        s.add("daily", "DTSTART=20240101T0900;FREQ=DAILY")
        s.add("weekly", "DTSTART=20240101T0800;FREQ=WEEKLY;BYDAY=TU")
        fired = s.tick(DateTime(2024, 1, 2, 9, 0))
        self.assertEqual(fired, [
            ("daily", DateTime(2024, 1, 1, 9, 0)),
            ("weekly", DateTime(2024, 1, 2, 8, 0)),
            ("daily", DateTime(2024, 1, 2, 9, 0)),
        ])
        self.assertEqual(s.tick(DateTime(2024, 1, 2, 9, 0)), [])
        self.assertEqual(s.next_due(), DateTime(2024, 1, 3, 9, 0))

    def test_finite_job_finishes(self):
        s = Scheduler()
        job = s.add("thrice", "DTSTART=20240101T0000;FREQ=DAILY;COUNT=3")
        self.assertEqual(len(s.tick(DateTime(2024, 6, 1))), 3)
        self.assertIsNone(job.next_run)
        self.assertEqual(job.runs, 3)

    def test_catch_up_cap(self):
        s = Scheduler()
        s.add("hourly", "DTSTART=20240101T0000;FREQ=HOURLY")
        self.assertEqual(len(s.tick(DateTime(2024, 3, 1))), 100)

    def test_pause_and_resume(self):
        s = Scheduler()
        s.add("d", "DTSTART=20240101T0900;FREQ=DAILY")
        s.pause("d")
        self.assertEqual(s.tick(DateTime(2024, 1, 5)), [])
        s.resume("d", now=DateTime(2024, 1, 5))
        self.assertEqual(s.tick(DateTime(2024, 1, 5, 9, 0)),
                         [("d", DateTime(2024, 1, 5, 9, 0))])

    def test_duplicate_and_missing(self):
        s = Scheduler()
        s.add("a", "DTSTART=20240101;FREQ=DAILY")
        with self.assertRaises(ScheduleError):
            s.add("a", "DTSTART=20240101;FREQ=DAILY")
        with self.assertRaises(ScheduleError):
            s.remove("b")

    def test_upcoming(self):
        s = Scheduler()
        job = s.add("w", "DTSTART=20240101T0900;FREQ=WEEKLY;BYDAY=MO,FR")
        self.assertEqual(job.upcoming(3), [DateTime(2024, 1, 1, 9, 0),
                                           DateTime(2024, 1, 5, 9, 0),
                                           DateTime(2024, 1, 8, 9, 0)])

    def test_dump_and_load(self):
        registry = CalendarRegistry([HolidayCalendar("us").add_fixed(1, 1)])
        s = Scheduler(registry)
        s.add("d", "freq=daily;dtstart=20231230T0900;excal=us")
        s.add("m", "DTSTART=20240115T1000;FREQ=MONTHLY;COUNT=4")
        s.tick(DateTime(2024, 1, 1, 23, 0))
        s.pause("m")
        state = s.dump()
        data = json.loads(state)
        self.assertEqual(data["jobs"][0]["rule"],
                         "DTSTART=20231230T0900;FREQ=DAILY;EXCAL=us")
        self.assertEqual(data["jobs"][0]["last_run"], "20231231T0900")
        restored = Scheduler.load(state, registry)
        self.assertEqual(restored.job("d").next_run, DateTime(2024, 1, 2, 9, 0))
        self.assertTrue(restored.job("m").paused)
        self.assertEqual(restored.job("m").next_run, DateTime(2024, 1, 15, 10, 0))

    def test_load_rejects_garbage(self):
        with self.assertRaises(ScheduleError):
            Scheduler.load("{")
        with self.assertRaises(ScheduleError):
            Scheduler.load('{"version": 99}')


class CliTests(unittest.TestCase):
    def run_cli(self, *argv):
        out = io.StringIO()
        code = main(list(argv), out=out)
        return code, out.getvalue()

    def test_next(self):
        code, text = self.run_cli("next", "DTSTART=20240101T0900;FREQ=DAILY", "-n", "2")
        self.assertEqual(code, 0)
        self.assertEqual(text, "2024-01-01T09:00\n2024-01-02T09:00\n")

    def test_next_after(self):
        code, text = self.run_cli("next", "DTSTART=20240101T0900;FREQ=DAILY", "-n", "1",
                                  "--after", "2025-05-05T10:00")
        self.assertEqual((code, text), (0, "2025-05-06T09:00\n"))

    def test_check(self):
        self.assertEqual(self.run_cli("check", "freq=daily;dtstart=20240101"),
                         (0, "DTSTART=20240101T0000;FREQ=DAILY\n"))
        code, text = self.run_cli("check", "DTSTART=20240101;FREQ=DAILY;BYHOUR=30")
        self.assertEqual(code, 1)
        self.assertIn("BYHOUR", text)

    def test_describe_with_calendar_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "us.txt")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("fixed 12-25\n")
            code, text = self.run_cli("--calendar", "us=" + path, "describe",
                                      "DTSTART=20240101T0900;FREQ=DAILY;EXCAL=us")
        self.assertEqual(code, 0)
        self.assertIn("excluding holidays in 'us'", text)

    def test_parse_error(self):
        code, text = self.run_cli("next", "DTSTART=20240101;FREQ=DAILY;NOPE=1")
        self.assertEqual(code, 2)
        self.assertTrue(text.startswith("error:"))


if __name__ == "__main__":
    unittest.main()

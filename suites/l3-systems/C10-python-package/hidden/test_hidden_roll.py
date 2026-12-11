"""Hidden tests: the ROLL business-day adjustment feature."""

import io
import json
import unittest

from tests.ms_safe import SafeTestCase
from cadence import (CalendarRegistry, Date, DateTime, HolidayCalendar, ParseError, Rule,
                     Schedule, ScheduleError, Scheduler, canonicalize, check, describe,
                     from_dict, parse_rule, to_dict, to_string)
from cadence.cli import main

US_TEXT = """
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


EOM = "DTSTART=20240101T1000;FREQ=MONTHLY;BYMONTHDAY=-1"


class RollParsingTests(SafeTestCase):
    def test_default_and_parse(self):
        self.assertEqual(parse_rule("DTSTART=20240101;FREQ=DAILY").roll, "NONE")
        self.assertEqual(parse_rule("DTSTART=20240101;FREQ=DAILY;roll=following").roll,
                         "FOLLOWING")
        self.assertEqual(parse_rule("DTSTART=20240101;FREQ=DAILY;ROLL= ModFollowing ").roll,
                         "MODFOLLOWING")
        self.assertEqual(Rule(dtstart=DateTime(2024, 1, 1), freq="DAILY").roll, "NONE")

    def test_parse_errors(self):
        for text in ("DTSTART=20240101;FREQ=DAILY;ROLL=F0LLOWING",
                     "DTSTART=20240101;FREQ=DAILY;ROLL=",
                     "DTSTART=20240101;FREQ=DAILY;ROLL=NONE;ROLL=NONE"):
            with self.assertRaises(ParseError, msg=text):
                parse_rule(text)

    def test_rule_value_semantics(self):
        a = parse_rule("DTSTART=20240101;FREQ=DAILY;ROLL=PRECEDING")
        b = Rule(dtstart=DateTime(2024, 1, 1), freq="DAILY", roll="PRECEDING")
        self.assertEqual(a, b)
        self.assertEqual(hash(a), hash(b))
        self.assertNotEqual(a, a.replace(roll="FOLLOWING"))
        self.assertEqual(a.replace(roll="NONE"), parse_rule("DTSTART=20240101;FREQ=DAILY"))
        self.assertEqual(a.as_mapping()["roll"], "PRECEDING")


class RollValidationTests(SafeTestCase):
    def fields(self, text):
        return [i.field for i in check(parse_rule(text))]

    def test_modes(self):
        for mode in ("NONE", "FOLLOWING", "PRECEDING", "MODFOLLOWING"):
            self.assertEqual(self.fields("DTSTART=20240101;FREQ=DAILY;ROLL=" + mode), [])
        self.assertEqual(self.fields("DTSTART=20240101;FREQ=DAILY;ROLL=SIDEWAYS"), ["ROLL"])

    def test_restrictions(self):
        self.assertEqual(self.fields("DTSTART=20240101;FREQ=HOURLY;ROLL=FOLLOWING"), ["ROLL"])
        self.assertEqual(self.fields("DTSTART=20240101;FREQ=DAILY;BYHOUR=9,17;ROLL=PRECEDING"),
                         ["ROLL"])
        self.assertEqual(self.fields(
            "DTSTART=20240101;FREQ=WEEKLY;BYMINUTE=0,30;ROLL=MODFOLLOWING"), ["ROLL"])
        self.assertEqual(self.fields(
            "DTSTART=20240101;FREQ=DAILY;BYHOUR=9;BYMINUTE=30;ROLL=FOLLOWING"), [])

    def test_none_never_an_issue(self):
        self.assertEqual(self.fields("DTSTART=20240101;FREQ=HOURLY;ROLL=NONE"), [])
        self.assertEqual(self.fields("DTSTART=20240101;FREQ=DAILY;BYHOUR=9,17;ROLL=NONE"), [])

    def test_schedule_rejects_invalid(self):
        from cadence import ValidationError
        with self.assertRaises(ValidationError):
            Schedule.parse("DTSTART=20240101;FREQ=HOURLY;ROLL=FOLLOWING")


class RollSerializationTests(SafeTestCase):
    def test_canonical_position(self):
        text = "DTSTART=20240101T0900;FREQ=WEEKLY;BYDAY=TH;EXCAL=us;ROLL=PRECEDING"
        self.assertEqual(to_string(parse_rule(text)), text)
        self.assertEqual(canonicalize("roll=preceding;excal=us;byday=th;freq=weekly;"
                                      "dtstart=20240101T0900"), text)
        self.assertEqual(canonicalize("DTSTART=20240101T0900;ROLL=following;FREQ=DAILY;"
                                      "COUNT=3"),
                         "DTSTART=20240101T0900;FREQ=DAILY;COUNT=3;ROLL=FOLLOWING")

    def test_none_omitted(self):
        self.assertEqual(canonicalize("DTSTART=20240101T0900;FREQ=DAILY;ROLL=none"),
                         "DTSTART=20240101T0900;FREQ=DAILY")
        self.assertNotIn("roll", to_dict(parse_rule("DTSTART=20240101;FREQ=DAILY;ROLL=NONE")))

    def test_dict_round_trip(self):
        rule = parse_rule("DTSTART=20240101T0900;FREQ=MONTHLY;BYMONTHDAY=-1;ROLL=MODFOLLOWING")
        data = to_dict(rule)
        self.assertEqual(data["roll"], "MODFOLLOWING")
        self.assertEqual(from_dict(json.loads(json.dumps(data))), rule)
        self.assertEqual(from_dict({"dtstart": "20240101T0900", "freq": "DAILY",
                                    "roll": "following"}).roll, "FOLLOWING")
        self.assertEqual(from_dict({"dtstart": "20240101T0900", "freq": "DAILY"}).roll, "NONE")
        with self.assertRaises(ParseError):
            from_dict({"dtstart": "20240101T0900", "freq": "DAILY", "roll": 3})


class RollEngineTests(SafeTestCase):
    def take(self, text, n=20, registry=None):
        return Schedule.parse(text, registry).take(n)

    def test_following_month_end(self):
        self.assertEqual(self.take(EOM + ";ROLL=FOLLOWING;COUNT=9"), dts(
            (2024, 1, 31, 10, 0), (2024, 2, 29, 10, 0), (2024, 4, 1, 10, 0),
            (2024, 4, 30, 10, 0), (2024, 5, 31, 10, 0), (2024, 7, 1, 10, 0),
            (2024, 7, 31, 10, 0), (2024, 9, 2, 10, 0), (2024, 9, 30, 10, 0)))

    def test_modfollowing_month_end(self):
        self.assertEqual(self.take(EOM + ";ROLL=MODFOLLOWING;COUNT=9"), dts(
            (2024, 1, 31, 10, 0), (2024, 2, 29, 10, 0), (2024, 3, 29, 10, 0),
            (2024, 4, 30, 10, 0), (2024, 5, 31, 10, 0), (2024, 6, 28, 10, 0),
            (2024, 7, 31, 10, 0), (2024, 8, 30, 10, 0), (2024, 9, 30, 10, 0)))

    def test_modfollowing_stays_in_month(self):
        self.assertEqual(
            self.take("DTSTART=20240501T0800;FREQ=MONTHLY;BYMONTHDAY=1;ROLL=MODFOLLOWING;"
                      "COUNT=5"),
            dts((2024, 5, 1, 8, 0), (2024, 6, 3, 8, 0), (2024, 7, 1, 8, 0),
                (2024, 8, 1, 8, 0), (2024, 9, 2, 8, 0)))

    def test_preceding_month_end(self):
        self.assertEqual(self.take(EOM + ";ROLL=PRECEDING;COUNT=3", 3)[2],
                         DateTime(2024, 3, 29, 10, 0))

    def test_daily_dedup_and_count(self):
        self.assertEqual(self.take("DTSTART=20240104T0900;FREQ=DAILY;ROLL=FOLLOWING;COUNT=5"),
                         dts((2024, 1, 4, 9, 0), (2024, 1, 5, 9, 0), (2024, 1, 8, 9, 0),
                             (2024, 1, 9, 9, 0), (2024, 1, 10, 9, 0)))
        self.assertEqual(self.take("DTSTART=20240104T0900;FREQ=DAILY;ROLL=PRECEDING;COUNT=5"),
                         dts((2024, 1, 4, 9, 0), (2024, 1, 5, 9, 0), (2024, 1, 8, 9, 0),
                             (2024, 1, 9, 9, 0), (2024, 1, 10, 9, 0)))

    def test_holidays_roll_instead_of_drop(self):
        base = "DTSTART=20241114T0900;FREQ=WEEKLY;BYDAY=TH;EXCAL=us;COUNT=4"
        reg = us_registry()
        self.assertEqual(self.take(base, registry=reg), dts(
            (2024, 11, 14, 9, 0), (2024, 11, 21, 9, 0), (2024, 12, 5, 9, 0),
            (2024, 12, 12, 9, 0)))
        self.assertEqual(self.take(base + ";ROLL=FOLLOWING", registry=reg), dts(
            (2024, 11, 14, 9, 0), (2024, 11, 21, 9, 0), (2024, 12, 2, 9, 0),
            (2024, 12, 5, 9, 0)))
        self.assertEqual(self.take(base + ";ROLL=PRECEDING", registry=reg), dts(
            (2024, 11, 14, 9, 0), (2024, 11, 21, 9, 0), (2024, 11, 27, 9, 0),
            (2024, 12, 5, 9, 0)))

    def test_holiday_with_modfollowing(self):
        cal = HolidayCalendar("eom").add_date(Date(2024, 5, 31))
        reg = CalendarRegistry([cal])
        got = self.take(EOM + ";EXCAL=eom;ROLL=MODFOLLOWING;COUNT=6", registry=reg)
        self.assertEqual(got[4], DateTime(2024, 5, 30, 10, 0))
        self.assertEqual(got[5], DateTime(2024, 6, 28, 10, 0))

    def test_until_applies_to_nominal(self):
        self.assertEqual(
            self.take("DTSTART=20240101T0900;FREQ=DAILY;UNTIL=20240106T0900;ROLL=FOLLOWING"),
            dts((2024, 1, 1, 9, 0), (2024, 1, 2, 9, 0), (2024, 1, 3, 9, 0),
                (2024, 1, 4, 9, 0), (2024, 1, 5, 9, 0), (2024, 1, 8, 9, 0)))
        self.assertEqual(
            len(self.take("DTSTART=20240101T0900;FREQ=DAILY;UNTIL=20240107T0900;"
                          "ROLL=PRECEDING")), 5)

    def test_rolled_before_dtstart_is_emitted(self):
        self.assertEqual(self.take("DTSTART=20240106T0900;FREQ=DAILY;ROLL=PRECEDING;COUNT=3"),
                         dts((2024, 1, 5, 9, 0), (2024, 1, 8, 9, 0), (2024, 1, 9, 9, 0)))

    def test_no_business_day_raises(self):
        cal = HolidayCalendar("closed")
        for offset in range(60):
            cal.add_date(Date(2024, 3, 1).add_days(offset))
        s = Schedule.parse("DTSTART=20240201T0900;FREQ=MONTHLY;ROLL=FOLLOWING;EXCAL=closed",
                           CalendarRegistry([cal]))
        with self.assertRaises(ScheduleError):
            s.take(3)

    def test_roll_none_unchanged(self):
        self.assertEqual(self.take(EOM + ";ROLL=NONE;COUNT=3"),
                         self.take(EOM + ";COUNT=3"))


class RollQueryTests(SafeTestCase):
    def test_next_after_sees_rolled_forward(self):
        s = Schedule.parse("DTSTART=20240106T1000;FREQ=WEEKLY;BYDAY=SA;ROLL=FOLLOWING")
        self.assertEqual(s.next_after(DateTime(2024, 6, 9, 0, 0)), DateTime(2024, 6, 10, 10, 0))
        self.assertEqual(s.next_after(DateTime(2030, 3, 3, 12, 0)), DateTime(2030, 3, 4, 10, 0))
        self.assertEqual(s.next_after(DateTime(2030, 3, 4, 10, 0)),
                         DateTime(2030, 3, 11, 10, 0))

    def test_next_after_preceding_skips_past(self):
        s = Schedule.parse("DTSTART=20240107T1000;FREQ=WEEKLY;BYDAY=SU;ROLL=PRECEDING")
        self.assertEqual(s.next_after(DateTime(2024, 6, 8, 0, 0)), DateTime(2024, 6, 14, 10, 0))

    def test_between_includes_rolled_forward(self):
        s = Schedule.parse(EOM + ";ROLL=FOLLOWING")
        self.assertEqual(s.between(DateTime(2024, 4, 1), DateTime(2024, 7, 2)), dts(
            (2024, 4, 1, 10, 0), (2024, 4, 30, 10, 0), (2024, 5, 31, 10, 0),
            (2024, 7, 1, 10, 0)))
        self.assertEqual(s.between(DateTime(2024, 8, 31), DateTime(2024, 9, 3)),
                         dts((2024, 9, 2, 10, 0)))

    def test_holiday_rolled_across_window(self):
        s = Schedule.parse("DTSTART=20240104T0900;FREQ=WEEKLY;BYDAY=TH;EXCAL=us;ROLL=FOLLOWING",
                           us_registry())
        self.assertEqual(s.next_after(DateTime(2024, 11, 30)), DateTime(2024, 12, 2, 9, 0))
        self.assertEqual(s.between(DateTime(2024, 12, 1), DateTime(2024, 12, 6)),
                         dts((2024, 12, 2, 9, 0), (2024, 12, 5, 9, 0)))

    def test_queries_agree_with_iteration(self):
        reg = us_registry()
        texts = [
            EOM + ";ROLL=FOLLOWING",
            EOM + ";ROLL=MODFOLLOWING;EXCAL=us",
            "DTSTART=20240106T1000;FREQ=WEEKLY;BYDAY=SA,TH;ROLL=FOLLOWING;EXCAL=us",
            "DTSTART=20240101T0700;FREQ=DAILY;INTERVAL=3;ROLL=PRECEDING;EXCAL=us",
            "DTSTART=20240101T0700;FREQ=DAILY;ROLL=FOLLOWING;EXCAL=us",
            "DTSTART=20240104T0000;FREQ=YEARLY;BYMONTH=1,7;BYMONTHDAY=4;ROLL=FOLLOWING;EXCAL=us",
        ]
        for text in texts:
            s = Schedule.parse(text, reg)
            series = s.take(80)
            self.assertEqual(series, sorted(set(series)), text)
            for i in range(1, len(series)):
                self.assertEqual(s.next_after(series[i - 1]), series[i], text)
                self.assertEqual(s.next_after(series[i].add_minutes(-1)), series[i], text)
            self.assertEqual(s.between(series[7], series[63]), series[7:63], text)
            self.assertEqual(s.between(series[7].add_minutes(-1), series[63].add_minutes(1)),
                             series[7:64], text)
            counted = Schedule.parse(text + ";COUNT=50", reg)
            self.assertEqual(counted.take(100), series[:50], text)
            self.assertEqual(counted.next_after(series[20]), series[21], text)


class RollSchedulerTests(SafeTestCase):
    def test_dump_load_preserves_roll(self):
        sched = Scheduler()
        sched.add("pay", EOM + ";ROLL=FOLLOWING")
        fired = sched.tick(DateTime(2024, 4, 1, 12, 0))
        self.assertEqual([w for _, w in fired], dts(
            (2024, 1, 31, 10, 0), (2024, 2, 29, 10, 0), (2024, 4, 1, 10, 0)))
        state = sched.dump()
        self.assertEqual(json.loads(state)["jobs"][0]["rule"], EOM + ";ROLL=FOLLOWING")
        restored = Scheduler.load(state)
        job = restored.job("pay")
        self.assertEqual(job.rule.roll, "FOLLOWING")
        self.assertEqual(job.next_run, DateTime(2024, 4, 30, 10, 0))
        self.assertEqual(job.upcoming(3), dts(
            (2024, 4, 30, 10, 0), (2024, 5, 31, 10, 0), (2024, 7, 1, 10, 0)))

    def test_restore_mid_weekend(self):
        sched = Scheduler()
        sched.add("sat", "DTSTART=20240106T1000;FREQ=WEEKLY;BYDAY=SA;ROLL=FOLLOWING")
        sched.tick(DateTime(2024, 1, 8, 10, 0))
        restored = Scheduler.load(sched.dump())
        self.assertEqual(restored.job("sat").last_run, DateTime(2024, 1, 8, 10, 0))
        self.assertEqual(restored.job("sat").next_run, DateTime(2024, 1, 15, 10, 0))


class RollDescribeTests(SafeTestCase):
    def test_suffixes(self):
        self.assertEqual(describe(parse_rule(EOM + ";ROLL=FOLLOWING")),
                         "every month on the last day at 10:00, starting 2024-01-01T10:00, "
                         "adjusted to the following business day")
        self.assertEqual(describe(parse_rule(EOM + ";ROLL=MODFOLLOWING;UNTIL=20241231T1000")),
                         "every month on the last day at 10:00, starting 2024-01-01T10:00, "
                         "until 2024-12-31T10:00, adjusted to the modified following "
                         "business day")

    def test_with_calendar(self):
        self.assertEqual(
            describe(parse_rule("DTSTART=20241114T0900;FREQ=WEEKLY;BYDAY=TH;EXCAL=us;COUNT=4;"
                                "ROLL=PRECEDING")),
            "every week on Thursday at 09:00, starting 2024-11-14T09:00, 4 times, "
            "with holidays from 'us', adjusted to the preceding business day")
        self.assertEqual(
            describe(parse_rule("DTSTART=20241114T0900;FREQ=WEEKLY;BYDAY=TH;EXCAL=us;"
                                "ROLL=NONE")),
            "every week on Thursday at 09:00, starting 2024-11-14T09:00, "
            "excluding holidays in 'us'")

    def test_cli(self):
        out = io.StringIO()
        self.assertEqual(main(["next", EOM + ";ROLL=FOLLOWING", "-n", "1",
                               "--after", "2024-03-30T00:00"], out=out), 0)
        self.assertEqual(out.getvalue(), "2024-04-01T10:00\n")


if __name__ == "__main__":
    unittest.main()

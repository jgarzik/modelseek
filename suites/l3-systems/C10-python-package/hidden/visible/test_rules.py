"""Parser, validator and serializer tests."""

import json
import unittest

from cadence import (CalendarRegistry, DateTime, HolidayCalendar, ParseError, Rule,
                     ValidationError, WeekdaySpec, canonicalize, check, from_dict, parse_rule,
                     to_dict, to_string, validate)


class ParserTests(unittest.TestCase):
    def test_basic_rule(self):
        rule = parse_rule("DTSTART=20240105T0900;FREQ=WEEKLY;INTERVAL=2;BYDAY=MO,FR;COUNT=6")
        self.assertEqual(rule.dtstart, DateTime(2024, 1, 5, 9, 0))
        self.assertEqual(rule.freq, "WEEKLY")
        self.assertEqual(rule.interval, 2)
        self.assertEqual(rule.count, 6)
        self.assertEqual(rule.byday, (WeekdaySpec(0), WeekdaySpec(4)))

    def test_case_whitespace_prefix_and_trailing_separator(self):
        rule = parse_rule(" RRULE: dtstart = 20240101 ; freq = daily ; ")
        self.assertEqual(rule.freq, "DAILY")
        self.assertEqual(rule.dtstart, DateTime(2024, 1, 1))

    def test_weekday_ordinals(self):
        rule = parse_rule("DTSTART=20240101;FREQ=MONTHLY;BYDAY=-1FR,+2MO,3we")
        self.assertEqual([s.format() for s in rule.byday], ["-1FR", "2MO", "3WE"])

    def test_lists_and_misc(self):
        rule = parse_rule("DTSTART=20240101;FREQ=YEARLY;BYMONTH=3,6;BYMONTHDAY=-1,1;"
                          "BYHOUR=8,17;BYMINUTE=0,30;WKST=SU;EXCAL=US-Federal")
        self.assertEqual(rule.bymonth, (3, 6))
        self.assertEqual(rule.bymonthday, (-1, 1))
        self.assertEqual(rule.byhour, (8, 17))
        self.assertEqual(rule.byminute, (0, 30))
        self.assertEqual(rule.wkst, 6)
        self.assertEqual(rule.excal, "us-federal")

    def test_errors(self):
        bad = [
            "DTSTART=20240101;FREQ=DAILY;FOO=1",
            "DTSTART=20240101;FREQ=DAILY;FREQ=WEEKLY",
            "DTSTART=20240101;FREQ=DAILY;COUNT=0",
            "DTSTART=20240101;FREQ=DAILY;COUNT=x",
            "DTSTART=20240101;FREQ=DAILY;BYHOUR=1,,2",
            "DTSTART=20240101;FREQ=DAILY;BYDAY=XX",
            "DTSTART=20240101;FREQ=DAILY;BYDAY=0MO",
            "DTSTART=20240101;FREQ=DAILY;EXCAL=a b",
            "DTSTART=2024010;FREQ=DAILY",
            "DTSTART=20240101;FREQ",
            "DTSTART=20240101;FREQ=D4ILY",
        ]
        for text in bad:
            with self.assertRaises(ParseError, msg=text):
                parse_rule(text)

    def test_parse_error_carries_key(self):
        with self.assertRaises(ParseError) as ctx:
            parse_rule("DTSTART=20240101;FREQ=DAILY;INTERVAL=-2")
        self.assertEqual(ctx.exception.key, "INTERVAL")


class ValidationTests(unittest.TestCase):
    def fields(self, text, registry=None):
        return [i.field for i in check(parse_rule(text), registry)]

    def test_valid_rule_has_no_issues(self):
        self.assertEqual(self.fields("DTSTART=20240101T0900;FREQ=MONTHLY;BYDAY=2TU"), [])

    def test_required(self):
        self.assertEqual(self.fields("FREQ=DAILY"), ["DTSTART"])
        self.assertEqual(self.fields("DTSTART=20240101"), ["FREQ"])
        self.assertEqual(self.fields("DTSTART=20240101;FREQ=SECONDLY"), ["FREQ"])

    def test_count_and_until(self):
        self.assertIn("UNTIL", self.fields(
            "DTSTART=20240101;FREQ=DAILY;COUNT=3;UNTIL=20240201"))
        self.assertEqual(self.fields("DTSTART=20240201;FREQ=DAILY;UNTIL=20240101"), ["UNTIL"])

    def test_ranges(self):
        self.assertEqual(self.fields("DTSTART=20240101;FREQ=DAILY;BYMONTH=13"), ["BYMONTH"])
        self.assertEqual(self.fields("DTSTART=20240101;FREQ=DAILY;BYHOUR=24"), ["BYHOUR"])
        self.assertEqual(self.fields("DTSTART=20240101;FREQ=DAILY;BYMINUTE=60"), ["BYMINUTE"])
        self.assertEqual(self.fields("DTSTART=20240101;FREQ=MONTHLY;BYMONTHDAY=0"),
                         ["BYMONTHDAY"])
        self.assertEqual(self.fields("DTSTART=20240101;FREQ=MONTHLY;BYMONTHDAY=-32"),
                         ["BYMONTHDAY"])

    def test_duplicates(self):
        self.assertEqual(self.fields("DTSTART=20240101;FREQ=DAILY;BYHOUR=3,3"), ["BYHOUR"])
        self.assertEqual(self.fields("DTSTART=20240101;FREQ=WEEKLY;BYDAY=MO,MO"), ["BYDAY"])

    def test_ordinal_rules(self):
        self.assertEqual(self.fields("DTSTART=20240101;FREQ=WEEKLY;BYDAY=1MO"), ["BYDAY"])
        self.assertEqual(self.fields("DTSTART=20240101;FREQ=YEARLY;BYDAY=1MO"), ["BYDAY"])
        self.assertEqual(self.fields("DTSTART=20240101;FREQ=YEARLY;BYMONTH=5;BYDAY=-1MO"), [])
        self.assertEqual(self.fields("DTSTART=20240101;FREQ=MONTHLY;BYDAY=6MO"), ["BYDAY"])
        self.assertEqual(self.fields(
            "DTSTART=20240101;FREQ=MONTHLY;BYDAY=1MO;BYMONTHDAY=1"), ["BYDAY"])

    def test_weekly_monthday(self):
        self.assertEqual(self.fields("DTSTART=20240101;FREQ=WEEKLY;BYMONTHDAY=1"),
                         ["BYMONTHDAY"])

    def test_calendar_must_be_registered(self):
        registry = CalendarRegistry([HolidayCalendar("us")])
        self.assertEqual(self.fields("DTSTART=20240101;FREQ=DAILY;EXCAL=us", registry), [])
        self.assertEqual(self.fields("DTSTART=20240101;FREQ=DAILY;EXCAL=uk", registry),
                         ["EXCAL"])
        # Without a registry the name is not checked.
        self.assertEqual(self.fields("DTSTART=20240101;FREQ=DAILY;EXCAL=uk"), [])

    def test_validate_raises_with_all_issues(self):
        with self.assertRaises(ValidationError) as ctx:
            validate(parse_rule("DTSTART=20240101;FREQ=DAILY;BYHOUR=99;BYMONTH=0"))
        self.assertEqual(ctx.exception.fields, ["BYMONTH", "BYHOUR"])


class SerializeTests(unittest.TestCase):
    SAMPLES = [
        "DTSTART=20240105T0900;FREQ=WEEKLY;INTERVAL=2;COUNT=6;BYDAY=MO,FR",
        "DTSTART=20240101T0000;FREQ=MONTHLY;BYDAY=-1FR;BYHOUR=17",
        "DTSTART=20240101T0000;FREQ=YEARLY;UNTIL=20301231T0000;BYMONTH=3,6;BYMONTHDAY=1",
        "DTSTART=20240101T0015;FREQ=HOURLY;INTERVAL=5;BYHOUR=0,5,10",
        "DTSTART=20240101T0900;FREQ=WEEKLY;BYDAY=TU;WKST=SU;EXCAL=us",
    ]

    def test_canonical_samples_round_trip(self):
        for text in self.SAMPLES:
            self.assertEqual(to_string(parse_rule(text)), text)

    def test_canonical_order_and_defaults(self):
        text = "count=3;wkst=MO;interval=1;freq=daily;dtstart=2024-01-01T09:00"
        self.assertEqual(canonicalize(text), "DTSTART=20240101T0900;FREQ=DAILY;COUNT=3")

    def test_dict_round_trip(self):
        for text in self.SAMPLES:
            rule = parse_rule(text)
            data = json.loads(json.dumps(to_dict(rule)))
            self.assertEqual(from_dict(data), rule)

    def test_dict_shape(self):
        rule = parse_rule("DTSTART=20240101T0900;FREQ=DAILY;BYHOUR=9,18")
        self.assertEqual(to_dict(rule), {"dtstart": "20240101T0900", "freq": "DAILY",
                                         "byhour": [9, 18]})

    def test_from_dict_errors(self):
        with self.assertRaises(ParseError):
            from_dict({"dtstart": "20240101", "freq": "DAILY", "colour": "red"})
        with self.assertRaises(ParseError):
            from_dict({"dtstart": "20240101", "freq": "DAILY", "byhour": "9"})
        with self.assertRaises(ParseError):
            from_dict(["not", "a", "dict"])

    def test_rule_value_semantics(self):
        a = parse_rule("DTSTART=20240101;FREQ=DAILY")
        b = Rule(dtstart=DateTime(2024, 1, 1), freq="DAILY")
        self.assertEqual(a, b)
        self.assertEqual(hash(a), hash(b))
        self.assertNotEqual(a, a.replace(interval=2))
        with self.assertRaises(AttributeError):
            a.freq = "WEEKLY"


if __name__ == "__main__":
    unittest.main()

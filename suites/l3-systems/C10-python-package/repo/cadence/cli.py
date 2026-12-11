"""Command line front end: ``python3 -m cadence <command> ...``.

Commands::

    check RULE             validate; prints the canonical form or the issues
    describe RULE          prints an English description
    next RULE [-n N] [--after DATETIME]
                           prints the next N occurrences (one per line)

``--calendar NAME=FILE`` (repeatable) loads a holiday calendar for EXCAL.
"""

import argparse
import sys

from .civil import parse_datetime
from .describe import describe
from .engine import Schedule
from .errors import CadenceError, ValidationError
from .holidays import CalendarRegistry, HolidayCalendar
from .parser import parse_rule
from .serialize import to_string
from .validate import check


def _registry(specs):
    registry = CalendarRegistry()
    for spec in specs or ():
        name, sep, path = spec.partition("=")
        if not sep:
            raise CadenceError("--calendar expects NAME=FILE, got %r" % spec)
        with open(path, encoding="utf-8") as handle:
            registry.register(HolidayCalendar.from_text(name, handle.read()))
    return registry


def _build_parser():
    parser = argparse.ArgumentParser(prog="cadence")
    parser.add_argument("--calendar", action="append", metavar="NAME=FILE")
    sub = parser.add_subparsers(dest="command", required=True)
    p_check = sub.add_parser("check")
    p_check.add_argument("rule")
    p_desc = sub.add_parser("describe")
    p_desc.add_argument("rule")
    p_next = sub.add_parser("next")
    p_next.add_argument("rule")
    p_next.add_argument("-n", type=int, default=5)
    p_next.add_argument("--after")
    return parser


def main(argv=None, out=None):
    out = out or sys.stdout
    args = _build_parser().parse_args(argv)
    try:
        registry = _registry(args.calendar)
        rule = parse_rule(args.rule)
        if args.command == "check":
            issues = check(rule, registry)
            if issues:
                for issue in issues:
                    out.write("%s: %s\n" % (issue.field, issue.message))
                return 1
            out.write(to_string(rule) + "\n")
            return 0
        schedule = Schedule(rule, registry)
        if args.command == "describe":
            out.write(describe(rule) + "\n")
            return 0
        if args.after:
            moment = parse_datetime(args.after)
            results = []
            while len(results) < args.n:
                moment = schedule.next_after(moment)
                if moment is None:
                    break
                results.append(moment)
        else:
            results = schedule.take(args.n)
        for occurrence in results:
            out.write(occurrence.isoformat() + "\n")
        return 0
    except ValidationError as exc:
        for issue in exc.issues:
            out.write("%s: %s\n" % (issue.field, issue.message))
        return 1
    except (CadenceError, OSError) as exc:
        out.write("error: %s\n" % exc)
        return 2

"""English descriptions of rules.

The output is built from fixed pieces, in this order::

    <every ...>[ in <months>][ on <days>][ at <times>], starting <DTSTART>
    [, <COUNT> times | , until <UNTIL>][, excluding holidays in '<EXCAL>']

Examples::

    every day at 09:00, starting 2024-01-01T09:00
    every 2 weeks on Monday and Friday at 08:30, starting 2024-01-01T08:30, 6 times
    every month on the last Friday at 17:00, starting 2024-01-26T17:00
    every year in March and June on day 1 at 00:00, starting 2024-03-01T00:00,
        until 2030-12-31T00:00, excluding holidays in 'us'
"""

from .tokens import MONTH_NAMES, ORDINAL_WORDS, WEEKDAY_NAMES, join_words

_UNITS = {
    "HOURLY": ("hour", "hours"),
    "DAILY": ("day", "days"),
    "WEEKLY": ("week", "weeks"),
    "MONTHLY": ("month", "months"),
    "YEARLY": ("year", "years"),
}


def _every(rule):
    singular, plural = _UNITS[rule.freq]
    if rule.interval == 1:
        return "every " + singular
    return "every %d %s" % (rule.interval, plural)


def _monthday_word(value):
    if value == -1:
        return "the last day"
    if value < 0:
        return "day %d from the end" % -value
    return "day %d" % value


def _weekday_word(spec):
    name = WEEKDAY_NAMES[spec.weekday]
    if spec.nth is None:
        return name
    return "the %s %s" % (ORDINAL_WORDS[spec.nth], name)


def _days_phrase(rule):
    words = []
    if rule.bymonthday:
        words.extend(_monthday_word(v) for v in sorted(rule.bymonthday))
    if rule.byday:
        specs = sorted(rule.byday, key=lambda s: (s.nth is not None, s.nth or 0, s.weekday))
        words.extend(_weekday_word(s) for s in specs)
    if not words:
        if rule.freq == "WEEKLY":
            return " on " + WEEKDAY_NAMES[rule.dtstart.weekday()]
        if rule.freq in ("MONTHLY", "YEARLY"):
            return " on day %d" % rule.dtstart.day
        return ""
    if rule.bymonthday and rule.byday:
        # Both present: BYDAY acts as a filter on the month days.
        phrase = " on " + join_words(_monthday_word(v) for v in sorted(rule.bymonthday))
        return phrase + " if a " + join_words(WEEKDAY_NAMES[s.weekday] for s in rule.byday)
    return " on " + join_words(words)


def _months_phrase(rule):
    if not rule.bymonth:
        if rule.freq == "YEARLY":
            return " in " + MONTH_NAMES[rule.dtstart.month - 1]
        return ""
    return " in " + join_words(MONTH_NAMES[m - 1] for m in sorted(rule.bymonth))


def _times_phrase(rule):
    if rule.freq == "HOURLY":
        minutes = sorted(rule.byminute) if rule.byminute else [rule.dtstart.minute]
        text = " at minute " + join_words(str(m) for m in minutes)
        if rule.byhour:
            text += " during hour " + join_words(str(h) for h in sorted(rule.byhour))
        return text
    times = ["%02d:%02d" % t for t in rule.times()]
    return " at " + join_words(times)


def _limit_phrase(rule):
    if rule.count is not None:
        return ", once" if rule.count == 1 else ", %d times" % rule.count
    if rule.until is not None:
        return ", until " + rule.until.isoformat()
    return ""


def _calendar_phrase(rule):
    if rule.excal is None:
        return ""
    return ", excluding holidays in '%s'" % rule.excal


def describe(rule):
    """Return a one-line English description of a validated ``rule``."""
    text = _every(rule)
    text += _months_phrase(rule)
    text += _days_phrase(rule)
    text += _times_phrase(rule)
    text += ", starting " + rule.dtstart.isoformat()
    text += _limit_phrase(rule)
    text += _calendar_phrase(rule)
    return text

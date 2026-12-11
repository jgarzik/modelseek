"""Parse the textual rule format into :class:`~cadence.rule.Rule` objects.

The format is a ``;`` separated list of ``KEY=VALUE`` pairs, for example::

    DTSTART=20240105T0900;FREQ=WEEKLY;INTERVAL=2;BYDAY=MO,FR;COUNT=6

Keys are case-insensitive, whitespace around keys and values is ignored,
empty segments (such as a trailing ``;``) are skipped and an optional
``RRULE:`` prefix is accepted.  The parser only checks *syntax*; semantic
checks (ranges, combinations) live in :mod:`cadence.validate`.
"""

from .civil import parse_datetime
from .errors import ParseError
from .rule import Rule
from .tokens import WeekdaySpec, is_identifier, parse_weekday


def _word(value, key):
    word = value.strip().upper()
    if not word or not word.isascii() or not word.isalpha():
        raise ParseError("expected a word, got %r" % value, key)
    return word


def _positive_int(value, key):
    text = value.strip()
    if not text.isdigit() or not text.isascii():
        raise ParseError("expected a positive integer, got %r" % value, key)
    number = int(text)
    if number < 1:
        raise ParseError("must be at least 1", key)
    return number


def _signed_int(text, key):
    raw = text.strip()
    body = raw[1:] if raw[:1] in ("+", "-") else raw
    if not body.isdigit() or not body.isascii():
        raise ParseError("expected an integer, got %r" % text, key)
    return int(raw)


def _int_list(value, key):
    items = value.split(",")
    if any(not item.strip() for item in items):
        raise ParseError("empty list element", key)
    return tuple(_signed_int(item, key) for item in items)


def _weekday_list(value, key):
    items = value.split(",")
    if any(not item.strip() for item in items):
        raise ParseError("empty list element", key)
    try:
        return tuple(WeekdaySpec.parse(item) for item in items)
    except ParseError as exc:
        raise ParseError(str(exc), key) from None


def _datetime(value, key):
    try:
        return parse_datetime(value)
    except ParseError as exc:
        raise ParseError(str(exc), key) from None


def _weekday(value, key):
    try:
        return parse_weekday(value)
    except ParseError as exc:
        raise ParseError(str(exc), key) from None


def _calendar_name(value, key):
    name = value.strip().lower()
    if not is_identifier(name):
        raise ParseError("bad calendar name %r" % value, key)
    return name


#: KEY -> (rule field, value parser)
KEY_TABLE = {
    "DTSTART": ("dtstart", _datetime),
    "FREQ": ("freq", _word),
    "INTERVAL": ("interval", _positive_int),
    "COUNT": ("count", _positive_int),
    "UNTIL": ("until", _datetime),
    "BYMONTH": ("bymonth", _int_list),
    "BYMONTHDAY": ("bymonthday", _int_list),
    "BYDAY": ("byday", _weekday_list),
    "BYHOUR": ("byhour", _int_list),
    "BYMINUTE": ("byminute", _int_list),
    "WKST": ("wkst", _weekday),
    "EXCAL": ("excal", _calendar_name),
}

#: rule field -> KEY
FIELD_TO_KEY = {field: key for key, (field, _) in KEY_TABLE.items()}


def split_pairs(text):
    """Yield ``(KEY, raw_value)`` pairs from rule text."""
    body = text.strip()
    if body.upper().startswith("RRULE:"):
        body = body[6:]
    for segment in body.split(";"):
        if not segment.strip():
            continue
        if "=" not in segment:
            raise ParseError("segment %r lacks '='" % segment.strip())
        key, _, value = segment.partition("=")
        key = key.strip().upper()
        if not key:
            raise ParseError("empty key in %r" % segment.strip())
        yield key, value


def parse_rule(text):
    """Parse ``text`` into an (unvalidated) :class:`Rule`."""
    if not isinstance(text, str):
        raise TypeError("rule text must be a string")
    values = {}
    seen = set()
    for key, raw in split_pairs(text):
        if key not in KEY_TABLE:
            raise ParseError("unknown key %r" % key)
        if key in seen:
            raise ParseError("duplicate key", key)
        seen.add(key)
        field, convert = KEY_TABLE[key]
        values[field] = convert(raw, key)
    return Rule(**values)

"""Vocabulary shared by the parser, validator, serializer and describer."""

from .errors import ParseError

FREQUENCIES = ("HOURLY", "DAILY", "WEEKLY", "MONTHLY", "YEARLY")

WEEKDAY_CODES = ("MO", "TU", "WE", "TH", "FR", "SA", "SU")
WEEKDAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                 "Saturday", "Sunday")
MONTH_NAMES = ("January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December")

ORDINAL_WORDS = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
                 -1: "last", -2: "second to last", -3: "third to last",
                 -4: "fourth to last", -5: "fifth to last"}


def parse_weekday(text):
    """Turn ``"MO"`` .. ``"SU"`` (any case) into 0..6."""
    code = text.strip().upper()
    try:
        return WEEKDAY_CODES.index(code)
    except ValueError:
        raise ParseError("unknown weekday %r" % text) from None


def weekday_code(index):
    return WEEKDAY_CODES[index]


class WeekdaySpec:
    """A ``BYDAY`` entry: a weekday with an optional ordinal (``-1FR``)."""

    __slots__ = ("weekday", "nth")

    def __init__(self, weekday, nth=None):
        if not 0 <= weekday <= 6:
            raise ValueError("weekday out of range")
        if nth == 0:
            raise ValueError("ordinal must be non-zero")
        object.__setattr__(self, "weekday", weekday)
        object.__setattr__(self, "nth", nth)

    def __setattr__(self, name, value):
        raise AttributeError("WeekdaySpec is immutable")

    @classmethod
    def parse(cls, text):
        raw = text.strip().upper()
        if len(raw) < 2:
            raise ParseError("bad weekday spec %r" % text)
        prefix, code = raw[:-2], raw[-2:]
        weekday = parse_weekday(code)
        if not prefix:
            return cls(weekday)
        sign = 1
        digits = prefix
        if prefix[0] in "+-":
            sign = -1 if prefix[0] == "-" else 1
            digits = prefix[1:]
        if not digits.isdigit() or not digits.isascii():
            raise ParseError("bad weekday ordinal in %r" % text)
        nth = sign * int(digits)
        if nth == 0:
            raise ParseError("weekday ordinal must be non-zero in %r" % text)
        return cls(weekday, nth)

    def format(self):
        if self.nth is None:
            return WEEKDAY_CODES[self.weekday]
        return "%d%s" % (self.nth, WEEKDAY_CODES[self.weekday])

    def __eq__(self, other):
        if not isinstance(other, WeekdaySpec):
            return NotImplemented
        return (self.weekday, self.nth) == (other.weekday, other.nth)

    def __hash__(self):
        return hash((self.weekday, self.nth))

    def __repr__(self):
        return "WeekdaySpec(%r)" % self.format()


def is_identifier(text):
    """Names (calendar names etc.) are lowercase ASCII letters, digits, ``-`` and ``_``."""
    if not text:
        return False
    for ch in text:
        if not (ch.isascii() and (ch.isalnum() or ch in "-_")):
            return False
    return text == text.lower()


def join_words(words):
    """English list: ``a``, ``a and b``, ``a, b and c``."""
    words = list(words)
    if not words:
        return ""
    if len(words) == 1:
        return words[0]
    return ", ".join(words[:-1]) + " and " + words[-1]

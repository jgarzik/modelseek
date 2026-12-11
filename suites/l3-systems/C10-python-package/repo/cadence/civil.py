"""Timezone-free civil calendar arithmetic.

Everything here works on the proleptic Gregorian calendar with no notion of
time zones or daylight saving: a :class:`DateTime` is simply a wall-clock
reading with minute precision.  Day numbers ("ordinals") count days with
0001-01-01 as day 1, which happens to be a Monday.
"""

from .errors import ParseError

MIN_YEAR = 1
MAX_YEAR = 9999

_CUMULATIVE_DAYS = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)
_THIRTY_DAY_MONTHS = frozenset((4, 6, 9, 11))


def is_leap(year):
    """Return True if ``year`` has a February 29th."""
    if year % 400 == 0:
        return True
    if year % 100 == 0:
        return False
    return year % 4 == 0


def days_in_month(year, month):
    """Number of days in ``month`` (1-12) of ``year``."""
    if month == 2:
        return 29 if is_leap(year) else 28
    if month in _THIRTY_DAY_MONTHS:
        return 30
    return 31


def days_in_year(year):
    return 366 if is_leap(year) else 365


def _days_before_year(year):
    prev = year - 1
    return prev * 365 + prev // 4 - prev // 100 + prev // 400


def to_ordinal(year, month, day):
    """Day number of a civil date (0001-01-01 -> 1)."""
    extra = 1 if (month > 2 and is_leap(year)) else 0
    return _days_before_year(year) + _CUMULATIVE_DAYS[month - 1] + extra + day


def from_ordinal(number):
    """Inverse of :func:`to_ordinal`; returns ``(year, month, day)``."""
    if number < 1:
        raise ValueError("ordinal must be >= 1")
    # 366 days per year never overshoots, so start low and walk forward.
    year = max(MIN_YEAR, number // 366)
    while _days_before_year(year + 1) < number:
        year += 1
    remaining = number - _days_before_year(year)
    month = 1
    while True:
        length = days_in_month(year, month)
        if remaining <= length:
            return year, month, remaining
        remaining -= length
        month += 1


def _check_date(year, month, day):
    if not isinstance(year, int) or not isinstance(month, int) or not isinstance(day, int):
        raise TypeError("date components must be integers")
    if not MIN_YEAR <= year <= MAX_YEAR:
        raise ValueError("year %d out of range" % year)
    if not 1 <= month <= 12:
        raise ValueError("month %d out of range" % month)
    if not 1 <= day <= days_in_month(year, month):
        raise ValueError("day %d out of range for %04d-%02d" % (day, year, month))


def _shift_month(year, month, delta):
    index = year * 12 + (month - 1) + delta
    return index // 12, index % 12 + 1


class Date:
    """An immutable calendar date."""

    __slots__ = ("year", "month", "day")

    def __init__(self, year, month, day):
        _check_date(year, month, day)
        object.__setattr__(self, "year", year)
        object.__setattr__(self, "month", month)
        object.__setattr__(self, "day", day)

    def __setattr__(self, name, value):
        raise AttributeError("Date is immutable")

    # -- conversions -------------------------------------------------
    @classmethod
    def from_ordinal(cls, number):
        return cls(*from_ordinal(number))

    def ordinal(self):
        return to_ordinal(self.year, self.month, self.day)

    def weekday(self):
        """0 = Monday ... 6 = Sunday."""
        return (self.ordinal() - 1) % 7

    def at(self, hour=0, minute=0):
        return DateTime(self.year, self.month, self.day, hour, minute)

    # -- arithmetic --------------------------------------------------
    def add_days(self, count):
        return Date.from_ordinal(self.ordinal() + count)

    def add_months(self, count):
        """Shift by whole months, clamping the day to the target month."""
        year, month = _shift_month(self.year, self.month, count)
        return Date(year, month, min(self.day, days_in_month(year, month)))

    def replace(self, year=None, month=None, day=None):
        return Date(
            self.year if year is None else year,
            self.month if month is None else month,
            self.day if day is None else day,
        )

    def days_until(self, other):
        return other.ordinal() - self.ordinal()

    # -- comparison --------------------------------------------------
    def _key(self):
        return (self.year, self.month, self.day)

    def __eq__(self, other):
        if not isinstance(other, Date):
            return NotImplemented
        return self._key() == other._key()

    def __lt__(self, other):
        if not isinstance(other, Date):
            return NotImplemented
        return self._key() < other._key()

    def __le__(self, other):
        if not isinstance(other, Date):
            return NotImplemented
        return self._key() <= other._key()

    def __gt__(self, other):
        if not isinstance(other, Date):
            return NotImplemented
        return self._key() > other._key()

    def __ge__(self, other):
        if not isinstance(other, Date):
            return NotImplemented
        return self._key() >= other._key()

    def __hash__(self):
        return hash(("Date",) + self._key())

    # -- formatting --------------------------------------------------
    def isoformat(self):
        return "%04d-%02d-%02d" % self._key()

    def compact(self):
        return "%04d%02d%02d" % self._key()

    def __str__(self):
        return self.isoformat()

    def __repr__(self):
        return "Date(%d, %d, %d)" % self._key()


class DateTime:
    """An immutable wall-clock date and time with minute precision."""

    __slots__ = ("year", "month", "day", "hour", "minute")

    def __init__(self, year, month, day, hour=0, minute=0):
        _check_date(year, month, day)
        if not isinstance(hour, int) or not isinstance(minute, int):
            raise TypeError("time components must be integers")
        if not 0 <= hour <= 23:
            raise ValueError("hour %d out of range" % hour)
        if not 0 <= minute <= 59:
            raise ValueError("minute %d out of range" % minute)
        for name, value in (("year", year), ("month", month), ("day", day),
                            ("hour", hour), ("minute", minute)):
            object.__setattr__(self, name, value)

    def __setattr__(self, name, value):
        raise AttributeError("DateTime is immutable")

    # -- conversions -------------------------------------------------
    def date(self):
        return Date(self.year, self.month, self.day)

    def time(self):
        return (self.hour, self.minute)

    def weekday(self):
        return self.date().weekday()

    def minute_index(self):
        """Minutes elapsed since 0001-01-01T00:00 (plus one day)."""
        return to_ordinal(self.year, self.month, self.day) * 1440 + self.hour * 60 + self.minute

    @classmethod
    def from_minute_index(cls, index):
        days, rest = divmod(index, 1440)
        year, month, day = from_ordinal(days)
        return cls(year, month, day, rest // 60, rest % 60)

    @classmethod
    def combine(cls, date, hour=0, minute=0):
        return cls(date.year, date.month, date.day, hour, minute)

    # -- arithmetic --------------------------------------------------
    def add_minutes(self, count):
        return DateTime.from_minute_index(self.minute_index() + count)

    def add_hours(self, count):
        return self.add_minutes(count * 60)

    def add_days(self, count):
        return DateTime.combine(self.date().add_days(count), self.hour, self.minute)

    def add_months(self, count):
        return DateTime.combine(self.date().add_months(count), self.hour, self.minute)

    def replace(self, **changes):
        values = {
            "year": self.year,
            "month": self.month,
            "day": self.day,
            "hour": self.hour,
            "minute": self.minute,
        }
        for name, value in changes.items():
            if name not in values:
                raise TypeError("unknown field %r" % name)
            values[name] = value
        return DateTime(**values)

    # -- comparison --------------------------------------------------
    def _key(self):
        return (self.year, self.month, self.day, self.hour, self.minute)

    def __eq__(self, other):
        if not isinstance(other, DateTime):
            return NotImplemented
        return self._key() == other._key()

    def __lt__(self, other):
        if not isinstance(other, DateTime):
            return NotImplemented
        return self._key() < other._key()

    def __le__(self, other):
        if not isinstance(other, DateTime):
            return NotImplemented
        return self._key() <= other._key()

    def __gt__(self, other):
        if not isinstance(other, DateTime):
            return NotImplemented
        return self._key() > other._key()

    def __ge__(self, other):
        if not isinstance(other, DateTime):
            return NotImplemented
        return self._key() >= other._key()

    def __hash__(self):
        return hash(("DateTime",) + self._key())

    # -- formatting --------------------------------------------------
    def isoformat(self):
        return "%04d-%02d-%02dT%02d:%02d" % self._key()

    def compact(self):
        return "%04d%02d%02dT%02d%02d" % self._key()

    def __str__(self):
        return self.isoformat()

    def __repr__(self):
        return "DateTime(%d, %d, %d, %d, %d)" % self._key()


def _digits(text, start, length, what):
    chunk = text[start:start + length]
    if len(chunk) != length or not chunk.isdigit() or not chunk.isascii():
        raise ParseError("expected %d-digit %s in %r" % (length, what, text))
    return int(chunk)


def parse_date(text):
    """Parse ``YYYY-MM-DD`` or ``YYYYMMDD``."""
    text = text.strip()
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        parts = (_digits(text, 0, 4, "year"), _digits(text, 5, 2, "month"),
                 _digits(text, 8, 2, "day"))
    elif len(text) == 8:
        parts = (_digits(text, 0, 4, "year"), _digits(text, 4, 2, "month"),
                 _digits(text, 6, 2, "day"))
    else:
        raise ParseError("unrecognised date %r" % text)
    try:
        return Date(*parts)
    except ValueError as exc:
        raise ParseError(str(exc)) from None


def parse_datetime(text):
    """Parse ``YYYYMMDDTHHMM``, ``YYYY-MM-DDTHH:MM`` or a bare date."""
    text = text.strip()
    if "T" not in text and "t" not in text:
        date = parse_date(text)
        return DateTime.combine(date)
    sep = text.upper().index("T")
    date = parse_date(text[:sep])
    clock = text[sep + 1:]
    if len(clock) == 5 and clock[2] == ":":
        hour, minute = _digits(clock, 0, 2, "hour"), _digits(clock, 3, 2, "minute")
    elif len(clock) == 4:
        hour, minute = _digits(clock, 0, 2, "hour"), _digits(clock, 2, 2, "minute")
    else:
        raise ParseError("unrecognised time %r" % clock)
    try:
        return DateTime.combine(date, hour, minute)
    except ValueError as exc:
        raise ParseError(str(exc)) from None


def week_start(date, wkst=0):
    """First day of the week containing ``date`` when weeks start on ``wkst``."""
    return date.add_days(-((date.weekday() - wkst) % 7))


def nth_weekday_of_month(year, month, weekday, nth):
    """Date of the ``nth`` ``weekday`` in a month; negative counts from the end.

    Returns ``None`` when the month has no such day (e.g. a fifth Monday).
    """
    if nth == 0:
        raise ValueError("nth must be non-zero")
    length = days_in_month(year, month)
    if nth > 0:
        first = Date(year, month, 1)
        offset = (weekday - first.weekday()) % 7
        day = 1 + offset + (nth - 1) * 7
    else:
        last = Date(year, month, length)
        offset = (last.weekday() - weekday) % 7
        day = length - offset + (nth + 1) * 7
    if 1 <= day <= length:
        return Date(year, month, day)
    return None

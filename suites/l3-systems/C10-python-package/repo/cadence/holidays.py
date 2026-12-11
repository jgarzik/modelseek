"""Holiday calendars referenced by the ``EXCAL`` rule key.

A :class:`HolidayCalendar` combines three kinds of entries:

* fixed month/day holidays repeating every year (optionally *observed*: a
  fixed holiday falling on Saturday is observed on the preceding Friday,
  one falling on Sunday on the following Monday; only the observed date
  counts as a holiday then),
* one-off dates,
* "nth weekday of month" holidays (``nth`` may be negative: -1 = last).

Calendars can be written as text, one entry per line::

    # comment
    fixed 12-25
    fixed 07-04 observed
    date 2024-11-29
    nth 11 TH 4
    nth 05 MO -1
"""

from .civil import Date, days_in_month, nth_weekday_of_month, parse_date
from .errors import ParseError, ScheduleError
from .tokens import is_identifier, parse_weekday


class HolidayCalendar:
    def __init__(self, name):
        if not is_identifier(name):
            raise ValueError("bad calendar name %r" % name)
        self.name = name
        self._fixed = {}  # (month, day) -> observed flag
        self._dates = set()
        self._nth = []  # (month, weekday, nth)
        self._year_cache = {}

    # -- building ----------------------------------------------------
    def add_fixed(self, month, day, observed=False):
        if not 1 <= month <= 12 or not 1 <= day <= days_in_month(2000, month):
            raise ValueError("bad fixed holiday %02d-%02d" % (month, day))
        self._fixed[(month, day)] = bool(observed)
        self._year_cache.clear()
        return self

    def add_date(self, date):
        if not isinstance(date, Date):
            raise TypeError("expected a Date")
        self._dates.add(date)
        self._year_cache.clear()
        return self

    def add_nth(self, month, weekday, nth):
        if not 1 <= month <= 12 or not 0 <= weekday <= 6 or nth == 0 or not -5 <= nth <= 5:
            raise ValueError("bad nth-weekday holiday")
        self._nth.append((month, weekday, nth))
        self._year_cache.clear()
        return self

    @classmethod
    def from_text(cls, name, text):
        calendar = cls(name)
        for number, line in enumerate(text.splitlines(), 1):
            body = line.split("#", 1)[0].strip()
            if not body:
                continue
            words = body.split()
            try:
                calendar._add_line(words)
            except (ValueError, ParseError) as exc:
                raise ParseError("line %d: %s" % (number, exc)) from None
        return calendar

    def _add_line(self, words):
        kind = words[0].lower()
        if kind == "fixed" and len(words) in (2, 3):
            month_text, _, day_text = words[1].partition("-")
            if not (month_text.isdigit() and day_text.isdigit()):
                raise ValueError("expected MM-DD, got %r" % words[1])
            observed = False
            if len(words) == 3:
                if words[2].lower() != "observed":
                    raise ValueError("unexpected %r" % words[2])
                observed = True
            self.add_fixed(int(month_text), int(day_text), observed)
        elif kind == "date" and len(words) == 2:
            self.add_date(parse_date(words[1]))
        elif kind == "nth" and len(words) == 4:
            month = int(words[1])
            weekday = parse_weekday(words[2])
            nth = int(words[3])
            self.add_nth(month, weekday, nth)
        else:
            raise ValueError("cannot understand %r" % " ".join(words))

    # -- querying ----------------------------------------------------
    def _fixed_dates(self, year):
        for (month, day), observed in self._fixed.items():
            if day > days_in_month(year, month):
                continue  # Feb 29 in common years
            date = Date(year, month, day)
            if observed:
                weekday = date.weekday()
                if weekday == 5:
                    date = date.add_days(-1)
                elif weekday == 6:
                    date = date.add_days(1)
            yield date

    def holidays_in(self, year):
        """Sorted list of holiday dates whose (observed) date lies in ``year``."""
        cached = self._year_cache.get(year)
        if cached is not None:
            return list(cached)
        found = set()
        # Observed dates may spill across a year boundary, so look at neighbours.
        for probe in (year - 1, year, year + 1):
            if probe < 1 or probe > 9999:
                continue
            for date in self._fixed_dates(probe):
                if date.year == year:
                    found.add(date)
        for month, weekday, nth in self._nth:
            date = nth_weekday_of_month(year, month, weekday, nth)
            if date is not None:
                found.add(date)
        found.update(d for d in self._dates if d.year == year)
        result = tuple(sorted(found))
        self._year_cache[year] = result
        return list(result)

    def is_holiday(self, date):
        return date in set(self.holidays_in(date.year))

    def __contains__(self, date):
        return self.is_holiday(date)

    def __repr__(self):
        return "HolidayCalendar(%r)" % self.name


class CalendarRegistry:
    """Name -> :class:`HolidayCalendar` lookup used when resolving ``EXCAL``."""

    def __init__(self, calendars=()):
        self._calendars = {}
        for calendar in calendars:
            self.register(calendar)

    def register(self, calendar, replace=False):
        if calendar.name in self._calendars and not replace:
            raise ScheduleError("calendar %r already registered" % calendar.name)
        self._calendars[calendar.name] = calendar
        return calendar

    def get(self, name):
        try:
            return self._calendars[name]
        except KeyError:
            raise ScheduleError("unknown calendar %r" % name) from None

    def names(self):
        return sorted(self._calendars)

    def __contains__(self, name):
        return name in self._calendars

    def __len__(self):
        return len(self._calendars)

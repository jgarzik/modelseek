"""Candidate generation for a single recurrence period.

The engine walks a rule period by period (one hour, day, week, month or
year, depending on ``FREQ``).  For each period it asks this module for the
sorted list of candidate datetimes that satisfy the rule's ``BY*`` filters.
Filtering against ``DTSTART``, ``UNTIL``, ``COUNT`` and holiday calendars is
the engine's job.

A *period* is represented by a :class:`~cadence.civil.DateTime` lying in the
period (the engine derives it from ``DTSTART``).  Rules without explicit day
selectors fall back to the day of month of ``DTSTART``; months that are too
short use their last day instead (a rule starting on January 31st recurs on
the last day of February, then March 31st, April 30th and so on).
``BYMONTHDAY`` values, by contrast, simply skip months in which they do not
exist.
"""

from .civil import DateTime, days_in_month, nth_weekday_of_month, week_start


def _month_days_from_monthday(values, year, month):
    length = days_in_month(year, month)
    days = set()
    for value in values:
        day = value if value > 0 else length + value + 1
        if 1 <= day <= length:
            days.add(day)
    return days


def _month_days_from_weekdays(specs, year, month):
    length = days_in_month(year, month)
    days = set()
    for spec in specs:
        if spec.nth is None:
            first = DateTime(year, month, 1).weekday()
            day = 1 + (spec.weekday - first) % 7
            while day <= length:
                days.add(day)
                day += 7
        else:
            date = nth_weekday_of_month(year, month, spec.weekday, spec.nth)
            if date is not None:
                days.add(date.day)
    return days


def month_days(rule, year, month, fallback_day):
    """Days of ``year``/``month`` selected by the rule.

    ``fallback_day`` is used (clamped to the month length) when the rule
    has neither ``BYMONTHDAY`` nor ``BYDAY``.
    """
    if rule.bymonthday and rule.byday:
        allowed = {spec.weekday for spec in rule.byday}
        days = {
            d for d in _month_days_from_monthday(rule.bymonthday, year, month)
            if DateTime(year, month, d).weekday() in allowed
        }
    elif rule.bymonthday:
        days = _month_days_from_monthday(rule.bymonthday, year, month)
    elif rule.byday:
        days = _month_days_from_weekdays(rule.byday, year, month)
    else:
        days = {min(fallback_day, days_in_month(year, month))}
    return sorted(days)


def _at_times(rule, dates):
    out = []
    times = rule.times()
    for year, month, day in dates:
        for hour, minute in times:
            out.append(DateTime(year, month, day, hour, minute))
    return out


def _expand_yearly(rule, period):
    months = sorted(rule.bymonth) if rule.bymonth else [period.month]
    dates = []
    for month in months:
        for day in month_days(rule, period.year, month, period.day):
            dates.append((period.year, month, day))
    return _at_times(rule, dates)


def _expand_monthly(rule, period):
    if rule.bymonth and period.month not in rule.bymonth:
        return []
    dates = [(period.year, period.month, day)
             for day in month_days(rule, period.year, period.month, period.day)]
    return _at_times(rule, dates)


def _expand_weekly(rule, period):
    start = week_start(period.date(), rule.wkst)
    if rule.byday:
        wanted = {spec.weekday for spec in rule.byday}
    else:
        wanted = {rule.dtstart.weekday()}
    dates = []
    for offset in range(7):
        date = start.add_days(offset)
        if date.weekday() not in wanted:
            continue
        if rule.bymonth and date.month not in rule.bymonth:
            continue
        dates.append((date.year, date.month, date.day))
    return _at_times(rule, dates)


def _day_matches(rule, date):
    if rule.bymonth and date.month not in rule.bymonth:
        return False
    if rule.byday and date.weekday() not in {spec.weekday for spec in rule.byday}:
        return False
    if rule.bymonthday:
        if date.day not in _month_days_from_monthday(rule.bymonthday, date.year, date.month):
            return False
    return True


def _expand_daily(rule, period):
    date = period.date()
    if not _day_matches(rule, date):
        return []
    return _at_times(rule, [(date.year, date.month, date.day)])


def _expand_hourly(rule, period):
    if not _day_matches(rule, period.date()):
        return []
    if rule.byhour and period.hour not in rule.byhour:
        return []
    minutes = sorted(rule.byminute) if rule.byminute else [rule.dtstart.minute]
    return [period.replace(minute=m) for m in minutes]


_EXPANDERS = {
    "YEARLY": _expand_yearly,
    "MONTHLY": _expand_monthly,
    "WEEKLY": _expand_weekly,
    "DAILY": _expand_daily,
    "HOURLY": _expand_hourly,
}


def expand_period(rule, period):
    """Sorted candidate datetimes for the period represented by ``period``."""
    return sorted(_EXPANDERS[rule.freq](rule, period))

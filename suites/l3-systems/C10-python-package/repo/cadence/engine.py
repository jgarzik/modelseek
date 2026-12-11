"""Occurrence generation.

:class:`Schedule` binds a validated rule to its holiday calendar and offers
the query API used by the scheduler and the CLI:

* iteration over all occurrences (``iter(schedule)``, :meth:`Schedule.take`),
* :meth:`Schedule.between` - occurrences in a half-open window,
* :meth:`Schedule.next_after` - the first occurrence strictly after a moment.

Semantics
---------
Occurrences are the candidates produced by :mod:`cadence.expand` for each
period, in chronological order, that are not before ``DTSTART``.  A
candidate after ``UNTIL`` ends the series.  When the rule names an ``EXCAL``
calendar, candidates whose date is a holiday in that calendar are dropped
(dropped candidates do not count towards ``COUNT``).  ``COUNT`` limits the
number of occurrences produced.

Rules without ``COUNT`` can be queried at an arbitrary point in time without
replaying the series from ``DTSTART``: the engine jumps straight to the
period containing the requested moment.
"""

from .civil import week_start
from .errors import ScheduleError
from .expand import expand_period
from .parser import parse_rule
from .validate import validate

#: Give up after this many consecutive periods without any candidate.
MAX_EMPTY_PERIODS = 5000


def _first_period(rule):
    return rule.dtstart


def _step(rule, period):
    """The period following ``period``."""
    freq, interval = rule.freq, rule.interval
    if freq == "YEARLY":
        return period.add_months(12 * interval)
    if freq == "MONTHLY":
        return period.add_months(interval)
    if freq == "WEEKLY":
        return period.add_days(7 * interval)
    if freq == "DAILY":
        return period.add_days(interval)
    if freq == "HOURLY":
        return period.add_hours(interval)
    raise ScheduleError("unsupported frequency %r" % freq)


def _seek_period(rule, moment):
    """A period at or before the one containing ``moment``.

    Every occurrence at or after ``moment`` is produced by iterating from
    the returned period.
    """
    start = rule.dtstart
    if moment <= start:
        return _first_period(rule)
    freq, interval = rule.freq, rule.interval
    if freq in ("YEARLY", "MONTHLY"):
        months = (moment.year - start.year) * 12 + (moment.month - start.month)
        if freq == "YEARLY":
            steps = (moment.year - start.year) // interval
            return start.add_months(12 * interval * steps)
        steps = months // interval
        return start.add_months(interval * steps)
    if freq == "WEEKLY":
        first_week = week_start(start.date(), rule.wkst)
        target_week = week_start(moment.date(), rule.wkst)
        weeks = first_week.days_until(target_week) // 7
        return start.add_days(7 * interval * (weeks // interval))
    if freq == "DAILY":
        days = start.date().days_until(moment.date())
        return start.add_days(interval * (days // interval))
    if freq == "HOURLY":
        hours = moment.minute_index() // 60 - start.minute_index() // 60
        return start.add_hours(interval * (hours // interval))
    raise ScheduleError("unsupported frequency %r" % freq)


class Schedule:
    """A validated rule plus its resolved holiday calendar."""

    def __init__(self, rule, registry=None):
        validate(rule, registry)
        self.rule = rule
        self.registry = registry
        self.calendar = None
        if rule.excal is not None:
            if registry is None:
                raise ScheduleError("rule uses EXCAL=%s but no calendar registry given"
                                    % rule.excal)
            self.calendar = registry.get(rule.excal)

    @classmethod
    def parse(cls, text, registry=None):
        return cls(parse_rule(text), registry)

    # -- internals ---------------------------------------------------
    def _candidates(self, period):
        """Candidates in chronological order starting at ``period``.

        Applies ``DTSTART`` and ``UNTIL`` but not calendars or ``COUNT``.
        """
        rule = self.rule
        empty = 0
        while True:
            produced = False
            for candidate in expand_period(rule, period):
                if candidate < rule.dtstart:
                    continue
                if rule.until is not None and candidate > rule.until:
                    return
                produced = True
                yield candidate
            if produced:
                empty = 0
            else:
                empty += 1
                if empty > MAX_EMPTY_PERIODS:
                    return
            try:
                period = _step(rule, period)
            except ValueError:
                return  # ran off the end of the supported calendar

    def _excluded(self, candidate):
        return self.calendar is not None and self.calendar.is_holiday(candidate.date())

    def _occurrences_from(self, period):
        for candidate in self._candidates(period):
            if self._excluded(candidate):
                continue
            yield candidate

    # -- public API --------------------------------------------------
    def __iter__(self):
        produced = 0
        limit = self.rule.count
        for occurrence in self._occurrences_from(_first_period(self.rule)):
            if limit is not None and produced >= limit:
                return
            produced += 1
            yield occurrence

    def take(self, n):
        out = []
        if n <= 0:
            return out
        for occurrence in self:
            out.append(occurrence)
            if len(out) >= n:
                break
        return out

    def first(self):
        for occurrence in self:
            return occurrence
        return None

    def _from_moment(self, moment):
        """Occurrences in order, beginning no later than the first one >= ``moment``."""
        if self.rule.count is not None:
            return iter(self)
        return self._occurrences_from(_seek_period(self.rule, moment))

    def next_after(self, moment):
        """First occurrence strictly after ``moment`` (or ``None``)."""
        for occurrence in self._from_moment(moment):
            if occurrence > moment:
                return occurrence
        return None

    def between(self, start, end):
        """Occurrences ``o`` with ``start <= o < end``, in order."""
        out = []
        if end <= start:
            return out
        for occurrence in self._from_moment(start):
            if occurrence >= end:
                break
            if occurrence >= start:
                out.append(occurrence)
        return out

    def is_finite(self):
        return self.rule.count is not None or self.rule.until is not None

    def __repr__(self):
        return "Schedule(%r)" % (self.rule,)

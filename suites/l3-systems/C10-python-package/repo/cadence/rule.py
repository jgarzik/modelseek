"""The :class:`Rule` value object describing a recurrence.

A rule is pure data; it is produced by :mod:`cadence.parser` or
:func:`cadence.serialize.from_dict`, checked by :mod:`cadence.validate` and
consumed by :mod:`cadence.engine`.  Rules are immutable and hashable.
"""

from .civil import DateTime
from .tokens import WeekdaySpec

#: Every field of a rule, in canonical order.
FIELDS = (
    "dtstart",
    "freq",
    "interval",
    "count",
    "until",
    "bymonth",
    "bymonthday",
    "byday",
    "byhour",
    "byminute",
    "wkst",
    "excal",
)

#: Fields holding tuples of values.
LIST_FIELDS = ("bymonth", "bymonthday", "byday", "byhour", "byminute")

DEFAULTS = {
    "dtstart": None,
    "freq": None,
    "interval": 1,
    "count": None,
    "until": None,
    "bymonth": (),
    "bymonthday": (),
    "byday": (),
    "byhour": (),
    "byminute": (),
    "wkst": 0,
    "excal": None,
}


class Rule:
    """Immutable recurrence description.

    ``dtstart`` and ``until`` are :class:`~cadence.civil.DateTime` values,
    ``byday`` holds :class:`~cadence.tokens.WeekdaySpec` objects, ``wkst``
    is a weekday index (0 = Monday) and ``excal`` names a holiday calendar
    whose dates are excluded from the schedule.
    """

    __slots__ = FIELDS

    def __init__(self, **values):
        unknown = set(values) - set(FIELDS)
        if unknown:
            raise TypeError("unknown rule field(s): %s" % ", ".join(sorted(unknown)))
        for name in FIELDS:
            value = values.get(name, DEFAULTS[name])
            if name in LIST_FIELDS:
                value = tuple(value or ())
            object.__setattr__(self, name, value)
        if self.dtstart is not None and not isinstance(self.dtstart, DateTime):
            raise TypeError("dtstart must be a DateTime")
        if self.until is not None and not isinstance(self.until, DateTime):
            raise TypeError("until must be a DateTime")
        for spec in self.byday:
            if not isinstance(spec, WeekdaySpec):
                raise TypeError("byday entries must be WeekdaySpec")

    def __setattr__(self, name, value):
        raise AttributeError("Rule is immutable")

    def replace(self, **changes):
        values = self.as_mapping()
        values.update(changes)
        return Rule(**values)

    def as_mapping(self):
        return {name: getattr(self, name) for name in FIELDS}

    def is_default(self, name):
        return getattr(self, name) == DEFAULTS[name]

    def times(self):
        """Sorted ``(hour, minute)`` pairs at which occurrences happen."""
        hours = sorted(self.byhour) if self.byhour else [self.dtstart.hour]
        minutes = sorted(self.byminute) if self.byminute else [self.dtstart.minute]
        return [(h, m) for h in hours for m in minutes]

    def _key(self):
        return tuple(getattr(self, name) for name in FIELDS)

    def __eq__(self, other):
        if not isinstance(other, Rule):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self):
        return hash(self._key())

    def __repr__(self):
        parts = []
        for name in FIELDS:
            if not self.is_default(name):
                parts.append("%s=%r" % (name, getattr(self, name)))
        return "Rule(%s)" % ", ".join(parts)

"""Semantic validation of :class:`~cadence.rule.Rule` objects.

:func:`check` returns every problem found as a list of
:class:`~cadence.errors.Issue`; :func:`validate` raises
:class:`~cadence.errors.ValidationError` if that list is non-empty.  Issue
fields use the textual key names (``"UNTIL"``, ``"BYDAY"`` ...).
"""

from .errors import Issue, ValidationError
from .tokens import FREQUENCIES

_RANGES = {
    "bymonth": ("BYMONTH", 1, 12),
    "byhour": ("BYHOUR", 0, 23),
    "byminute": ("BYMINUTE", 0, 59),
}


def _duplicates(values):
    seen, dups = set(), []
    for value in values:
        if value in seen and value not in dups:
            dups.append(value)
        seen.add(value)
    return dups


def _check_required(rule, issues):
    if rule.dtstart is None:
        issues.append(Issue("DTSTART", "is required"))
    if rule.freq is None:
        issues.append(Issue("FREQ", "is required"))
    elif rule.freq not in FREQUENCIES:
        issues.append(Issue("FREQ", "unknown frequency %r" % rule.freq))


def _check_bounds(rule, issues):
    if not isinstance(rule.interval, int) or rule.interval < 1:
        issues.append(Issue("INTERVAL", "must be a positive integer"))
    if rule.count is not None and (not isinstance(rule.count, int) or rule.count < 1):
        issues.append(Issue("COUNT", "must be a positive integer"))
    if rule.count is not None and rule.until is not None:
        issues.append(Issue("UNTIL", "cannot be combined with COUNT"))
    if rule.until is not None and rule.dtstart is not None and rule.until < rule.dtstart:
        issues.append(Issue("UNTIL", "is before DTSTART"))
    if not isinstance(rule.wkst, int) or not 0 <= rule.wkst <= 6:
        issues.append(Issue("WKST", "must be a weekday"))


def _check_lists(rule, issues):
    for field, (key, low, high) in _RANGES.items():
        values = getattr(rule, field)
        for value in values:
            if not low <= value <= high:
                issues.append(Issue(key, "value %d outside %d..%d" % (value, low, high)))
        for value in _duplicates(values):
            issues.append(Issue(key, "duplicate value %d" % value))
    for value in rule.bymonthday:
        if value == 0 or not -31 <= value <= 31:
            issues.append(Issue("BYMONTHDAY", "value %d outside -31..-1, 1..31" % value))
    for value in _duplicates(rule.bymonthday):
        issues.append(Issue("BYMONTHDAY", "duplicate value %d" % value))
    for spec in _duplicates(rule.byday):
        issues.append(Issue("BYDAY", "duplicate entry %s" % spec.format()))


def _check_combinations(rule, issues):
    freq = rule.freq
    ordinals = [spec for spec in rule.byday if spec.nth is not None]
    if ordinals:
        if freq == "MONTHLY" or (freq == "YEARLY" and rule.bymonth):
            for spec in ordinals:
                if not 1 <= abs(spec.nth) <= 5:
                    issues.append(Issue("BYDAY", "ordinal %d outside 1..5" % spec.nth))
        elif freq == "YEARLY":
            issues.append(Issue("BYDAY", "ordinals in YEARLY rules require BYMONTH"))
        elif freq in FREQUENCIES:
            issues.append(Issue("BYDAY", "ordinals are only allowed in MONTHLY or YEARLY rules"))
    if freq == "WEEKLY" and rule.bymonthday:
        issues.append(Issue("BYMONTHDAY", "not allowed in WEEKLY rules"))
    if freq in ("MONTHLY", "YEARLY") and rule.bymonthday and ordinals:
        issues.append(Issue("BYDAY", "ordinals cannot be combined with BYMONTHDAY"))


def _check_calendar(rule, registry, issues):
    if rule.excal is not None and registry is not None and rule.excal not in registry:
        issues.append(Issue("EXCAL", "unknown calendar %r" % rule.excal))


def check(rule, registry=None):
    """Return a list of :class:`Issue` describing problems with ``rule``.

    When a :class:`~cadence.holidays.CalendarRegistry` is supplied the
    ``EXCAL`` calendar must be registered in it.
    """
    issues = []
    _check_required(rule, issues)
    _check_bounds(rule, issues)
    _check_lists(rule, issues)
    _check_combinations(rule, issues)
    _check_calendar(rule, registry, issues)
    return issues


def validate(rule, registry=None):
    """Return ``rule`` unchanged or raise :class:`ValidationError`."""
    issues = check(rule, registry)
    if issues:
        raise ValidationError(issues)
    return rule


def is_valid(rule, registry=None):
    return not check(rule, registry)

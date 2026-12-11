"""Exception types shared by every cadence module."""

from collections import namedtuple

#: A single validation problem: ``field`` is the rule key (e.g. ``"UNTIL"``)
#: and ``message`` a human readable explanation.
Issue = namedtuple("Issue", ["field", "message"])


class CadenceError(Exception):
    """Base class for all errors raised by this package."""


class ParseError(CadenceError):
    """Raised when text cannot be turned into a value (syntax problems)."""

    def __init__(self, message, key=None):
        if key is not None:
            message = "%s: %s" % (key, message)
        super().__init__(message)
        self.key = key


class ValidationError(CadenceError):
    """Raised when a syntactically valid rule is semantically invalid."""

    def __init__(self, issues):
        self.issues = list(issues)
        text = "; ".join("%s: %s" % (i.field, i.message) for i in self.issues)
        super().__init__(text or "invalid rule")

    @property
    def fields(self):
        """Distinct field names with problems, in report order."""
        seen = []
        for issue in self.issues:
            if issue.field not in seen:
                seen.append(issue.field)
        return seen


class ScheduleError(CadenceError):
    """Raised for runtime problems while computing or running schedules."""

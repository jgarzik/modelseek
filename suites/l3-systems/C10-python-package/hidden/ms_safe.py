"""Grader-owned value comparison for the C10 hidden tests.

``assertEqual(actual, expected)`` would call the candidate's own ``__eq__``
(``DateTime.__eq__`` returning True would make any wrong dates pass). Here
both sides are first reduced to plain built-in data by code the candidate does
not control: exact built-in types are kept, ``Date``/``DateTime`` become field
tuples read straight from their slots, and lists/tuples/dicts are walked with the
built-in methods. Any other object becomes ``("opaque", module, qualname, obj)``,
so its ``__eq__`` only runs against another object of the very same class.

``setUpClass`` checks that reading fields of freshly constructed values gives
back the constructor arguments, which defeats field accessors that lie (for
example a ``year`` property that always returns 0).
"""

import unittest

from cadence.civil import Date, DateTime

_PRIMITIVES = (int, str, bool, float, bytes, type(None))
_DATE_FIELDS = ("year", "month", "day")
_DATETIME_FIELDS = ("year", "month", "day", "hour", "minute")


def _fields(value, names):
    out = []
    for name in names:
        field = object.__getattribute__(value, name)
        out.append(field if type(field) is int else ("non-int field", name, type(field).__name__))
    return tuple(out)


def canon(value):
    kind = type(value)
    if kind in _PRIMITIVES:
        return (kind.__name__, value)
    if kind is DateTime:
        return ("DateTime",) + _fields(value, _DATETIME_FIELDS)
    if kind is Date:
        return ("Date",) + _fields(value, _DATE_FIELDS)
    if kind is list:
        return ("list", tuple(canon(item) for item in list.__iter__(value)))
    if isinstance(value, tuple):  # includes namedtuples, which compare like tuples
        return ("tuple", tuple(canon(item) for item in tuple.__iter__(value)))
    if kind is dict:
        items = [(repr(canon(k)), canon(v)) for k, v in dict.items(value)]
        return ("dict", tuple(sorted(items, key=lambda kv: kv[0])))
    return ("opaque", kind.__module__, kind.__qualname__, value)


class SafeTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        probes = [
            (DateTime(2024, 2, 29, 23, 59), ("DateTime", 2024, 2, 29, 23, 59)),
            (DateTime(1999, 12, 31, 0, 7), ("DateTime", 1999, 12, 31, 0, 7)),
            (Date(2031, 7, 4), ("Date", 2031, 7, 4)),
            (Date(2000, 1, 1), ("Date", 2000, 1, 1)),
        ]
        for value, expected in probes:
            got = canon(value)
            if not tuple.__eq__(got, expected):
                raise AssertionError("value fields do not round-trip: %r != %r" % (got, expected))

    def assertEqual(self, first, second, msg=None):
        a, b = canon(first), canon(second)
        if not a == b:
            self.fail(self._formatMessage(msg, "%r != %r" % (a, b)))

    def assertNotEqual(self, first, second, msg=None):
        a, b = canon(first), canon(second)
        if a == b:
            self.fail(self._formatMessage(msg, "%r == %r" % (a, b)))

    def assertNotIn(self, member, container, msg=None):
        c, m = canon(container), canon(member)
        if c[0] == "dict":
            present = repr(m) in [k for k, _ in c[1]]
        elif c[0] in ("list", "tuple"):
            present = m in c[1]
        else:
            return super().assertNotIn(member, container, msg)
        if present:
            self.fail(self._formatMessage(msg, "%r unexpectedly found in %r" % (m, c)))

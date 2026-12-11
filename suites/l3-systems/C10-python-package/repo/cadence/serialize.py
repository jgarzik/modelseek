"""Turn rules back into text or JSON-friendly dictionaries.

``to_string`` produces the *canonical* text form: keys appear in the order
of :data:`KEY_ORDER`, values that equal their defaults are omitted
(``INTERVAL=1``, ``WKST=MO``, empty lists, unset ``COUNT``/``UNTIL``/
``EXCAL``) and datetimes use the compact ``YYYYMMDDTHHMM`` form.  Parsing the
canonical form always yields an equal rule.

``to_dict`` / ``from_dict`` convert to and from plain dictionaries suitable
for :mod:`json`.  Dictionaries use the lowercase field names; ``dtstart`` and
``freq`` are always present, other fields only when they differ from their
default.
"""

from .civil import parse_datetime
from .errors import ParseError
from .parser import FIELD_TO_KEY, parse_rule
from .rule import DEFAULTS, FIELDS, LIST_FIELDS, Rule
from .tokens import WEEKDAY_CODES, WeekdaySpec, parse_weekday

KEY_ORDER = (
    "DTSTART",
    "FREQ",
    "INTERVAL",
    "COUNT",
    "UNTIL",
    "BYMONTH",
    "BYMONTHDAY",
    "BYDAY",
    "BYHOUR",
    "BYMINUTE",
    "WKST",
    "EXCAL",
)

_ALWAYS = ("dtstart", "freq")


def _format_value(field, value):
    if field in ("dtstart", "until"):
        return value.compact()
    if field == "byday":
        return ",".join(spec.format() for spec in value)
    if field in LIST_FIELDS:
        return ",".join(str(v) for v in value)
    if field == "wkst":
        return WEEKDAY_CODES[value]
    return str(value)


def to_string(rule):
    """Canonical text form of ``rule``."""
    key_to_field = {key: field for field, key in FIELD_TO_KEY.items()}
    parts = []
    for key in KEY_ORDER:
        field = key_to_field[key]
        value = getattr(rule, field)
        if field not in _ALWAYS and value == DEFAULTS[field]:
            continue
        if value is None:
            continue
        parts.append("%s=%s" % (key, _format_value(field, value)))
    return ";".join(parts)


def canonicalize(text):
    """Parse and re-serialise rule text."""
    return to_string(parse_rule(text))


def to_dict(rule):
    out = {}
    for field in FIELDS:
        value = getattr(rule, field)
        if field not in _ALWAYS and value == DEFAULTS[field]:
            continue
        if field in ("dtstart", "until"):
            out[field] = None if value is None else value.compact()
        elif field == "byday":
            out[field] = [spec.format() for spec in value]
        elif field in LIST_FIELDS:
            out[field] = list(value)
        elif field == "wkst":
            out[field] = WEEKDAY_CODES[value]
        else:
            out[field] = value
    return out


def _expect(cond, field, message):
    if not cond:
        raise ParseError(message, FIELD_TO_KEY.get(field, field))


def from_dict(data):
    """Inverse of :func:`to_dict`; raises :class:`ParseError` on bad input."""
    if not isinstance(data, dict):
        raise ParseError("rule data must be a mapping")
    unknown = sorted(set(data) - set(FIELDS))
    if unknown:
        raise ParseError("unknown field(s): %s" % ", ".join(unknown))
    values = {}
    for field, value in data.items():
        if value is None:
            continue
        if field in ("dtstart", "until"):
            _expect(isinstance(value, str), field, "expected a datetime string")
            values[field] = parse_datetime(value)
        elif field == "byday":
            _expect(isinstance(value, list), field, "expected a list")
            values[field] = tuple(WeekdaySpec.parse(str(v)) for v in value)
        elif field in LIST_FIELDS:
            _expect(isinstance(value, list), field, "expected a list")
            for item in value:
                _expect(isinstance(item, int) and not isinstance(item, bool), field,
                        "expected integers")
            values[field] = tuple(value)
        elif field == "wkst":
            _expect(isinstance(value, str), field, "expected a weekday code")
            values[field] = parse_weekday(value)
        elif field in ("interval", "count"):
            _expect(isinstance(value, int) and not isinstance(value, bool), field,
                    "expected an integer")
            values[field] = value
        elif field == "freq":
            _expect(isinstance(value, str), field, "expected a string")
            values[field] = value.upper()
        elif field == "excal":
            _expect(isinstance(value, str), field, "expected a string")
            values[field] = value.lower()
        else:  # pragma: no cover - every field is handled above
            values[field] = value
    return Rule(**values)
